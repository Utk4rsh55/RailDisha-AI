"""RailRadar v1 ingestion client with SQLite persistence and strict observation filtering."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import quote

import requests

from .db import RailStore

IST_OFFSET = timedelta(hours=5, minutes=30)
IST_TZ = timezone(IST_OFFSET)


class ProviderError(RuntimeError):
    """Raised when the upstream RailRadar service is unavailable or returns an error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def to_trip(data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a dated RailRadar journey payload into a completed trip with observed stops."""
    if not data or not isinstance(data, dict):
        return None
    route = data.get("route")
    start_date = data.get("startDate")
    dest_code = (data.get("train") or {}).get("destination", {}).get("code")
    if not start_date or not route or not dest_code:
        return None
    if route[-1].get("stationCode") != dest_code:
        return None

    stops: list[dict[str, Any]] = []
    for stop in route:
        if not stop.get("scheduledArrival") or stop.get("isHalt") is False:
            continue
        sched_dt = _parse_iso(stop.get("scheduledArrival"))
        actual_dt = _parse_iso(stop.get("actualArrival"))
        if sched_dt is None:
            continue
        sched_ist = sched_dt.astimezone(IST_TZ)
        observed = (
            stop.get("provenance") == "observed"
            and bool(stop.get("stationName"))
            and actual_dt is not None
        )
        delay = round((actual_dt - sched_dt).total_seconds() / 60) if observed and actual_dt else None
        stops.append(
            {
                "code": stop.get("stationCode"),
                "name": stop.get("stationName"),
                "hour": sched_ist.hour,
                "scheduled_ts": stop.get("scheduledArrival"),
                "actual_ts": stop.get("actualArrival") if observed else None,
                "delay": delay,
            }
        )

    if not stops or stops[-1]["delay"] is None or stops[-1]["name"] != route[-1].get("stationName"):
        return None
    return {"date": start_date, "stops": stops}


class RailRadarClient:
    """Authenticated RailRadar v1 client backed by SQLite cache and trip persistence."""

    BASE_URL = "https://api.railradar.in/v1/"

    def __init__(
        self,
        api_key: str,
        store: RailStore,
        history_days: int = 0,
        http_get: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = api_key
        self.store = store
        self.history_days = max(0, min(10, history_days))
        self._http_get = http_get or requests.get

    def _get(self, path: str, ttl_seconds: int) -> Any:
        cached = self.store.get_cache(f"rr:{path}")
        if cached is not None:
            return cached
        try:
            resp = self._http_get(
                self.BASE_URL + path,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=7.5,
            )
        except requests.RequestException as exc:
            raise ProviderError("RailRadar connection failed") from exc

        if not getattr(resp, "ok", False):
            status = getattr(resp, "status_code", None)
            raise ProviderError(f"Provider error {status}", status_code=status)

        try:
            body = resp.json()
        except ValueError as exc:
            raise ProviderError("Invalid JSON from RailRadar") from exc

        if not body.get("success") or body.get("data") is None:
            raise ProviderError("Missing provider data")

        data = body["data"]
        self.store.set_cache(f"rr:{path}", data, ttl_seconds)
        return data

    def search(self, query: str) -> list[dict[str, Any]]:
        """Search trains by name or keyword via RailRadar."""
        clean = query.strip()[:100]
        if not clean:
            return []
        data = self._get(f"lookup/search/trains?limit=8&q={quote(clean)}", ttl_seconds=3600)
        if not isinstance(data, list):
            return []
        results: list[dict[str, Any]] = []
        for item in data:
            num = str(item.get("number", ""))
            if re.fullmatch(r"\d{5}", num):
                results.append(
                    {
                        "number": num,
                        "name": item.get("name") or num,
                        "from": item.get("sourceName"),
                        "to": item.get("destName"),
                    }
                )
        return results

    def load(self, number: str) -> dict[str, Any] | None:
        """Fetch live run, aggregate route report, and persist observed dated trips."""
        if not re.fullmatch(r"\d{5}", number):
            return None

        base = f"trains/{number}"
        live_data: dict[str, Any] | None = None
        past_data: dict[str, Any] | None = None
        live_err: ProviderError | None = None

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_live = pool.submit(self._get, f"{base}/live?haltsOnly=true", 60)
            fut_past = pool.submit(self._get, f"{base}/delay", 43200)
            try:
                live_data = fut_live.result()
            except ProviderError as exc:
                live_err = exc
            try:
                past_data = fut_past.result()
            except ProviderError:
                past_data = None

        if live_data is None and past_data is None:
            if live_err and live_err.status_code == 404:
                return None
            raise ProviderError("RailRadar unavailable")

        train = {
            "number": number,
            "name": (live_data or {}).get("trainName") or (past_data or {}).get("trainName") or number,
            "from": ((live_data or {}).get("train") or {}).get("source", {}).get("name")
            or ((past_data or {}).get("source") or {}).get("name"),
            "to": ((live_data or {}).get("train") or {}).get("destination", {}).get("name")
            or ((past_data or {}).get("destination") or {}).get("name"),
        }

        self.store.upsert_train(
            number=number,
            name=train["name"],
            source_name=train.get("from"),
            dest_name=train.get("to"),
            origin_source="railradar",
        )

        status = None
        if live_data:
            raw_state = str(live_data.get("status") or "Unknown")
            status = {
                "state": re.sub(r"[-_]+", " ", raw_state),
                "delay": live_data.get("delayMinutes"),
                "location": (live_data.get("currentLocation") or {}).get("stationName"),
                "next": (live_data.get("nextHalt") or {}).get("stationName"),
                "updated": live_data.get("lastUpdatedAt"),
                "live": live_data.get("isLive") is True,
                "exceptions": len(live_data.get("exceptions") or []),
            }

        # Optional dated calls backfill SQLite so historical records persist across restarts.
        if self.history_days > 0:
            anchor_str = (live_data or {}).get("startDate")
            if anchor_str:
                try:
                    anchor_date = date.fromisoformat(anchor_str)
                except ValueError:
                    anchor_date = datetime.now(IST_TZ).date()
            else:
                anchor_date = datetime.now(IST_TZ).date()

            existing_dates = {
                t["date"]
                for t in self.store.get_trips(number, origin_source="railradar", limit=30)
            }
            paths_to_fetch: list[str] = []
            for offset in range(1, self.history_days + 1):
                target_iso = (anchor_date - timedelta(days=offset)).isoformat()
                if anchor_str and target_iso >= anchor_str:
                    continue
                if target_iso in existing_dates:
                    continue
                paths_to_fetch.append(f"{base}/live?haltsOnly=true&date={target_iso}")

            if paths_to_fetch:
                with ThreadPoolExecutor(max_workers=min(4, len(paths_to_fetch))) as pool:
                    futures = [pool.submit(self._get, p, 43200) for p in paths_to_fetch]
                    for fut in futures:
                        try:
                            payload = fut.result()
                        except ProviderError:
                            continue
                        trip = to_trip(payload)
                        if trip and (not anchor_str or trip["date"] < anchor_str):
                            self.store.save_trip(
                                train_number=number,
                                start_date=trip["date"],
                                stops=trip["stops"],
                                origin_source="railradar",
                            )

        # Retrieve persisted railradar trips from SQLite (never mixing synthetic demo records).
        trips = self.store.get_trips(number, origin_source="railradar", limit=30)

        stations = sorted(
            [
                {
                    "label": s["stationName"],
                    "avg": round(float(s["arrivalDelayMinutes"]), 1),
                }
                for s in ((past_data or {}).get("route") or [])
                if s.get("scheduledArrival")
                and s.get("stationName")
                and isinstance(s.get("arrivalDelayMinutes"), (int, float))
            ],
            key=lambda row: row["avg"],
            reverse=True,
        )
        summary = (past_data or {}).get("summary") or {}
        avg_delay = summary.get("averageArrivalDelayMinutes")
        punctual = summary.get("punctualityPercentage")
        aggregate = (
            {
                "stations": stations,
                "avg": avg_delay,
                "punctual": punctual,
            }
            if stations or isinstance(avg_delay, (int, float))
            else None
        )

        return {
            "train": train,
            "status": status,
            "trips": trips,
            "aggregate": aggregate,
        }
