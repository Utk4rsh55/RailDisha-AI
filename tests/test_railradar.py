"""Tests for RailRadar normalization, SQLite persistence, caching, and error handling."""

from __future__ import annotations

from pathlib import Path

from raildisha.db import RailStore
from raildisha.railradar import RailRadarClient, to_trip


class _FakeResp:
    def __init__(self, payload: dict | None, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 300

    def json(self) -> dict:
        assert self._payload is not None
        return self._payload


def _sample_run(start_date: str = "2026-11-02") -> dict:
    return {
        "trainName": "Test Express",
        "startDate": start_date,
        "status": "running",
        "isLive": True,
        "delayMinutes": 11,
        "train": {"source": {"name": "Start"}, "destination": {"name": "End", "code": "END"}},
        "route": [
            {
                "stationCode": "MID",
                "stationName": "Middle",
                "isHalt": True,
                "provenance": "observed",
                "scheduledArrival": f"{start_date}T20:00:00+05:30",
                "actualArrival": f"{start_date}T20:15:00+05:30",
            },
            {
                "stationCode": "END",
                "stationName": "End",
                "isHalt": True,
                "provenance": "observed",
                "scheduledArrival": f"{start_date}T23:55:00+05:30",
                "actualArrival": "2026-11-03T00:05:00+05:30",
            },
        ],
    }


def test_to_trip_handles_midnight_and_rejects_forecasts():
    run = _sample_run()
    trip = to_trip(run)
    assert trip is not None
    assert trip["stops"][1]["hour"] == 23
    assert trip["stops"][1]["delay"] == 10

    for patch in (
        {"provenance": "predicted"},
        {"actualArrival": None},
        {"stationCode": "OTHER"},
    ):
        bad = {**run, "route": [run["route"][0], {**run["route"][1], **patch}]}
        assert to_trip(bad) is None


def test_railradar_persists_trips_across_client_restarts(tmp_path: Path):
    db_path = tmp_path / "rr.db"
    calls: list[str] = []

    def fake_get(url: str, headers=None, timeout=None):
        assert headers["Authorization"] == "Bearer secret-key"
        calls.append(url)
        if "/lookup/" in url:
            return _FakeResp({"success": True, "data": [{"number": "10000", "name": "Test Express"}]})
        if "/delay" in url:
            return _FakeResp({"success": True, "data": {"route": []}})
        if "date=2026-11-02" in url:
            return _FakeResp({"success": True, "data": _sample_run("2026-11-02")})
        return _FakeResp({"success": True, "data": _sample_run("2026-11-03")})

    store1 = RailStore(db_path)
    client1 = RailRadarClient("secret-key", store=store1, history_days=1, http_get=fake_get)
    found = client1.search("Test Express")
    assert found[0]["number"] == "10000"

    loaded1 = client1.load("10000")
    assert loaded1 is not None
    assert loaded1["status"]["delay"] == 11
    assert len(loaded1["trips"]) == 1

    # Simulate process restart with a fresh RailStore and RailRadarClient
    calls.clear()
    store2 = RailStore(db_path)
    client2 = RailRadarClient("secret-key", store=store2, history_days=1, http_get=fake_get)
    loaded2 = client2.load("10000")
    assert loaded2 is not None
    assert len(loaded2["trips"]) == 1
    assert loaded2["trips"][0]["date"] == "2026-11-02"
    # Dated historical call should NOT be re-fetched because it is cached/persisted in SQLite
    assert not any("date=2026-11-02" in u for u in calls)


def test_provider_only_summary_never_fabricates_trips(tmp_path: Path):
    store = RailStore(tmp_path / "rr2.db")

    def fake_get(url: str, headers=None, timeout=None):
        if "/delay" in url:
            return _FakeResp(
                {
                    "success": True,
                    "data": {
                        "trainName": "Test",
                        "summary": {"averageArrivalDelayMinutes": 12, "punctualityPercentage": 32},
                    },
                }
            )
        return _FakeResp(None, status_code=503)

    client = RailRadarClient("k", store=store, history_days=0, http_get=fake_get)
    res = client.load("22436")
    assert res is not None
    assert res["status"] is None
    assert res["trips"] == []
    assert res["aggregate"]["avg"] == 12
