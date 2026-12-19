"""Descriptive, segment-level, and temporal analytics using pandas, numpy, and scipy."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def _period_label(hour: Any) -> str | None:
    if hour is None or (isinstance(hour, float) and np.isnan(hour)):
        return None
    h = int(hour)
    if h < 6:
        return "Night (00–06)"
    if h < 12:
        return "Morning (06–12)"
    if h < 18:
        return "Afternoon (12–18)"
    return "Evening (18–24)"


def _summarize_series(label: str, values: list[float] | pd.Series) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    count = int(len(arr))
    late = int(np.sum(arr > 0))
    clamped = np.maximum(0.0, arr)
    avg = round(float(np.mean(clamped)), 1)
    median = round(float(np.median(clamped)), 1)
    p90 = round(float(np.percentile(clamped, 90)), 1)
    percent = int(round((late * 100.0) / count))
    return {
        "label": label,
        "count": count,
        "late": late,
        "avg": avg,
        "median": median,
        "p90": p90,
        "percent": percent,
    }


def _group_summary(df: pd.DataFrame, group_col: str, value_col: str = "delay") -> list[dict[str, Any]]:
    if df.empty:
        return []
    rows = []
    for label, sub in df.groupby(group_col, sort=False):
        if label is None:
            continue
        rows.append(_summarize_series(str(label), sub[value_col].to_numpy(dtype=float)))
    return rows


def analyze(trips: list[dict[str, Any]], limit: int = 10) -> dict[str, Any] | None:
    """Compute descriptive, station, segment-delta, and temporal delay analytics over recent completed trips."""
    if not trips:
        return None

    complete = [
        t
        for t in trips
        if t.get("stops")
        and isinstance(t["stops"][-1].get("delay"), (int, float))
        and not isinstance(t["stops"][-1].get("delay"), bool)
    ]
    if not complete:
        return None

    complete.sort(key=lambda t: str(t["date"]), reverse=True)
    window = complete[: max(1, min(30, limit))]

    arrival_records: list[dict[str, Any]] = []
    stop_records: list[dict[str, Any]] = []
    segment_records: list[dict[str, Any]] = []

    for trip in window:
        trip_date = str(trip["date"])
        dt = datetime.strptime(trip_date, "%Y-%m-%d")
        day_type = "Weekend" if dt.weekday() in (5, 6) else "Weekday"
        weekday_name = dt.strftime("%A")
        stops = trip["stops"]
        dest_delay = float(stops[-1]["delay"])

        arrival_records.append(
            {
                "date": trip_date,
                "delay": int(round(dest_delay)),
                "day_type": day_type,
                "weekday": weekday_name,
            }
        )

        prev_stop: dict[str, Any] | None = None
        for order, stop in enumerate(stops):
            raw_delay = stop.get("delay")
            has_delay = isinstance(raw_delay, (int, float)) and not isinstance(raw_delay, bool)
            if has_delay:
                delay_val = float(raw_delay)
                delta_val: float | None = None
                if prev_stop is not None:
                    prev_raw = prev_stop.get("delay")
                    if isinstance(prev_raw, (int, float)) and not isinstance(prev_raw, bool):
                        delta_val = delay_val - float(prev_raw)
                        segment_records.append(
                            {
                                "label": f"{prev_stop['name']} → {stop['name']}",
                                "from_station": prev_stop["name"],
                                "to_station": stop["name"],
                                "order": order,
                                "delta": delta_val,
                                "period": _period_label(stop.get("hour")),
                            }
                        )
                stop_records.append(
                    {
                        "name": stop["name"],
                        "hour": stop.get("hour"),
                        "period": _period_label(stop.get("hour")),
                        "delay": delay_val,
                        "delta": delta_val,
                    }
                )
            prev_stop = stop

    arr_df = pd.DataFrame(arrival_records)
    stop_df = pd.DataFrame(stop_records)
    seg_df = pd.DataFrame(segment_records)

    dest_stats = _summarize_series("Destination", arr_df["delay"].to_numpy(dtype=float))

    # Station hotspots sorted by late-arrival rate then avg delay descending
    stations = _group_summary(stop_df, "name", "delay")
    stations.sort(key=lambda r: (r["late"] / r["count"], r["avg"]), reverse=True)

    # Segment-level delay deltas (where delay accumulates vs recovers)
    segments: list[dict[str, Any]] = []
    if not seg_df.empty:
        for label, sub in seg_df.groupby("label", sort=False):
            deltas = sub["delta"].to_numpy(dtype=float)
            cnt = int(len(deltas))
            worsened = int(np.sum(deltas > 0))
            avg_delta = round(float(np.mean(deltas)), 1)
            segments.append(
                {
                    "label": str(label),
                    "from": str(sub["from_station"].iloc[0]),
                    "to": str(sub["to_station"].iloc[0]),
                    "count": cnt,
                    "worsened": worsened,
                    "avg": avg_delta,
                    "percent": int(round((worsened * 100.0) / cnt)),
                }
            )
        segments.sort(key=lambda r: (r["avg"], r["percent"]), reverse=True)

    # Day type & weekday breakdown
    days = _group_summary(arr_df, "day_type", "delay")
    days.sort(key=lambda r: r["avg"], reverse=True)
    weekdays = _group_summary(arr_df, "weekday", "delay")

    # Statistical significance check for Weekend vs Weekday comparison
    day_test: dict[str, Any] = {"sufficient": False, "p_value": None}
    wknd_vals = arr_df.loc[arr_df["day_type"] == "Weekend", "delay"].to_numpy(dtype=float)
    wkdy_vals = arr_df.loc[arr_df["day_type"] == "Weekday", "delay"].to_numpy(dtype=float)
    if len(wknd_vals) >= 2 and len(wkdy_vals) >= 2:
        day_test["sufficient"] = True
        if len(wknd_vals) >= 3 and len(wkdy_vals) >= 3:
            try:
                _, p_val = mannwhitneyu(
                    np.maximum(0.0, wknd_vals),
                    np.maximum(0.0, wkdy_vals),
                    alternative="two-sided",
                )
                day_test["p_value"] = round(float(p_val), 3)
            except ValueError:
                day_test["p_value"] = None

    # 6-hour IST windows (including segment delta when available to isolate time-of-day drag)
    hours = _group_summary(stop_df.dropna(subset=["period"]), "period", "delay")
    if not seg_df.empty:
        delta_by_period = (
            seg_df.dropna(subset=["period"])
            .groupby("period")["delta"]
            .mean()
            .to_dict()
        )
        for row in hours:
            if row["label"] in delta_by_period:
                row["avg_delta"] = round(float(delta_by_period[row["label"]]), 1)
    hours.sort(key=lambda r: r["avg"], reverse=True)

    return {
        **dest_stats,
        "date_range": {
            "start": str(arr_df["date"].min()),
            "end": str(arr_df["date"].max()),
        },
        "arrivals": [{"date": r["date"], "delay": r["delay"]} for r in arrival_records],
        "stations": stations,
        "segments": segments,
        "days": days,
        "day_test": day_test,
        "weekdays": weekdays,
        "hours": hours,
    }


def compare_trains(report_a: dict[str, Any], report_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two analyzed trains on reliability, average delay, and worst bottlenecks."""
    def _summary(bundle: dict[str, Any]) -> dict[str, Any]:
        stats = bundle.get("stats") or {}
        agg = bundle.get("aggregate") or {}
        train = bundle["train"]
        return {
            "number": train["number"],
            "name": train["name"],
            "from": train.get("from"),
            "to": train.get("to"),
            "live_delay": (bundle.get("status") or {}).get("delay"),
            "avg_delay": stats.get("avg", agg.get("avg")),
            "late_percent": stats.get("percent"),
            "late_count": stats.get("late"),
            "trip_count": stats.get("count"),
            "top_station": (stats.get("stations") or [None])[0],
            "top_segment": (stats.get("segments") or [None])[0],
        }

    a = _summary(report_a)
    b = _summary(report_b)
    winner = None
    if a["avg_delay"] is not None and b["avg_delay"] is not None:
        if a["avg_delay"] < b["avg_delay"]:
            winner = a["number"]
        elif b["avg_delay"] < a["avg_delay"]:
            winner = b["number"]
    return {"trains": [a, b], "more_punctual": winner}
