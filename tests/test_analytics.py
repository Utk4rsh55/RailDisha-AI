"""Tests for pandas descriptive, segment-delta, and temporal analytics."""

from __future__ import annotations

from raildisha.analytics import analyze, compare_trains


def test_early_and_missing_observations_handled_honestly():
    trips = [
        {"date": "2026-11-10", "stops": [{"name": "A", "hour": 6, "delay": -4}, {"name": "B", "hour": 9, "delay": 10}]},
        {"date": "2026-11-11", "stops": [{"name": "A", "hour": 6, "delay": None}, {"name": "B", "hour": 9, "delay": -6}]},
        {"date": "2026-11-12", "stops": [{"name": "A", "hour": 6, "delay": 9}, {"name": "B", "hour": 9, "delay": None}]},
    ]
    stats = analyze(trips)
    assert stats is not None
    # Trip 3 excluded because destination B has None; trips 1 & 2 contribute delays 10 and max(0, -6)=0 -> avg 5.0
    assert stats["count"] == 2
    assert stats["late"] == 1
    assert stats["avg"] == 5.0
    assert stats["percent"] == 50
    station_a = next(s for s in stats["stations"] if s["label"] == "A")
    assert station_a["count"] == 1
    assert analyze([]) is None


def test_segment_deltas_capture_buildup_and_recovery():
    trips = [
        {
            "date": "2026-11-10",
            "stops": [
                {"name": "Origin", "hour": 6, "delay": 0},
                {"name": "Mid", "hour": 10, "delay": 15},
                {"name": "End", "hour": 14, "delay": 10},
            ],
        },
        {
            "date": "2026-11-11",
            "stops": [
                {"name": "Origin", "hour": 6, "delay": 2},
                {"name": "Mid", "hour": 10, "delay": 12},
                {"name": "End", "hour": 14, "delay": 8},
            ],
        },
    ]
    stats = analyze(trips)
    assert stats is not None
    segs = {s["label"]: s for s in stats["segments"]}
    assert segs["Origin → Mid"]["avg"] == 12.5
    assert segs["Origin → Mid"]["percent"] == 100
    assert segs["Mid → End"]["avg"] == -4.5
    assert segs["Mid → End"]["percent"] == 0
    assert stats["segments"][0]["label"] == "Origin → Mid"


def test_compare_trains_identifies_more_punctual():
    rep_a = {
        "train": {"number": "12951", "name": "Mumbai Rajdhani"},
        "status": {"delay": 0},
        "stats": {"avg": 2.4, "percent": 20, "late": 2, "count": 10, "stations": [], "segments": []},
    }
    rep_b = {
        "train": {"number": "12302", "name": "Howrah Rajdhani"},
        "status": {"delay": 26},
        "stats": {"avg": 18.6, "percent": 80, "late": 8, "count": 10, "stations": [], "segments": []},
    }
    comp = compare_trains(rep_a, rep_b)
    assert comp["more_punctual"] == "12951"
