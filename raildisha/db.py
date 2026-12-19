"""SQLite persistence for Kaggle train/schedule/station metadata and live RailRadar observations."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS stations (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    zone TEXT
);

CREATE TABLE IF NOT EXISTS trains (
    number TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    type_code TEXT,
    source_name TEXT,
    dest_name TEXT,
    origin_source TEXT NOT NULL DEFAULT 'kaggle',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trains_name ON trains(name);

CREATE TABLE IF NOT EXISTS schedules (
    train_number TEXT NOT NULL,
    stop_order INTEGER NOT NULL,
    station_code TEXT NOT NULL,
    station_name TEXT NOT NULL,
    distance_km REAL,
    arrival_day INTEGER,
    arrival_time TEXT,
    departure_day INTEGER,
    departure_time TEXT,
    scheduled_hour INTEGER,
    PRIMARY KEY(train_number, stop_order)
);

CREATE INDEX IF NOT EXISTS idx_schedules_train ON schedules(train_number, stop_order);

CREATE TABLE IF NOT EXISTS trips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    train_number TEXT NOT NULL,
    start_date TEXT NOT NULL,
    origin_source TEXT NOT NULL DEFAULT 'railradar',
    ingested_at TEXT NOT NULL,
    UNIQUE(train_number, start_date, origin_source)
);

CREATE INDEX IF NOT EXISTS idx_trips_lookup
    ON trips(train_number, origin_source, start_date DESC);

CREATE TABLE IF NOT EXISTS stop_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id INTEGER NOT NULL,
    stop_order INTEGER NOT NULL,
    station_code TEXT,
    station_name TEXT NOT NULL,
    scheduled_hour INTEGER,
    scheduled_ts TEXT,
    actual_ts TEXT,
    delay_min INTEGER,
    FOREIGN KEY(trip_id) REFERENCES trips(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_stops_trip
    ON stop_observations(trip_id, stop_order);

CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    expires_at REAL NOT NULL
);
"""


class RailStore:
    """Thread-safe SQLite store for real railway metadata, schedules, live trips, and cache."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_train(
        self,
        number: str,
        name: str,
        source_name: str | None,
        dest_name: str | None,
        origin_source: str,
        type_code: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO trains (number, name, type_code, source_name, dest_name, origin_source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(number) DO UPDATE SET
                    name = excluded.name,
                    type_code = COALESCE(excluded.type_code, trains.type_code),
                    source_name = COALESCE(excluded.source_name, trains.source_name),
                    dest_name = COALESCE(excluded.dest_name, trains.dest_name),
                    origin_source = CASE
                        WHEN excluded.origin_source = 'railradar' THEN 'railradar'
                        ELSE trains.origin_source
                    END,
                    updated_at = excluded.updated_at
                """,
                (number, name, type_code, source_name, dest_name, origin_source, now),
            )

    def get_train(self, number: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT number, name, type_code, source_name, dest_name, origin_source FROM trains WHERE number = ?",
                (number,),
            ).fetchone()
            return dict(row) if row else None

    def get_schedule(self, number: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT stop_order, station_code, station_name, distance_km,
                       arrival_day, arrival_time, departure_day, departure_time, scheduled_hour
                FROM schedules
                WHERE train_number = ?
                ORDER BY stop_order ASC
                """,
                (number,),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_trains(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Search trains by number, train name, source, or destination station."""
        clean = query.strip()
        if not clean:
            return []
        tokens = [t for t in clean.lower().split() if t]
        if not tokens:
            return []

        clauses = []
        params: list[Any] = []
        for tok in tokens[:5]:
            like = f"%{tok}%"
            clauses.append(
                "(LOWER(number) LIKE ? OR LOWER(name) LIKE ? OR LOWER(COALESCE(source_name,'')) LIKE ? OR LOWER(COALESCE(dest_name,'')) LIKE ?)"
            )
            params.extend([like, like, like, like])
        where = " AND ".join(clauses)
        params.append(limit)

        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT number, name, type_code, source_name AS "from", dest_name AS "to"
                FROM trains
                WHERE {where}
                ORDER BY
                    CASE WHEN type_code IN ('RAJ-TRAINS','T18-TRAINS','SHT-TRAINS','SF-TRAINS','GRB-TRAINS','PRM-TRAINS') THEN 0 ELSE 1 END,
                    LENGTH(number) DESC,
                    number ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def list_trains_by_numbers(self, numbers: list[str]) -> list[dict[str, Any]]:
        if not numbers:
            return []
        placeholders = ",".join("?" for _ in numbers)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT number, name, type_code, source_name AS "from", dest_name AS "to"
                FROM trains
                WHERE number IN ({placeholders})
                """,
                numbers,
            ).fetchall()
            by_num = {r["number"]: dict(r) for r in rows}
            return [by_num[n] for n in numbers if n in by_num]

    def count_trains(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) AS n FROM trains").fetchone()["n"])

    def count_schedules(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) AS n FROM schedules").fetchone()["n"])

    def save_trip(
        self,
        train_number: str,
        start_date: str,
        stops: list[dict[str, Any]],
        origin_source: str = "railradar",
    ) -> None:
        """Persist a single dated trip and its ordered stop observations."""
        if not stops:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM trips
                WHERE train_number = ? AND start_date = ? AND origin_source = ?
                """,
                (train_number, start_date, origin_source),
            ).fetchone()
            if existing:
                trip_id = existing["id"]
                conn.execute("UPDATE trips SET ingested_at = ? WHERE id = ?", (now, trip_id))
                conn.execute("DELETE FROM stop_observations WHERE trip_id = ?", (trip_id,))
            else:
                cur = conn.execute(
                    """
                    INSERT INTO trips (train_number, start_date, origin_source, ingested_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (train_number, start_date, origin_source, now),
                )
                trip_id = cur.lastrowid

            rows = [
                (
                    trip_id,
                    idx,
                    stop.get("code"),
                    stop["name"],
                    stop.get("hour"),
                    stop.get("scheduled_ts"),
                    stop.get("actual_ts"),
                    stop.get("delay"),
                )
                for idx, stop in enumerate(stops)
            ]
            conn.executemany(
                """
                INSERT INTO stop_observations (
                    trip_id, stop_order, station_code, station_name,
                    scheduled_hour, scheduled_ts, actual_ts, delay_min
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_trips(
        self,
        train_number: str,
        origin_source: str | None = "railradar",
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Load persisted trips ordered most-recent first."""
        with self.connect() as conn:
            if origin_source:
                trip_rows = conn.execute(
                    """
                    SELECT id, train_number, start_date, origin_source, ingested_at
                    FROM trips
                    WHERE train_number = ? AND origin_source = ?
                    ORDER BY start_date DESC
                    LIMIT ?
                    """,
                    (train_number, origin_source, limit),
                ).fetchall()
            else:
                trip_rows = conn.execute(
                    """
                    SELECT id, train_number, start_date, origin_source, ingested_at
                    FROM trips
                    WHERE train_number = ?
                    ORDER BY start_date DESC
                    LIMIT ?
                    """,
                    (train_number, limit),
                ).fetchall()

            if not trip_rows:
                return []

            trip_ids = [r["id"] for r in trip_rows]
            placeholders = ",".join("?" for _ in trip_ids)
            stop_rows = conn.execute(
                f"""
                SELECT trip_id, stop_order, station_code, station_name,
                       scheduled_hour, scheduled_ts, actual_ts, delay_min
                FROM stop_observations
                WHERE trip_id IN ({placeholders})
                ORDER BY trip_id, stop_order ASC
                """,
                trip_ids,
            ).fetchall()

        stops_by_trip: dict[int, list[dict[str, Any]]] = {tid: [] for tid in trip_ids}
        for s in stop_rows:
            stops_by_trip[s["trip_id"]].append(
                {
                    "code": s["station_code"],
                    "name": s["station_name"],
                    "hour": s["scheduled_hour"],
                    "scheduled_ts": s["scheduled_ts"],
                    "actual_ts": s["actual_ts"],
                    "delay": s["delay_min"],
                }
            )

        return [
            {
                "train_number": tr["train_number"],
                "date": tr["start_date"],
                "origin_source": tr["origin_source"],
                "ingested_at": tr["ingested_at"],
                "stops": stops_by_trip[tr["id"]],
            }
            for tr in trip_rows
        ]

    def count_trips(self, train_number: str | None = None, origin_source: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if train_number:
            clauses.append("train_number = ?")
            params.append(train_number)
        if origin_source:
            clauses.append("origin_source = ?")
            params.append(origin_source)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self.connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM trips {where}", params).fetchone()
            return int(row["n"])

    def get_cache(self, key: str) -> Any | None:
        now = time.time()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT payload, expires_at FROM api_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] <= now:
                conn.execute("DELETE FROM api_cache WHERE cache_key = ?", (key,))
                return None
            return json.loads(row["payload"])

    def set_cache(self, key: str, payload: Any, ttl_seconds: int) -> None:
        expires_at = time.time() + ttl_seconds
        serialized = json.dumps(payload)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, payload, expires_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload = excluded.payload,
                    expires_at = excluded.expires_at
                """,
                (key, serialized, expires_at),
            )
