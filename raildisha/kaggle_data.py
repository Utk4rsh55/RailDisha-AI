"""ETL and fast Parquet/SQLite access for the Kaggle Indian Railways Delay Dataset."""

from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .db import RailStore

POPULAR_TRAIN_NUMBERS = [
    "22436",  # Vande Bharat Express (New Delhi -> Varanasi Jn)
    "12951",  # Mumbai Rajdhani (Mumbai Central -> New Delhi)
    "12002",  # Bhopal Shatabdi (New Delhi -> Rani Kamalapati)
    "12302",  # Kolkata Rajdhani (New Delhi -> Howrah Jn)
    "12050",  # Gatimaan Express (Hazrat Nizamuddin -> VGL Jhansi)
    "12627",  # Karnataka Express (KSR Bengaluru -> New Delhi)
    "12626",  # Kerala Express (New Delhi -> Thiruvananthapuram)
    "12123",  # Deccan Queen (Mumbai CSMT -> Pune Jn)
    "12953",  # August Kranti Rajdhani (Mumbai Central -> Hazrat Nizamuddin)
]

_UPPER_TOKENS = {"KSR", "VGL", "CSMT", "NZM", "DD", "AC", "MEMU", "DEMU", "EMU", "MMCT", "NDLS", "HWH", "SBC"}
_TRAIN_EXPANSIONS = {
    "EXP": "Express",
    "EXPRES": "Express",
    "RJDHNI": "Rajdhani",
    "RAJDHNI": "Rajdhani",
    "SHTBDI": "Shatabdi",
    "SF": "Superfast",
    "SPL": "Special",
    "PASS": "Passenger",
}


def format_station_name(raw: str | None, fallback: str = "") -> str:
    if not raw or not isinstance(raw, str) or not raw.strip():
        return fallback
    words = raw.strip().split()
    out = []
    for w in words:
        u = w.upper()
        if u in _UPPER_TOKENS:
            out.append(u)
        elif u == "JN":
            out.append("Jn")
        elif u == "CY":
            out.append("City")
        elif u == "CNTL":
            out.append("Central")
        elif u == "TERM":
            out.append("Terminus")
        elif u == "C":
            out.append("C")
        else:
            out.append(w.capitalize())
    return " ".join(out)


def format_train_name(raw: str | None, fallback: str = "") -> str:
    if not raw or not isinstance(raw, str) or not raw.strip():
        return fallback
    words = raw.strip().split()
    out = []
    for w in words:
        u = w.upper()
        if u in _TRAIN_EXPANSIONS:
            out.append(_TRAIN_EXPANSIONS[u])
        elif u in _UPPER_TOKENS:
            out.append(u)
        else:
            out.append(w.capitalize())
    return " ".join(out)


def _parse_hour(time_str: Any) -> int | None:
    if not isinstance(time_str, str) or ":" not in time_str:
        return None
    try:
        h = int(time_str.split(":", 1)[0])
        return h if 0 <= h <= 23 else None
    except ValueError:
        return None


def ingest_kaggle_dataset(
    kaggle_dir: Path,
    store: RailStore,
    parquet_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest Kaggle CSVs into SQLite (stations, trains, schedules) and sorted ZSTD Parquet (delays)."""
    if not force and parquet_path.exists() and store.count_trains() > 0 and store.count_schedules() > 0:
        meta = pq.read_metadata(parquet_path)
        return {
            "trains": store.count_trains(),
            "schedules": store.count_schedules(),
            "delay_rows": meta.num_rows,
            "parquet_mb": round(parquet_path.stat().st_size / (1024 * 1024), 1),
        }

    stations_csv = kaggle_dir / "station_full_names.csv"
    trains_csv = kaggle_dir / "train_details.csv"
    sched_csv = kaggle_dir / "combined_schedule.csv"
    delay_csv = kaggle_dir / "combined_delay.csv"
    for req in (stations_csv, trains_csv, sched_csv, delay_csv):
        if not req.exists():
            raise FileNotFoundError(f"Missing Kaggle CSV: {req}")

    # 1. Load stations
    sf = pd.read_csv(stations_csv, dtype=str).fillna("")
    station_map: dict[str, str] = {}
    station_rows: list[tuple[str, str, str | None]] = []
    for row in sf.itertuples(index=False):
        code = str(row.station_name).strip()
        if not code:
            continue
        pretty = format_station_name(row.station_full_name, code)
        station_map[code] = pretty
        zone = str(row.station_zone).strip() or None
        station_rows.append((code, pretty, zone))

    # 2. Load schedules
    cs = pd.read_csv(sched_csv, dtype={"train_no": str, "station_name": str})
    cs["train_no"] = cs["train_no"].astype(str).str.strip()
    cs["station_name"] = cs["station_name"].astype(str).str.strip()
    cs = cs.sort_values(["train_no", "station_no"])

    endpoints: dict[str, tuple[str, str]] = {}
    schedule_rows: list[tuple[Any, ...]] = []
    for train_no, grp in cs.groupby("train_no", sort=False):
        codes = grp["station_name"].tolist()
        src_name = station_map.get(codes[0], codes[0])
        dst_name = station_map.get(codes[-1], codes[-1])
        endpoints[str(train_no)] = (src_name, dst_name)
        for row in grp.itertuples(index=False):
            code = str(row.station_name)
            arr_t = None if pd.isna(row.arrival_time) else str(row.arrival_time)
            dep_t = None if pd.isna(row.departure_time) else str(row.departure_time)
            sched_hr = _parse_hour(arr_t)
            if sched_hr is None:
                sched_hr = _parse_hour(dep_t)
            dist = None if pd.isna(row.distance_from_origin) else float(row.distance_from_origin)
            arr_d = None if pd.isna(row.arrival_day) else int(row.arrival_day)
            dep_d = None if pd.isna(row.departure_day) else int(row.departure_day)
            schedule_rows.append(
                (
                    str(train_no),
                    int(row.station_no),
                    code,
                    station_map.get(code, code),
                    dist,
                    arr_d,
                    arr_t,
                    dep_d,
                    dep_t,
                    sched_hr,
                )
            )

    # 3. Load train details (deduplicated, preferring specialized type_code over PRM-TRAINS duplicate)
    td = pd.read_csv(trains_csv, dtype=str).fillna("")
    td["train_no"] = td["train_no"].str.strip()
    priority = {"RAJ-TRAINS": 0, "T18-TRAINS": 1, "SHT-TRAINS": 2, "GRB-TRAINS": 3, "SF-TRAINS": 4, "EXP-TRAINS": 5}
    td["_prio"] = td["type_code"].map(lambda x: priority.get(x, 9))
    td = td.sort_values(["train_no", "_prio"]).drop_duplicates(subset=["train_no"], keep="first")

    now = datetime.now(timezone.utc).isoformat()
    train_rows: list[tuple[Any, ...]] = []
    seen_trains: set[str] = set()
    for row in td.itertuples(index=False):
        num = str(row.train_no)
        seen_trains.add(num)
        src_name, dst_name = endpoints.get(num, (None, None))
        train_rows.append(
            (
                num,
                format_train_name(row.train_name, num),
                str(row.type_code) or None,
                src_name,
                dst_name,
                "kaggle",
                now,
            )
        )
    # Include any scheduled trains missing from train_details.csv
    for num, (src_name, dst_name) in endpoints.items():
        if num not in seen_trains:
            train_rows.append((num, f"Train {num}", None, src_name, dst_name, "kaggle", now))

    with store.connect() as conn:
        conn.execute("DELETE FROM schedules")
        conn.execute("DELETE FROM stations")
        conn.execute("DELETE FROM trains WHERE origin_source = 'kaggle'")
        conn.executemany("INSERT OR REPLACE INTO stations (code, name, zone) VALUES (?, ?, ?)", station_rows)
        conn.executemany(
            """
            INSERT OR REPLACE INTO trains
            (number, name, type_code, source_name, dest_name, origin_source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            train_rows,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO schedules (
                train_number, stop_order, station_code, station_name,
                distance_km, arrival_day, arrival_time, departure_day, departure_time, scheduled_hour
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            schedule_rows,
        )

    # 4. Bucket-sort 38M-row combined_delay.csv into a globally sorted ZSTD Parquet file
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = parquet_path.parent / "_tmp_buckets"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            ("train_no", pa.string()),
            ("date", pa.string()),
            ("station_no", pa.int16()),
            ("station_code", pa.string()),
            ("delay", pa.int32()),
        ]
    )
    bucket_writers: dict[str, pq.ParquetWriter] = {}
    try:
        for chunk in pd.read_csv(
            delay_csv,
            dtype={"date": str, "station_no": "int16", "station_name": str, "train_no": str},
            chunksize=1_000_000,
        ):
            chunk = chunk.dropna(subset=["delay", "date", "train_no", "station_name"])
            if chunk.empty:
                continue
            chunk["train_no"] = chunk["train_no"].str.strip()
            chunk["station_code"] = chunk["station_name"].str.strip()
            chunk["delay"] = chunk["delay"].round().astype("int32")
            chunk["_b"] = chunk["train_no"].str[0]

            for b_key, sub in chunk.groupby("_b", sort=False):
                tbl = pa.Table.from_pandas(
                    sub[["train_no", "date", "station_no", "station_code", "delay"]],
                    schema=schema,
                    preserve_index=False,
                )
                if b_key not in bucket_writers:
                    bucket_writers[b_key] = pq.ParquetWriter(
                        tmp_dir / f"b_{b_key}.parquet",
                        schema,
                        compression="snappy",
                    )
                bucket_writers[b_key].write_table(tbl)
    finally:
        for w in bucket_writers.values():
            w.close()

    total_rows = 0
    tmp_out = parquet_path.with_suffix(".parquet.tmp")
    writer = pq.ParquetWriter(tmp_out, schema, compression="zstd")
    try:
        for b_key in sorted(bucket_writers.keys()):
            b_file = tmp_dir / f"b_{b_key}.parquet"
            df_b = pd.read_parquet(b_file)
            df_b.sort_values(["train_no", "date", "station_no"], inplace=True, kind="mergesort")
            total_rows += len(df_b)
            tbl = pa.Table.from_pandas(df_b, schema=schema, preserve_index=False)
            writer.write_table(tbl, row_group_size=200_000)
    finally:
        writer.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if parquet_path.exists():
        parquet_path.unlink()
    tmp_out.rename(parquet_path)

    return {
        "trains": store.count_trains(),
        "schedules": store.count_schedules(),
        "delay_rows": total_rows,
        "parquet_mb": round(parquet_path.stat().st_size / (1024 * 1024), 1),
    }


class KaggleDataset:
    """Fast query interface over the ingested Kaggle Parquet + SQLite stores."""

    def __init__(self, store: RailStore, parquet_path: Path) -> None:
        self.store = store
        self.parquet_path = Path(parquet_path)

    @property
    def available(self) -> bool:
        return self.parquet_path.exists() and self.store.count_trains() > 0

    def get_trips(self, train_number: str, limit: int = 30) -> list[dict[str, Any]]:
        """Retrieve completed historical trips for a train from Parquet + SQLite schedule."""
        if not self.parquet_path.exists():
            return []
        table = pq.read_table(
            self.parquet_path,
            filters=[("train_no", "==", str(train_number))],
            columns=["date", "station_no", "station_code", "delay"],
        )
        if table.num_rows == 0:
            return []

        df = table.to_pandas()
        sched = self.store.get_schedule(train_number)
        sched_by_order = {int(s["stop_order"]): s for s in sched}
        max_sched_order = max(sched_by_order.keys()) if sched_by_order else int(df["station_no"].max())

        # Group by start date descending; keep trips that reached the final scheduled stop
        trips: list[dict[str, Any]] = []
        for trip_date, grp in df.groupby("date", sort=False):
            grp_sorted = grp.sort_values("station_no")
            last_order = int(grp_sorted["station_no"].iloc[-1])
            if last_order < max_sched_order:
                continue
            stops: list[dict[str, Any]] = []
            for row in grp_sorted.itertuples(index=False):
                order = int(row.station_no)
                meta = sched_by_order.get(order) or {}
                code = str(row.station_code)
                stops.append(
                    {
                        "stop_order": order,
                        "code": code,
                        "name": meta.get("station_name") or code,
                        "hour": meta.get("scheduled_hour"),
                        "distance_km": meta.get("distance_km"),
                        "delay": int(row.delay),
                    }
                )
            trips.append({"date": str(trip_date), "stops": stops})

        trips.sort(key=lambda t: t["date"], reverse=True)
        return trips[:limit]

    def sample_training_dataframe(self, max_trains: int = 250) -> pd.DataFrame:
        """Load real multi-month observations across diverse major trains for ML training."""
        if not self.parquet_path.exists():
            return pd.DataFrame()

        with self.store.connect() as conn:
            # Select popular trains + stratified mix across major categories
            selected: list[str] = list(POPULAR_TRAIN_NUMBERS)
            rows = conn.execute(
                """
                SELECT t.number
                FROM trains t
                JOIN (
                    SELECT train_number, COUNT(*) AS n_stops
                    FROM schedules
                    GROUP BY train_number
                    HAVING n_stops >= 4 AND n_stops <= 35
                ) s ON s.train_number = t.number
                WHERE t.origin_source = 'kaggle'
                  AND t.type_code IN ('RAJ-TRAINS','T18-TRAINS','SHT-TRAINS','GRB-TRAINS','PRM-TRAINS','SF-TRAINS','EXP-TRAINS')
                  AND LENGTH(t.number) = 5
                ORDER BY
                    CASE t.type_code
                        WHEN 'RAJ-TRAINS' THEN 0
                        WHEN 'T18-TRAINS' THEN 1
                        WHEN 'SHT-TRAINS' THEN 2
                        WHEN 'GRB-TRAINS' THEN 3
                        WHEN 'PRM-TRAINS' THEN 4
                        WHEN 'SF-TRAINS' THEN 5
                        ELSE 6
                    END,
                    t.number ASC
                LIMIT ?
                """,
                (max_trains,),
            ).fetchall()
            for r in rows:
                if r["number"] not in selected:
                    selected.append(r["number"])
            selected = selected[:max_trains]

            placeholders = ",".join("?" for _ in selected)
            sched_rows = conn.execute(
                f"""
                SELECT train_number AS train_no, stop_order AS station_no,
                       station_name, distance_km, scheduled_hour
                FROM schedules
                WHERE train_number IN ({placeholders})
                """,
                selected,
            ).fetchall()

        sched_df = pd.DataFrame([dict(r) for r in sched_rows])
        if sched_df.empty:
            return pd.DataFrame()

        table = pq.read_table(
            self.parquet_path,
            filters=[("train_no", "in", selected)],
            columns=["train_no", "date", "station_no", "station_code", "delay"],
        )
        delay_df = table.to_pandas()
        if delay_df.empty:
            return pd.DataFrame()

        merged = delay_df.merge(sched_df, on=["train_no", "station_no"], how="inner")
        merged["station_name"] = merged["station_name"].fillna(merged["station_code"])
        merged["distance_km"] = merged["distance_km"].fillna(0.0)
        return merged

    def popular_trains(self) -> list[dict[str, Any]]:
        """Return popular real trains with metadata from SQLite."""
        return self.store.list_trains_by_numbers(POPULAR_TRAIN_NUMBERS)
