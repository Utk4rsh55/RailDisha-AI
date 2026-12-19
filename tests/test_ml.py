"""Tests for feature engineering, LightGBM training/evaluation, SHAP, and TF-IDF intent model."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from raildisha.config import get_settings
from raildisha.db import RailStore
from raildisha.kaggle_data import KaggleDataset
from raildisha.ml_pipeline import MLPredictor, build_feature_dataframe, train_and_evaluate


def test_ml_pipeline_training_and_shap_on_fixture(tmp_path: Path):
    store = RailStore(tmp_path / "ml.db")
    with store.connect() as conn:
        for t_idx in range(5):
            num = f"1295{t_idx}"
            conn.execute(
                "INSERT INTO trains VALUES (?, ?, 'RAJ-TRAINS', 'Start', 'End', 'kaggle', '2026-01-01')",
                (num, f"Test Rajdhani {t_idx}"),
            )
            for s in range(1, 5):
                conn.execute(
                    "INSERT INTO schedules VALUES (?, ?, ?, ?, ?, 1, '10:00', 1, '10:05', ?)",
                    (num, s, f"ST{s}", f"Station {s}", float((s - 1) * 150), 8 + s * 2),
                )

    rows = []
    for d in range(40):
        dt = f"2025-{(d // 28) + 1:02d}-{(d % 28) + 1:02d}"
        for t_idx in range(5):
            num = f"1295{t_idx}"
            base = (d % 7) * 3 + t_idx * 2
            for s in range(1, 5):
                rows.append(
                    {
                        "train_no": num,
                        "date": dt,
                        "station_no": s,
                        "station_code": f"ST{s}",
                        "delay": int(base + s * 4 - (5 if s == 4 else 0)),
                    }
                )
    pq_path = tmp_path / "delays.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), pq_path)

    kaggle = KaggleDataset(store=store, parquet_path=pq_path)
    raw = kaggle.sample_training_dataframe(max_trains=10)
    df = build_feature_dataframe(raw)
    assert not df.empty
    assert {"distance_km", "remaining_distance_km", "month", "train_hist_avg_delay"}.issubset(df.columns)

    artifacts = tmp_path / "artifacts"
    metrics = train_and_evaluate(kaggle, artifacts, max_trains=10)
    assert metrics["delay_models"]["regression"]["mae_minutes"] <= metrics["delay_models"]["regression"]["baseline_mean_mae_minutes"]
    assert metrics["intent_model"]["cv_accuracy"] >= 0.65

    predictor = MLPredictor(artifacts, kaggle=kaggle)
    sched = store.get_schedule("12950")
    pred = predictor.predict_delay(
        train_number="12950",
        status={"delay": 15, "location": "Station 2"},
        stats={"avg": 12.0},
        schedule=sched,
    )
    assert pred is not None
    assert pred["grounded_on_live"] is True
    assert len(pred["top_drivers"]) >= 1


def test_production_kaggle_artifacts_and_intent_model():
    cfg = get_settings()
    kaggle = KaggleDataset(store=RailStore(cfg.db_path), parquet_path=cfg.kaggle_parquet)
    predictor = MLPredictor(cfg.artifacts_dir, kaggle=kaggle)
    assert predictor.metrics["delay_models"]["train_rows"] > 100000
    assert predictor.metrics["delay_models"]["classification"]["roc_auc"] > 0.80

    intent, conf = predictor.classify_intent("How many times was 12951 late?")
    assert intent == "history"
    assert conf > 0.5
    intent_pred, _ = predictor.classify_intent("Will train 22436 arrive late today?")
    assert intent_pred == "predict"
    intent_unsup, _ = predictor.classify_intent("can you book a ticket for train12952")
    assert intent_unsup == "unsupported"
