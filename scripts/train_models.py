"""Train and evaluate RailDisha AI's delay, risk, and NLP models on real Kaggle data."""

from __future__ import annotations

import json

from raildisha.config import get_settings
from raildisha.db import RailStore
from raildisha.kaggle_data import KaggleDataset, ingest_kaggle_dataset
from raildisha.ml_pipeline import train_and_evaluate


def main() -> None:
    settings = get_settings()
    store = RailStore(settings.db_path)
    ingest_summary = ingest_kaggle_dataset(
        kaggle_dir=settings.kaggle_dir,
        store=store,
        parquet_path=settings.kaggle_parquet,
        force=False,
    )
    kaggle = KaggleDataset(store=store, parquet_path=settings.kaggle_parquet)
    metrics = train_and_evaluate(kaggle, settings.artifacts_dir)
    print("Dataset:", json.dumps(ingest_summary))
    print("Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
