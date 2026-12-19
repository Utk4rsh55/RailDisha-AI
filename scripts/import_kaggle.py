"""Ingest Kaggle Indian Railways CSV files into SQLite and compressed Parquet."""

from __future__ import annotations

import json

from raildisha.config import get_settings
from raildisha.db import RailStore
from raildisha.kaggle_data import ingest_kaggle_dataset


def main() -> None:
    settings = get_settings()
    store = RailStore(settings.db_path)
    summary = ingest_kaggle_dataset(
        kaggle_dir=settings.kaggle_dir,
        store=store,
        parquet_path=settings.kaggle_parquet,
        force=True,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
