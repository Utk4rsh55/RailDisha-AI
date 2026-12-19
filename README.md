# RailDisha AI

**RailDisha AI** is a Data Science, Machine Learning, and Conversational Analytics application for Indian Railways train delay queries. It pairs **live running status from RailRadar** with **1 year of real historical Indian Railways logs** (36.5M+ station-level observations across 9,267 trains from Kaggle), descriptive & segment-level `pandas` analytics, LightGBM delay/risk prediction with SHAP explainability, an evaluated TF-IDF NLP intent classifier, and a React chat UI.

## Dataset & Storage

* **Historical Dataset:** [Indian Railways - Delay Dataset](https://www.kaggle.com/datasets/rxydenxd/indian-railways-delay-dataset) (`2025-02-08` to `2026-02-07`, 36.55M non-null station delay observations across 7,032 active trains, 9,267 train records, 8,963 stations, and 172,112 timetable stops).
* **Storage Layout:**
  * `data/raildisha.db` (SQLite): train metadata, station names/zones, ordered timetables (`schedules`), live `railradar` persisted trips, and TTL cache.
  * `data/kaggle_delays.parquet` (ZSTD Parquet, ~40 MB): globally sorted by `(train_no, date, station_no)` for millisecond predicate-pushdown lookups.

## Architecture

| Component | Responsibility |
| --- | --- |
| `raildisha/kaggle_data.py` | ETL from Kaggle CSVs into SQLite + sorted ZSTD Parquet, plus instant per-train trip loading and stratified ML sampling. |
| `raildisha/db.py` | SQLite persistence for stations, trains, ordered schedules, live RailRadar trips, and API cache. |
| `raildisha/railradar.py` | Authenticated RailRadar v1 client for live status, route averages, and dated trip persistence (`to_trip`). |
| `raildisha/analytics.py` | `pandas`/`numpy`/`scipy` analytics: destination delay mean/median/P90, late frequency, station hotspots, **route segment delay deltas** (`Station A → Station B`), day/time windows, Mann-Whitney tests, and train comparisons. |
| `raildisha/ml_pipeline.py` | Chronological feature engineering (`2025-02-08..2026-02-07`, shifted causal priors, timetable distance & month), **LightGBM Regressor & Classifier** (`MAE 23.28m` vs `43.35m` mean baseline, `ROC-AUC 0.870`), **SHAP** `TreeExplainer`, and **TF-IDF + LogisticRegression** NLP intent classifier. |
| `raildisha/agent.py` | Grounded conversational agent orchestrating live RailRadar status, Kaggle historical analytics, ML forecasts, multi-turn context, and side-by-side train comparisons. |
| `app.py` | Starlette + Uvicorn ASGI server exposing `/api/config`, `/api/chat`, `/api/metrics`, and serving the built React UI (`dist/`). |

## Quick Start

```sh
pip install -r requirements.txt
npm ci
npm run build
python -m scripts.import_kaggle
python -m scripts.train_models
python app.py
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173).

### Live Status Configuration (Optional)
Set `RAILRADAR_API_KEY` and `HISTORY_DAYS=10` in `.env` to enable live running status alongside the Kaggle historical dataset. Without an API key, live status is honestly reported as unavailable offline while all historical analytics and ML predictions run on the Kaggle dataset.

## Verify

```sh
pytest -v
npm test
```
