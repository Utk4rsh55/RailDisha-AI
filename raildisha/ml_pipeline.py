"""ML pipeline trained on real Kaggle Indian Railways logs: LightGBM delay/risk prediction, SHAP, and TF-IDF NLP."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .db import RailStore
from .kaggle_data import KaggleDataset

IST_TZ = timezone(timedelta(hours=5, minutes=30))

FEATURE_COLUMNS = [
    "current_delay",
    "progress_ratio",
    "remaining_stops",
    "distance_km",
    "remaining_distance_km",
    "scheduled_hour",
    "is_night_hour",
    "day_of_week",
    "is_weekend",
    "month",
    "train_hist_avg_delay",
    "station_hist_remaining_delta",
]

FEATURE_LABELS = {
    "current_delay": "Current running delay",
    "progress_ratio": "Route progress",
    "remaining_stops": "Remaining stops ahead",
    "distance_km": "Distance covered (km)",
    "remaining_distance_km": "Remaining distance (km)",
    "scheduled_hour": "Scheduled arrival hour (IST)",
    "is_night_hour": "Late-night / early-morning window",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend travel window",
    "month": "Season / month",
    "train_hist_avg_delay": "Train historical avg delay",
    "station_hist_remaining_delta": "Typical downstream delay change",
}

INTENT_SAMPLES: list[tuple[str, str]] = [
    # status
    ("What is the current status of train 12951?", "status"),
    ("Where is 22436 right now?", "status"),
    ("Is Mumbai Rajdhani running late today?", "status"),
    ("Live tracking for Vande Bharat Express", "status"),
    ("Current position and next stop of 12302", "status"),
    ("Is it on time right now?", "status"),
    ("Check live running status of Shatabdi Express", "status"),
    ("How many minutes behind schedule is 12627 currently?", "status"),
    ("Where has Kerala Express reached?", "status"),
    ("Give me a live update on 12953", "status"),
    ("Is Deccan Queen currently running on time?", "status"),
    ("Live status", "status"),
    ("Running status of Gatimaan Express", "status"),
    ("Where is it at the moment?", "status"),
    ("Has 12951 departed yet?", "status"),
    ("Current delay of train 22436", "status"),
    ("Where is train 12951 located right now?", "status"),
    ("What is the live delay of 12002 today?", "status"),
    ("Show current location and running status", "status"),
    ("Is it currently running on schedule?", "status"),
    # history
    ("How often is this train late?", "history"),
    ("What is its average delay over the last 10 trips?", "history"),
    ("How many times was 12951 late?", "history"),
    ("Is Vande Bharat usually delayed?", "history"),
    ("Show recent delay patterns for 12302", "history"),
    ("What is the punctuality record over the past 5 runs?", "history"),
    ("Average delay for last 7 trips", "history"),
    ("Does this train frequently run late?", "history"),
    ("Historical delay trend for Karnataka Express", "history"),
    ("How reliable is 12002 normally?", "history"),
    ("What percentage of recent trips arrived late?", "history"),
    ("How often does Kerala Express arrive behind schedule?", "history"),
    ("Recent trip delay history for 12953", "history"),
    ("Is it normally on time?", "history"),
    ("Past 10 days delay summary", "history"),
    ("How many of the last 8 runs were delayed?", "history"),
    ("What is the mean delay across recent trips?", "history"),
    ("Does this train have a history of running late?", "history"),
    ("How often does it arrive on time?", "history"),
    ("Average arrival delay over past trips", "history"),
    # stations
    ("Which stations have the most delays?", "stations"),
    ("Which stations on this route have the highest delay frequency?", "stations"),
    ("Which route segments cause the most delays?", "stations"),
    ("Where does delay build up along the route?", "stations"),
    ("Identify bottleneck stations and segments for 22436", "stations"),
    ("Station-level delay breakdown for Rajdhani", "stations"),
    ("What is the most delay-prone segment?", "stations"),
    ("Which stop has the worst arrival rate?", "stations"),
    ("Show station hotspots on this route", "stations"),
    ("Between which two stations does it lose the most time?", "stations"),
    ("Where does 12627 get delayed the most?", "stations"),
    ("Route segment delay analysis", "stations"),
    ("Which stops are worst?", "stations"),
    ("Station trends for 12951", "stations"),
    ("Does Prayagraj Jn have frequent delays?", "stations"),
    ("Where do delays accumulate on the route?", "stations"),
    ("Which station has the most late arrivals?", "stations"),
    ("Analyze route segment delays", "stations"),
    ("Which route leg adds the most delay?", "stations"),
    ("Show delay-prone stations along the route", "stations"),
    # time
    ("Is it more delayed on weekends?", "time"),
    ("Is this train more delayed during certain times or days?", "time"),
    ("Which days and times have the longest delays?", "time"),
    ("What about Mondays?", "time"),
    ("Are delays worse on Friday or Saturday?", "time"),
    ("Peak delay hours for 12302", "time"),
    ("Compare weekday versus weekend performance", "time"),
    ("Does night travel cause more delays?", "time"),
    ("Morning vs evening delays for this train", "time"),
    ("What about weekends?", "time"),
    ("Which time window is worst in IST?", "time"),
    ("Are Sunday departures more delayed?", "time"),
    ("Time-of-day delay trend for 12626", "time"),
    ("When is this train most likely to be delayed?", "time"),
    ("Day of week delay breakdown", "time"),
    ("Is afternoon or night worse?", "time"),
    ("Are weekdays better than weekends?", "time"),
    ("Which peak hours see the highest delays?", "time"),
    ("Show delays by departure day and time window", "time"),
    ("How do Tuesday departures perform?", "time"),
    # predict
    ("Will train 22436 arrive late today?", "predict"),
    ("Predict the final delay for 12302", "predict"),
    ("What is the expected arrival delay at destination?", "predict"),
    ("How late is it likely to reach Varanasi?", "predict"),
    ("What is the ML delay forecast for this train?", "predict"),
    ("Forecast arrival delay risk", "predict"),
    ("How risky is this trip for being late?", "predict"),
    ("Predict if 12951 will be delayed", "predict"),
    ("Estimate destination delay based on current status", "predict"),
    ("Why is the model predicting a delay?", "predict"),
    ("What factors drive the predicted delay?", "predict"),
    ("Will it recover time or get more delayed?", "predict"),
    ("What is the predicted delay for this train?", "predict"),
    ("Forecast whether this train will be late", "predict"),
    ("Estimate the late arrival probability", "predict"),
    ("Predict expected delay minutes at destination", "predict"),
    # compare
    ("Compare 12951 and 12302", "compare"),
    ("Which is more punctual: 12951 or 12302?", "compare"),
    ("Compare Mumbai Rajdhani vs Kolkata Rajdhani", "compare"),
    ("22436 vs 12002 delay comparison", "compare"),
    ("Which train is more reliable between 12627 and 12626?", "compare"),
    ("Compare trains 12002 and 12050", "compare"),
    ("How does 12951 compare against 12953?", "compare"),
    ("Which has better punctuality, Shatabdi or Gatimaan?", "compare"),
    ("Compare the delay history of two trains", "compare"),
    ("Compare 22436 versus 12302", "compare"),
    ("Which train runs on time more often: A or B?", "compare"),
    ("Side by side comparison of two trains", "compare"),
    # unsupported (out-of-scope: booking, PNR, seats, fares, cancellations, general)
    ("Can you book a ticket for train 12952?", "unsupported"),
    ("Book two AC 3 tier tickets on 12951", "unsupported"),
    ("Reserve a seat from New Delhi to Mumbai", "unsupported"),
    ("How do I book a tatkal ticket on IRCTC?", "unsupported"),
    ("Check my PNR status", "unsupported"),
    ("What is the seat availability in 12951 tomorrow?", "unsupported"),
    ("Will my waitlist RAC ticket get confirmed?", "unsupported"),
    ("How much is the ticket fare for Rajdhani Express?", "unsupported"),
    ("Cancel my train ticket and get a refund", "unsupported"),
    ("Order food on train 22436", "unsupported"),
    ("Which platform does train 12951 arrive on?", "unsupported"),
    ("What is the weather in Mumbai today?", "unsupported"),
    ("Tell me a joke", "unsupported"),
    ("Book a train for me", "unsupported"),
    ("Check ticket price and berth availability", "unsupported"),
    ("Can you confirm my WL ticket?", "unsupported"),
]


def build_feature_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Build chronologically ordered, leakage-free ML features from real stop-level observations."""
    if raw.empty:
        return pd.DataFrame()

    df = raw.dropna(subset=["delay", "scheduled_hour", "date", "station_no"]).copy()
    if df.empty:
        return pd.DataFrame()

    df["delay"] = df["delay"].astype(float)
    df["scheduled_hour"] = df["scheduled_hour"].astype(int)
    df["station_no"] = df["station_no"].astype(int)
    df["distance_km"] = df["distance_km"].fillna(0.0).astype(float)
    df["train_no"] = df["train_no"].astype(str)

    # Identify destination outcome and total distance for each (train_no, date) trip
    trip_meta = (
        df.sort_values("station_no")
        .groupby(["train_no", "date"], as_index=False)
        .agg(
            min_order=("station_no", "min"),
            max_order=("station_no", "max"),
            total_distance_km=("distance_km", "max"),
            dest_delay=("delay", "last"),
            n_stops=("station_no", "count"),
        )
        .sort_values(["train_no", "date"])
    )
    trip_meta = trip_meta[trip_meta["n_stops"] >= 2].copy()
    if trip_meta.empty:
        return pd.DataFrame()

    # Strictly causal shifted expanding historical mean per train (zero target leakage)
    trip_meta["train_hist_avg_delay"] = (
        trip_meta.groupby("train_no")["dest_delay"]
        .transform(lambda s: np.maximum(0.0, s).expanding().mean().shift(1))
    )
    global_mean = float(np.mean(np.maximum(0.0, trip_meta["dest_delay"])))
    trip_meta["train_hist_avg_delay"] = trip_meta["train_hist_avg_delay"].fillna(global_mean)

    merged = df.merge(
        trip_meta[
            ["train_no", "date", "min_order", "max_order", "total_distance_km", "dest_delay", "train_hist_avg_delay"]
        ],
        on=["train_no", "date"],
        how="inner",
    )
    # Keep intermediate stops (remaining_stops >= 1) so model predicts future destination arrival
    merged = merged[merged["station_no"] < merged["max_order"]].copy()
    if merged.empty:
        return pd.DataFrame()

    merged["remaining_delta_actual"] = merged["dest_delay"] - merged["delay"]
    merged = merged.sort_values(["train_no", "station_name", "date"])
    merged["station_hist_remaining_delta"] = (
        merged.groupby(["train_no", "station_name"])["remaining_delta_actual"]
        .transform(lambda s: s.expanding().mean().shift(1))
        .fillna(0.0)
    )

    dates = pd.to_datetime(merged["date"])
    span = (merged["max_order"] - merged["min_order"]).clip(lower=1)
    merged["current_delay"] = merged["delay"]
    merged["progress_ratio"] = (merged["station_no"] - merged["min_order"]) / span
    merged["remaining_stops"] = merged["max_order"] - merged["station_no"]
    merged["remaining_distance_km"] = (merged["total_distance_km"] - merged["distance_km"]).clip(lower=0.0)
    merged["is_night_hour"] = (merged["scheduled_hour"] < 6).astype(int)
    merged["day_of_week"] = dates.dt.day_of_week.astype(int)
    merged["is_weekend"] = merged["day_of_week"].isin([5, 6]).astype(int)
    merged["month"] = dates.dt.month.astype(int)
    merged["target_delay"] = np.maximum(0.0, merged["dest_delay"])
    merged["target_late"] = (merged["dest_delay"] > 0).astype(int)

    return merged.sort_values(["date", "train_no", "station_no"]).reset_index(drop=True)


def train_and_evaluate(
    kaggle: KaggleDataset,
    artifacts_dir: Path,
    max_trains: int = 250,
) -> dict[str, Any]:
    """Train delay regression, late-risk classification, and TF-IDF intent models on real Kaggle data."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw = kaggle.sample_training_dataframe(max_trains=max_trains)
    df = build_feature_dataframe(raw)
    if df.empty or len(df) < 100:
        raise ValueError("Not enough real Kaggle observations to train ML models.")

    # Chronological 75/25 split by unique trip dates (no future leakage)
    unique_dates = sorted(df["date"].unique())
    split_idx = max(1, int(len(unique_dates) * 0.75))
    split_date = str(unique_dates[min(split_idx, len(unique_dates) - 1)])
    train_df = df[df["date"] < split_date]
    test_df = df[df["date"] >= split_date]
    if len(train_df) < 50 or len(test_df) < 20:
        cut = int(len(df) * 0.75)
        train_df, test_df = df.iloc[:cut], df.iloc[cut:]

    X_train = train_df[FEATURE_COLUMNS]
    y_train_reg = train_df["target_delay"]
    y_train_clf = train_df["target_late"]

    X_test = test_df[FEATURE_COLUMNS]
    y_test_reg = test_df["target_delay"]
    y_test_clf = test_df["target_late"]

    reg_params = {
        "n_estimators": 220,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": 42,
        "verbose": -1,
    }
    clf_params = {
        "n_estimators": 220,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": 42,
        "verbose": -1,
    }

    reg_eval = LGBMRegressor(**reg_params)
    reg_eval.fit(X_train, y_train_reg)
    pred_reg = np.maximum(0.0, reg_eval.predict(X_test))

    clf_eval = LGBMClassifier(**clf_params)
    clf_eval.fit(X_train, y_train_clf)
    pred_prob = clf_eval.predict_proba(X_test)[:, 1]
    pred_cls = (pred_prob >= 0.5).astype(int)

    baseline_mean_pred = np.full(len(y_test_reg), float(y_train_reg.mean()))
    baseline_persist_pred = np.maximum(0.0, X_test["current_delay"].to_numpy(dtype=float))

    delay_metrics = {
        "dataset": "Kaggle Indian Railways Delay Dataset (rxydenxd/indian-railways-delay-dataset)",
        "date_range": {"start": str(unique_dates[0]), "end": str(unique_dates[-1])},
        "trains_sampled": int(df["train_no"].nunique()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "split_date": split_date,
        "regression": {
            "model": "LightGBM Regressor",
            "mae_minutes": round(float(mean_absolute_error(y_test_reg, pred_reg)), 2),
            "rmse_minutes": round(float(root_mean_squared_error(y_test_reg, pred_reg)), 2),
            "r2": round(float(r2_score(y_test_reg, pred_reg)), 3),
            "baseline_mean_mae_minutes": round(float(mean_absolute_error(y_test_reg, baseline_mean_pred)), 2),
            "baseline_persistence_mae_minutes": round(
                float(mean_absolute_error(y_test_reg, baseline_persist_pred)), 2
            ),
        },
        "classification": {
            "model": "LightGBM Classifier (delay > 0 min)",
            "accuracy": round(float(accuracy_score(y_test_clf, pred_cls)), 3),
            "f1": round(float(f1_score(y_test_clf, pred_cls, zero_division=0)), 3),
            "roc_auc": round(
                float(roc_auc_score(y_test_clf, pred_prob))
                if len(np.unique(y_test_clf)) > 1
                else 0.5,
                3,
            ),
        },
    }

    # Refit final models on all sampled real observations
    X_all = df[FEATURE_COLUMNS]
    reg_final = LGBMRegressor(**reg_params).fit(X_all, df["target_delay"])
    clf_final = LGBMClassifier(**clf_params).fit(X_all, df["target_late"])

    station_priors = (
        df.groupby(["train_no", "station_name"])["remaining_delta_actual"].mean().round(2).to_dict()
    )
    train_priors = df.groupby("train_no")["target_delay"].mean().round(2).to_dict()
    route_lengths = df.groupby("train_no")["max_order"].max().to_dict()

    joblib.dump(
        {
            "regressor": reg_final,
            "classifier": clf_final,
            "station_priors": {f"{k[0]}::{k[1]}": float(v) for k, v in station_priors.items()},
            "train_priors": {str(k): float(v) for k, v in train_priors.items()},
            "route_lengths": {str(k): int(v) for k, v in route_lengths.items()},
            "global_avg_delay": round(float(df["target_delay"].mean()), 2),
        },
        artifacts_dir / "delay_models.joblib",
    )

    # Train & 5-fold CV evaluate TF-IDF + LogisticRegression intent classifier
    texts = [re.sub(r"\b\d{5}\b", "train_num", t) for t, _ in INTENT_SAMPLES]
    labels = [lbl for _, lbl in INTENT_SAMPLES]
    intent_pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, alpha=0.1, random_state=42)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = cross_val_predict(intent_pipeline, texts, labels, cv=cv)
    intent_metrics = {
        "model": "TF-IDF (1-2 ngrams) + LogisticRegression",
        "samples": len(texts),
        "classes": sorted(set(labels)),
        "cv_folds": 5,
        "cv_accuracy": round(float(accuracy_score(labels, cv_preds)), 3),
        "cv_macro_f1": round(float(f1_score(labels, cv_preds, average="macro")), 3),
    }
    intent_pipeline.fit(texts, labels)
    joblib.dump(intent_pipeline, artifacts_dir / "intent_model.joblib")

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "delay_models": delay_metrics,
        "intent_model": intent_metrics,
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class MLPredictor:
    """Inference wrapper for delay regression, late-risk classification, SHAP attribution, and NLP intent."""

    def __init__(self, artifacts_dir: Path, kaggle: KaggleDataset | None = None) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        delay_path = self.artifacts_dir / "delay_models.joblib"
        intent_path = self.artifacts_dir / "intent_model.joblib"
        metrics_path = self.artifacts_dir / "metrics.json"

        if not delay_path.exists() or not intent_path.exists():
            if kaggle is None or not kaggle.available:
                raise FileNotFoundError("ML artifacts missing and Kaggle dataset not yet ingested.")
            train_and_evaluate(kaggle, self.artifacts_dir)

        bundle = joblib.load(delay_path)
        self.regressor: LGBMRegressor = bundle["regressor"]
        self.classifier: LGBMClassifier = bundle["classifier"]
        self.station_priors: dict[str, float] = bundle["station_priors"]
        self.train_priors: dict[str, float] = bundle["train_priors"]
        self.route_lengths: dict[str, int] = bundle["route_lengths"]
        self.global_avg_delay: float = bundle["global_avg_delay"]
        self.intent_model: Pipeline = joblib.load(intent_path)
        self.metrics: dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else {}
        )
        self._reg_explainer = shap.TreeExplainer(self.regressor)

    def classify_intent(self, message: str) -> tuple[str, float]:
        """Predict query intent with confidence score and deterministic safety guards."""
        q = re.sub(r"[^a-z0-9]+", " ", message.lower()).strip()
        if not q:
            return "status", 1.0

        numbers = set(re.findall(r"\b\d{5}\b", q))
        if re.search(
            r"\b(book|booking|tickets?|reserve|reservation|pnr|seats?|berths?|fare|fares|price|cancel|cancellation|refund|tatkal|rac|waitlist|wl|irctc|food|meal|confirm)\b",
            q,
        ) and not re.search(r"\b(delay|delayed|delays|late|running status|punctual)\b", q):
            return "unsupported", 0.98
        if len(numbers) > 1 or re.search(r"\b(compare|vs|versus)\b", q):
            return "compare", 0.99
        if re.search(r"\b(predict|forecast|expected|likely|risk|will .* arrive|will .* be)\b", q):
            return "predict", 0.95
        if re.search(r"\b(station|stations|segments?|stops|route|hotspots?|bottlenecks?)\b", q):
            return "stations", 0.95
        if re.search(r"\bhow many times\b", q):
            return "history", 0.95
        if re.search(
            r"\b(days?|times|hours?|weekdays?|weekends?|(?:mon|tues|wednes|thurs|fri|satur|sun)days?)\b",
            q,
        ):
            return "time", 0.95
        if re.search(r"\b(on time|right now|live status)\b", q) and not re.search(
            r"often|usually|average", q
        ):
            return "status", 0.95

        q_nlp = re.sub(r"\b\d{5}\b", "train_num", q)
        probs = self.intent_model.predict_proba([q_nlp])[0]
        classes = self.intent_model.classes_
        best_idx = int(np.argmax(probs))
        return str(classes[best_idx]), round(float(probs[best_idx]), 3)

    def predict_delay(
        self,
        train_number: str,
        status: dict[str, Any] | None,
        stats: dict[str, Any] | None,
        schedule: list[dict[str, Any]] | None = None,
        aggregate: dict[str, Any] | None = None,
        now_ist: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Predict destination arrival delay & late risk using true timetable order and SHAP attribution."""
        live_delay = (status or {}).get("delay")
        has_live_delay = isinstance(live_delay, (int, float)) and not isinstance(live_delay, bool)
        hist_avg = (
            stats["avg"]
            if stats and isinstance(stats.get("avg"), (int, float))
            else (
                aggregate["avg"]
                if aggregate and isinstance(aggregate.get("avg"), (int, float))
                else self.train_priors.get(train_number)
            )
        )
        if not has_live_delay and hist_avg is None:
            return None

        current_delay = float(live_delay) if has_live_delay else float(hist_avg or 0.0)
        location = (status or {}).get("location")
        ordered_stops = schedule or []
        now = now_ist or datetime.now(IST_TZ)

        # Resolve route progress & distance using the true ordered timetable schedule
        total_stops = max(1, len(ordered_stops) - 1) if len(ordered_stops) > 1 else self.route_lengths.get(train_number, 5)
        total_dist = float(ordered_stops[-1].get("distance_km") or 0.0) if ordered_stops else 500.0
        matched_stop = None
        if location and ordered_stops:
            loc_low = location.lower()
            matched_stop = next(
                (s for s in ordered_stops if s["station_name"].lower() == loc_low or s["station_code"].lower() == loc_low),
                None,
            )

        if matched_stop and len(ordered_stops) > 1:
            min_ord = int(ordered_stops[0]["stop_order"])
            max_ord = int(ordered_stops[-1]["stop_order"])
            cur_ord = min(max_ord - 1, max(min_ord, int(matched_stop["stop_order"])))
            progress_ratio = max(0.05, (cur_ord - min_ord) / max(1, max_ord - min_ord))
            remaining_stops = max(1, max_ord - cur_ord)
            distance_km = float(matched_stop.get("distance_km") or 0.0)
            remaining_distance_km = max(0.0, total_dist - distance_km)
            sched_hour = matched_stop.get("scheduled_hour") if matched_stop.get("scheduled_hour") is not None else now.hour
        else:
            # Mid-route baseline when live station isn't matched or running offline historical profile
            progress_ratio = 0.5
            remaining_stops = max(1, total_stops // 2)
            distance_km = total_dist * 0.5
            remaining_distance_km = total_dist * 0.5
            mid_stop = ordered_stops[len(ordered_stops) // 2] if ordered_stops else None
            sched_hour = (
                mid_stop["scheduled_hour"]
                if mid_stop and mid_stop.get("scheduled_hour") is not None
                else now.hour
            )

        day_of_week = now.weekday()
        is_weekend = 1 if day_of_week in (5, 6) else 0
        month = now.month
        loc_name = matched_stop["station_name"] if matched_stop else (location or "")
        prior_delta = self.station_priors.get(f"{train_number}::{loc_name}", 0.0)

        row = pd.DataFrame(
            [
                {
                    "current_delay": current_delay,
                    "progress_ratio": progress_ratio,
                    "remaining_stops": remaining_stops,
                    "distance_km": distance_km,
                    "remaining_distance_km": remaining_distance_km,
                    "scheduled_hour": int(sched_hour),
                    "is_night_hour": 1 if int(sched_hour) < 6 else 0,
                    "day_of_week": day_of_week,
                    "is_weekend": is_weekend,
                    "month": month,
                    "train_hist_avg_delay": float(hist_avg if hist_avg is not None else self.global_avg_delay),
                    "station_hist_remaining_delta": float(prior_delta),
                }
            ]
        )

        pred_delay = max(0.0, float(self.regressor.predict(row)[0]))
        late_prob = float(self.classifier.predict_proba(row)[0, 1])

        shap_vals = self._reg_explainer.shap_values(row)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        contribs = np.asarray(shap_vals[0], dtype=float)

        drivers = []
        for idx, col in enumerate(FEATURE_COLUMNS):
            impact = float(contribs[idx])
            if abs(impact) < 0.3:
                continue
            drivers.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS[col],
                    "value": round(float(row[col].iloc[0]), 2),
                    "impact_min": round(impact, 1),
                }
            )
        drivers.sort(key=lambda d: abs(d["impact_min"]), reverse=True)

        risk_level = "High" if late_prob >= 0.65 else ("Moderate" if late_prob >= 0.35 else "Low")
        reg_m = (self.metrics.get("delay_models") or {}).get("regression") or {}
        clf_m = (self.metrics.get("delay_models") or {}).get("classification") or {}

        return {
            "expected_delay_min": round(pred_delay, 1),
            "late_probability": round(late_prob * 100),
            "risk_level": risk_level,
            "grounded_on_live": has_live_delay,
            "top_drivers": drivers[:3],
            "model_info": {
                "regressor": reg_m.get("model", "LightGBM Regressor"),
                "mae_minutes": reg_m.get("mae_minutes"),
                "roc_auc": clf_m.get("roc_auc"),
            },
        }
