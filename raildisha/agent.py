"""Grounded conversational AI agent combining live RailRadar status, Kaggle historical analytics, and ML forecasts."""

from __future__ import annotations

import re
from typing import Any

from .analytics import analyze, compare_trains
from .db import RailStore
from .kaggle_data import KaggleDataset
from .ml_pipeline import MLPredictor
from .railradar import RailRadarClient

VALID_INTENTS = {"status", "history", "stations", "time", "predict", "compare"}

STOPWORDS = {
    "is", "the", "of", "for", "train", "trains", "a", "an", "in", "my", "what", "s", "its",
    "this", "it", "show", "me", "please", "check", "does", "do", "did", "by", "on", "at",
    "over", "and", "or", "which", "more", "during", "any", "how", "about", "give", "can",
    "you", "tell", "there", "are", "have", "has", "was", "were", "will", "be", "why",
    "cause", "reasons", "reason", "status", "live", "running", "delay", "delayed", "delays",
    "late", "on", "time", "often", "usually", "average", "avg", "mean", "recent", "last",
    "past", "trips", "runs", "history", "station", "stations", "segment", "segments",
    "route", "routes", "stop", "stops", "worst", "most", "highest", "frequent", "frequently",
    "frequency", "percentage", "punctual", "punctuality", "reliable", "reliability",
    "weekend", "weekends", "weekday", "weekdays", "day", "days", "times", "hours", "hour",
    "morning", "afternoon", "evening", "night", "today", "now", "right", "here", "where",
    "next", "predict", "forecast", "expected", "likely", "risk", "compare", "vs", "versus",
    "between", "better", "bottleneck", "bottlenecks", "hotspots", "hotspot", "pattern",
    "patterns", "trend", "trends", "explain", "factor", "factors", "mondays", "tuesdays",
    "wednesdays", "thursdays", "fridays", "saturdays", "sundays", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
}


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _format_live_sentence(status: dict[str, Any] | None, live_enabled: bool) -> str:
    if not status:
        if not live_enabled:
            return "Live running status is unavailable offline (showing real historical analytics from the Kaggle 2025–2026 dataset)."
        return "Live running status is unavailable right now."
    state = str(status.get("state") or "Running").strip()
    delay = status.get("delay")
    loc = status.get("location")
    nxt = status.get("next")
    if re.search(r"cancel|not started", state, re.I):
        return f"Current status: {state}."
    if isinstance(delay, (int, float)) and not isinstance(delay, bool):
        if delay > 0:
            delay_txt = f"running {int(round(delay))} min late"
        elif delay == 0:
            delay_txt = "running on time"
        else:
            delay_txt = f"running {abs(int(round(delay)))} min early"
    else:
        delay_txt = state.lower()

    place_parts = []
    if loc:
        place_parts.append(f"near {loc}")
    if nxt:
        place_parts.append(f"next stop {nxt}")
    suffix = f" ({', '.join(place_parts)})" if place_parts else ""
    return f"Currently {delay_txt}{suffix}."


def summarize(result: dict[str, Any], intent: str, q: str, live_enabled: bool = True) -> str:
    """Generate a grounded, readable two-layer + ML summary from verified data."""
    if intent == "compare" and result.get("comparison"):
        comp = result["comparison"]
        a, b = comp["trains"]
        parts = []
        for item in (a, b):
            avg = f"{item['avg_delay']} min avg delay" if item["avg_delay"] is not None else "no avg delay"
            freq = (
                f" ({item['late_count']} of {item['trip_count']} late, {item['late_percent']}%)"
                if item.get("trip_count")
                else ""
            )
            parts.append(f"{item['number']} {item['name']}: {avg}{freq}")
        winner = comp.get("more_punctual")
        verdict = (
            f" Train {winner} was more punctual overall."
            if winner
            else " Both trains had identical average delay."
            if a["avg_delay"] is not None and b["avg_delay"] is not None
            else ""
        )
        return "Comparison — " + " vs ".join(parts) + "." + verdict

    stats = result.get("stats")
    aggregate = result.get("aggregate")
    status = result.get("status")
    prediction = result.get("prediction")
    train = result["train"]
    lines: list[str] = []

    if re.search(r"\b(why|cause|reason|reasons)\b", q):
        lines.append(
            "These operational records don’t identify external causes like weather or signalling, though SHAP feature drivers below show which journey factors contribute most to the delay."
        )

    # Layer 1: Live running status
    if intent in ("status", "predict") or not status:
        lines.append(_format_live_sentence(status, live_enabled))

    # Layer 2: Historical analytics
    if not stats:
        if not aggregate:
            lines.append("There’s no historical delay dataset available for this train yet.")
        else:
            lines.append(
                "RailRadar provides a route-level summary here (no matching trip-level history was found)."
            )
            top = (aggregate.get("stations") or [None])[0]
            if top:
                lines.append(
                    f"{top['label']} has the highest average arrival delay ({top['avg']} min)."
                )
    else:
        count = stats["count"]
        late = stats["late"]
        avg = stats["avg"]
        percent = stats["percent"]
        stations = stats.get("stations") or []
        segments = stats.get("segments") or []
        days = stats.get("days") or []
        hours = stats.get("hours") or []
        weekdays = stats.get("weekdays") or []

        words = q.split()
        specific_station = next(
            (
                s
                for s in stations
                if any(
                    len(w) >= 4 and w != "central" and w in words
                    for w in s["label"].lower().split()
                )
            ),
            None,
        )
        top_station = specific_station or (stations[0] if stations else None)
        top_segment = segments[0] if segments else None

        trend = (
            "often ran late"
            if late > count / 2
            else (
                "was always on time or early"
                if late == 0
                else ("was late half the time" if late == count / 2 else "usually arrived on time or early")
            )
        )

        if intent == "time":
            day_row = next((r for r in weekdays if r["label"].lower() in q), None)
            if day_row:
                lines.append(
                    f"{day_row['label']} departures averaged {day_row['avg']} min of delay ({day_row['late']} of {day_row['count']} late)."
                )
            if len(days) < 2:
                lines.append("Too few departure days to compare weekdays vs weekends.")
            elif days[0]["avg"] == days[-1]["avg"]:
                lines.append("Average destination delays were identical on weekdays and weekends.")
            else:
                caveat = (
                    ""
                    if (stats.get("day_test") or {}).get("sufficient")
                    else " (small sample — interpret cautiously)"
                )
                lines.append(
                    f"{days[0]['label']} departures averaged {days[0]['avg']} min late at the destination, versus {days[1]['avg']} min for {days[1]['label'].lower()}s{caveat}."
                )
            if len(hours) < 2:
                lines.append("Too few arrival periods to compare time-of-day windows.")
            elif hours[0]["avg"] == hours[-1]["avg"]:
                lines.append("Average stop delays were the same across arrival periods.")
            else:
                delta_note = (
                    f" ({hours[0]['avg_delta']:+.1f} min avg segment change)"
                    if isinstance(hours[0].get("avg_delta"), (int, float))
                    else ""
                )
                lines.append(
                    f"The highest average stop delay was in the {hours[0]['label'].lower()} at {hours[0]['avg']} min{delta_note}."
                )
        else:
            if count == 1:
                lines.append(
                    f"The only observed trip arrived {avg} min late."
                    if late
                    else "The only observed trip arrived on time or early."
                )
            elif intent != "stations":
                dest = train.get("to") or "the destination"
                lines.append(
                    f"Historically, this train {trend} ({late} of {count} observed trips, {percent}%), averaging {avg} min of delay at {dest}."
                )
            if top_station and (intent in ("stations", "history", "status") or specific_station):
                verb = "saw" if specific_station else "had the highest late-arrival rate, with"
                lines.append(
                    f"{top_station['label']} {verb} {top_station['late']} of {top_station['count']} arrivals late ({top_station['avg']} min avg)."
                )
            if top_segment and intent in ("stations", "history"):
                sign = "+" if top_segment["avg"] >= 0 else ""
                lines.append(
                    f"Most delay builds on {top_segment['label']} ({sign}{top_segment['avg']} min avg leg change, worsening in {top_segment['percent']}% of runs)."
                )

    # Layer 3: Grounded ML prediction & SHAP drivers
    if prediction and intent in ("predict", "status", "history"):
        driver_txt = ""
        drivers = prediction.get("top_drivers") or []
        if drivers:
            top_d = drivers[0]
            sign = "+" if top_d["impact_min"] >= 0 else ""
            driver_txt = f" Top driver: {top_d['label'].lower()} ({sign}{top_d['impact_min']} min)."
        prefix = "ML forecast" if prediction.get("grounded_on_live") else "ML historical risk profile"
        lines.append(
            f"{prefix}: expected destination delay ~{prediction['expected_delay_min']} min ({prediction['late_probability']}% late risk — {prediction['risk_level']}).{driver_txt}"
        )

    return " ".join(lines)


class RailAgent:
    """Conversational AI agent orchestrating RailRadar live status, Kaggle historical analytics, and ML."""

    def __init__(
        self,
        store: RailStore,
        kaggle: KaggleDataset,
        predictor: MLPredictor,
        provider: RailRadarClient | None = None,
    ) -> None:
        self.store = store
        self.kaggle = kaggle
        self.predictor = predictor
        self.provider = provider

    def _load_train(self, number: str, limit: int = 10) -> dict[str, Any] | None:
        kaggle_trips = self.kaggle.get_trips(number, limit=max(30, limit))
        train_meta = self.store.get_train(number)
        schedule = self.store.get_schedule(number)

        live_bundle = self.provider.load(number) if self.provider else None
        if live_bundle is None and train_meta is None and not kaggle_trips:
            return None

        live_trips = (live_bundle or {}).get("trips") or []
        # Merge live persisted RailRadar runs with Kaggle historical runs without duplicates
        seen_dates = {t["date"] for t in live_trips}
        merged_trips = list(live_trips) + [t for t in kaggle_trips if t["date"] not in seen_dates]
        merged_trips.sort(key=lambda t: str(t["date"]), reverse=True)

        if live_bundle:
            train_info = live_bundle["train"]
            if train_meta:
                train_info = {
                    "number": number,
                    "name": train_info.get("name") or train_meta["name"],
                    "from": train_info.get("from") or train_meta.get("source_name"),
                    "to": train_info.get("to") or train_meta.get("dest_name"),
                }
        else:
            train_info = {
                "number": number,
                "name": (train_meta or {}).get("name") or f"Train {number}",
                "from": (train_meta or {}).get("source_name"),
                "to": (train_meta or {}).get("dest_name"),
            }

        return {
            "train": train_info,
            "status": (live_bundle or {}).get("status"),
            "trips": merged_trips,
            "schedule": schedule,
            "aggregate": (live_bundle or {}).get("aggregate"),
            "history_source": (
                "RailRadar + Kaggle" if live_trips and kaggle_trips else ("RailRadar" if live_trips else "Kaggle 2025–2026")
            ),
        }

    def _search_trains(self, keywords: list[str]) -> list[dict[str, Any]]:
        query = " ".join(keywords).strip()
        if not query:
            return []
        local_hits = self.store.search_trains(query, limit=8)
        if local_hits:
            return local_hits
        if self.provider:
            return self.provider.search(query)
        return []

    def ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        message = str(payload.get("message") or "")
        context = payload.get("context")
        topic = payload.get("topic")
        selected = payload.get("selected")

        q = normalize(message)
        tokens = q.split()
        raw_nums = re.findall(r"\b\d{5}\b", re.sub(r"train(\d{5})\b", r"train \1", q))
        numbers = list(dict.fromkeys(raw_nums))

        if isinstance(topic, str) and topic in VALID_INTENTS:
            intent, confidence = topic, 1.0
        else:
            intent, confidence = self.predictor.classify_intent(message)

        limit_match = re.search(r"(?:last|past|recent)\s+(\d{1,2})\b", q)
        requested_limit = int(limit_match.group(1)) if limit_match else None
        limit = max(1, min(30, requested_limit)) if requested_limit else 10

        popular = self.kaggle.popular_trains()[:3]

        def clarify(text: str, choices: list[dict[str, Any]] | None = None) -> dict[str, Any]:
            return {
                "text": text,
                "intent": intent,
                "limit": limit,
                "choices": [
                    {
                        "number": c["number"],
                        "name": c.get("name") or f"Train {c['number']}",
                        "from": c.get("from"),
                        "to": c.get("to"),
                    }
                    for c in (choices or [])
                ],
            }

        if intent == "unsupported":
            mentioned = self.store.list_trains_by_numbers(numbers) if numbers else []
            if not mentioned and numbers:
                mentioned = [{"number": n, "name": f"Train {n}"} for n in numbers]
            hint = (
                f" If you’d like to check delay history or live status for train {mentioned[0]['number']}, select it below."
                if mentioned
                else " Try asking about a train’s live running status, delay history, worst stations/segments, or ML delay forecast."
            )
            return clarify(
                "I can’t book tickets, check PNR/seat availability, or manage fares and reservations — I only answer Indian Railways running status, historical delay analytics, and delay forecast questions."
                + hint,
                mentioned,
            )

        # Handle two-train comparison queries
        if intent == "compare":
            comp_numbers = list(numbers)
            if len(comp_numbers) < 2:
                kw = [w for w in tokens if w not in STOPWORDS and not w.isdigit()]
                for item in self._search_trains(kw):
                    if item["number"] not in comp_numbers:
                        comp_numbers.append(item["number"])
            if len(comp_numbers) >= 2:
                data_a = self._load_train(comp_numbers[0], limit)
                data_b = self._load_train(comp_numbers[1], limit)
                if data_a and data_b:
                    rep_a = {
                        "train": data_a["train"],
                        "status": data_a["status"],
                        "stats": analyze(data_a["trips"], limit),
                        "aggregate": data_a.get("aggregate"),
                    }
                    rep_b = {
                        "train": data_b["train"],
                        "status": data_b["status"],
                        "stats": analyze(data_b["trips"], limit),
                        "aggregate": data_b.get("aggregate"),
                    }
                    comparison = compare_trains(rep_a, rep_b)
                    result = {
                        "train": rep_a["train"],
                        "status": rep_a["status"],
                        "stats": rep_a["stats"],
                        "aggregate": rep_a["aggregate"],
                        "prediction": self.predictor.predict_delay(
                            rep_a["train"]["number"],
                            rep_a["status"],
                            rep_a["stats"],
                            schedule=data_a.get("schedule"),
                            aggregate=rep_a["aggregate"],
                        ),
                        "comparison": comparison,
                        "intent": "compare",
                        "intent_confidence": confidence,
                        "limit": limit,
                        "history_source": data_a.get("history_source"),
                    }
                    result["text"] = summarize(result, "compare", q, live_enabled=self.provider is not None)
                    return result

        if len(numbers) > 1 and not selected:
            known = {t["number"]: t for t in self.store.list_trains_by_numbers(numbers)}
            multi_choices = [known.get(n, {"number": n, "name": f"Train {n}"}) for n in numbers]
            return clarify("Which train should I check first?", multi_choices)

        number = (
            selected
            if isinstance(selected, str) and re.fullmatch(r"\d{5}", selected)
            else (numbers[0] if numbers else None)
        )
        contextual = isinstance(context, str) and bool(re.fullmatch(r"\d{5}", context))

        if not number and re.search(r"\b\d{3,4}\b|\b\d{6,}\b", q):
            return clarify("Please check the train number. Indian Railways train numbers have five digits.")

        if not number:
            keywords = [w for w in tokens if w not in STOPWORDS and not w.isdigit()]
            choices = (
                self._search_trains(keywords)
                if keywords and not (contextual and any(w in ("it", "its", "this") for w in tokens))
                else []
            )
            if contextual and any(t["number"] == context for t in choices) and re.search(
                r"\b(at|this|its|it)\b", q
            ):
                number = context

            if not number and len(choices) > 1:
                return clarify("I found a few matches. Which train do you mean?", choices)

            if not number and choices:
                number = choices[0]["number"]

            if not number and contextual and (
                not keywords
                or any(w in ("it", "its", "this") for w in tokens)
                or intent in ("history", "stations", "time", "predict")
            ):
                number = context

        if not number:
            return clarify(
                "Which train should I check? Enter a five-digit train number or a train name, or choose one below.",
                popular,
            )

        data = self._load_train(number, limit)
        if not data:
            return clarify(
                f"I couldn’t find train {number}. Try a different 5-digit number or choose a train below.",
                popular,
            )

        stats = analyze(data["trips"], limit)
        prediction = self.predictor.predict_delay(
            data["train"]["number"],
            data["status"],
            stats,
            schedule=data.get("schedule"),
            aggregate=data.get("aggregate"),
        )
        result = {
            "train": data["train"],
            "status": data["status"],
            "stats": stats,
            "aggregate": data.get("aggregate"),
            "prediction": prediction,
            "intent": intent,
            "intent_confidence": confidence,
            "limit": limit,
            "history_source": data.get("history_source"),
        }
        result["text"] = summarize(result, intent, q, live_enabled=self.provider is not None)
        return result
