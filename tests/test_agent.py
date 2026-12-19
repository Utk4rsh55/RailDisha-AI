"""End-to-end conversational agent tests against the ingested Kaggle Indian Railways dataset."""

from __future__ import annotations

import pytest

from raildisha.agent import RailAgent
from raildisha.config import get_settings
from raildisha.db import RailStore
from raildisha.kaggle_data import KaggleDataset, POPULAR_TRAIN_NUMBERS
from raildisha.ml_pipeline import MLPredictor


@pytest.fixture(scope="module")
def agent() -> RailAgent:
    cfg = get_settings()
    store = RailStore(cfg.db_path)
    kaggle = KaggleDataset(store=store, parquet_path=cfg.kaggle_parquet)
    predictor = MLPredictor(cfg.artifacts_dir, kaggle=kaggle)
    return RailAgent(store=store, kaggle=kaggle, predictor=predictor, provider=None)


def test_real_kaggle_queries_and_live_honesty(agent: RailAgent):
    r = agent.ask({"message": "What is the current status of train 12951?"})
    assert r["train"]["number"] == "12951"
    assert r["status"] is None  # Offline mode does not fabricate live status
    assert "unavailable offline" in r["text"].lower()
    assert r["stats"]["count"] == 10
    assert len(r["stats"]["stations"]) == 8
    assert len(r["stats"]["segments"]) == 7
    assert r["prediction"] is not None
    assert r["prediction"]["grounded_on_live"] is False


def test_all_popular_kaggle_trains_load_cleanly(agent: RailAgent):
    for number in POPULAR_TRAIN_NUMBERS:
        r = agent.ask({"message": number})
        assert r["train"]["number"] == number
        assert r["stats"]["count"] >= 5


def test_core_queries_and_context_preservation(agent: RailAgent):
    queries = [
        ("How often is this train delayed?", "history"),
        ("Which stations on this route have the highest delay frequency?", "stations"),
        ("Which route segments have the most delays?", "stations"),
        ("What is the average delay for this train over recent trips?", "history"),
        ("Is this train more delayed during certain times or days?", "time"),
        ("What about weekends?", "time"),
        ("Will it arrive late today?", "predict"),
    ]
    for msg, expected_intent in queries:
        r = agent.ask({"message": msg, "context": "12951"})
        assert r["train"]["number"] == "12951"
        assert r["intent"] == expected_intent

    r_mon = agent.ask({"message": "What about Mondays?", "context": "22436"})
    assert "Monday departures" in r_mon["text"]


def test_search_compare_and_ambiguity_handling(agent: RailAgent):
    comp = agent.ask({"message": "Compare 12951 and 12302"})
    assert comp["intent"] == "compare"
    assert comp["comparison"] is not None
    assert "12951" in comp["text"] and "12302" in comp["text"]

    ambig = agent.ask({"message": "Rajdhani delay history"})
    assert len(ambig["choices"]) > 1

    bad_num = agent.ask({"message": "99999", "context": "22436"})
    assert "train" not in bad_num

    last5 = agent.ask({"message": "last 5 trips", "context": "22436"})
    assert last5["stats"]["count"] == 5

    why = agent.ask({"message": "Why is train22436 delayed?"})
    assert "external causes" in why["text"]

    book = agent.ask({"message": "can you book a ticket for train12952"})
    assert book["intent"] == "unsupported"
    assert "can’t book tickets" in book["text"].lower()
    assert "train" not in book
    assert book["choices"][0]["number"] == "12952"

    pnr = agent.ask({"message": "check my PNR status"})
    assert pnr["intent"] == "unsupported"
    assert "can’t book tickets" in pnr["text"].lower()
