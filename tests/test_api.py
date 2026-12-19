"""ASGI API endpoint tests for Starlette backend (/api/config, /api/chat, /api/metrics)."""

from __future__ import annotations

from starlette.testclient import TestClient

from app import create_app
from raildisha.config import Settings, get_settings


def _make_client() -> TestClient:
    base = get_settings()
    settings = Settings(
        railradar_api_key="",
        history_days=0,
        port=base.port,
        db_path=base.db_path,
        kaggle_dir=base.kaggle_dir,
        kaggle_parquet=base.kaggle_parquet,
        artifacts_dir=base.artifacts_dir,
        dist_dir=base.dist_dir,
    )
    return TestClient(create_app(settings=settings))


def test_api_config_metrics_and_chat_flow():
    client = _make_client()

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    body = cfg.json()
    assert body["demo"] is True
    assert body["total_trains"] > 8000
    assert len(body["trains"]) == 9
    assert "delay_models" in body["metrics"]

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["catalog_trains"] > 8000

    chat = client.post("/api/chat", json={"message": "What is the delay history of 12951?"})
    assert chat.status_code == 200
    reply = chat.json()
    assert reply["train"]["number"] == "12951"
    assert reply["stats"]["count"] == 10
    assert len(reply["stats"]["segments"]) == 7
    assert reply["prediction"] is not None


def test_api_chat_validation_errors():
    client = _make_client()
    assert client.post("/api/chat", json={"message": "   "}).status_code == 400
    assert client.post("/api/chat", content="not-json", headers={"Content-Type": "text/plain"}).status_code == 400
    assert client.post("/api/chat", json={"message": "x" * 401}).status_code == 400
