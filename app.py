"""Starlette ASGI server for RailDisha AI (Kaggle + RailRadar analytics, ML, and React UI)."""

from __future__ import annotations

import json
import mimetypes
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from raildisha.agent import RailAgent
from raildisha.config import Settings, get_settings
from raildisha.db import RailStore
from raildisha.kaggle_data import KaggleDataset, ingest_kaggle_dataset
from raildisha.ml_pipeline import MLPredictor
from raildisha.railradar import ProviderError, RailRadarClient


def create_app(
    settings: Settings | None = None,
    provider_override: RailRadarClient | None = None,
) -> Starlette:
    """Create the ASGI application backed by SQLite, Kaggle Parquet dataset, ML models, and optional RailRadar."""
    cfg = settings or get_settings()
    store = RailStore(cfg.db_path)
    if cfg.kaggle_dir.exists() and (not cfg.kaggle_parquet.exists() or store.count_trains() == 0):
        ingest_kaggle_dataset(cfg.kaggle_dir, store, cfg.kaggle_parquet, force=False)

    kaggle = KaggleDataset(store=store, parquet_path=cfg.kaggle_parquet)
    predictor = MLPredictor(cfg.artifacts_dir, kaggle=kaggle)
    provider = provider_override
    if provider is None and cfg.live_enabled:
        provider = RailRadarClient(cfg.railradar_api_key, store=store, history_days=cfg.history_days)

    agent = RailAgent(store=store, kaggle=kaggle, predictor=predictor, provider=provider)
    live_mode = provider is not None

    async def api_config(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "demo": not live_mode,
                "dataset": "Kaggle Indian Railways Delay Dataset (Feb 2025 – Feb 2026)",
                "history_days": cfg.history_days,
                "trains": kaggle.popular_trains(),
                "total_trains": store.count_trains(),
                "metrics": predictor.metrics,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def api_metrics(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "metrics": predictor.metrics,
                "catalog_trains": store.count_trains(),
                "catalog_schedules": store.count_schedules(),
                "live_cached_trips": store.count_trips(origin_source="railradar"),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def api_chat(request: Request) -> JSONResponse:
        content_type = request.headers.get("content-type", "")
        if not content_type.startswith("application/json"):
            return JSONResponse({"error": "Expected application/json"}, status_code=400)

        raw = await request.body()
        if len(raw) > 4096:
            return JSONResponse({"error": "Payload too large"}, status_code=413)

        try:
            body: dict[str, Any] = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)

        message = body.get("message")
        if not isinstance(message, str) or not message.strip() or len(message) > 400:
            return JSONResponse({"error": "Message must be 1–400 non-whitespace characters"}, status_code=400)

        try:
            reply = agent.ask(body)
            return JSONResponse(
                {**reply, "demo": not live_mode},
                headers={"Cache-Control": "no-store"},
            )
        except ProviderError:
            return JSONResponse(
                {"text": "I couldn’t reach the rail data service. Please retry in a moment.", "retry": True},
                status_code=502,
                headers={"Cache-Control": "no-store"},
            )

    async def static_or_spa(request: Request) -> Response:
        path = request.url.path
        rel = "index.html" if path == "/" else path.lstrip("/")
        if rel.startswith("api/"):
            return Response("Not found", status_code=404)

        candidate = (cfg.dist_dir / rel).resolve()
        dist_root = cfg.dist_dir.resolve()
        if str(candidate).startswith(str(dist_root)) and candidate.is_file():
            mime, _ = mimetypes.guess_type(str(candidate))
            return Response(candidate.read_bytes(), media_type=mime or "application/octet-stream")

        index_file = cfg.dist_dir / "index.html"
        if index_file.is_file():
            return Response(index_file.read_bytes(), media_type="text/html")
        return Response("Frontend build not found. Run `npm run build` first.", status_code=404)

    routes = [
        Route("/api/config", api_config, methods=["GET"]),
        Route("/api/metrics", api_metrics, methods=["GET"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Route("/{path:path}", static_or_spa, methods=["GET"]),
        Route("/", static_or_spa, methods=["GET"]),
    ]
    return Starlette(routes=routes)


app = create_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run("app:app", host="127.0.0.1", port=cfg.port, reload=False)
