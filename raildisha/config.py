"""Runtime configuration and project paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
KAGGLE_DIR = DATA_DIR / "kaggle"
KAGGLE_PARQUET = DATA_DIR / "kaggle_delays.parquet"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DIST_DIR = ROOT_DIR / "dist"
DB_PATH = DATA_DIR / "raildisha.db"


def load_dotenv(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding existing environment variables."""
    target = env_path or (ROOT_DIR / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    """Application runtime settings."""

    railradar_api_key: str
    history_days: int
    port: int
    db_path: Path
    kaggle_dir: Path
    kaggle_parquet: Path
    artifacts_dir: Path
    dist_dir: Path

    @property
    def live_enabled(self) -> bool:
        return bool(self.railradar_api_key)


def get_settings() -> Settings:
    """Read settings from environment (loading .env if present)."""
    load_dotenv()
    key = os.getenv("RAILRADAR_API_KEY", "").strip()
    raw_days = os.getenv("HISTORY_DAYS", "0").strip()
    try:
        parsed_days = int(raw_days)
    except ValueError:
        parsed_days = 0
    history_days = max(0, min(10, parsed_days))
    try:
        port = int(os.getenv("PORT", "5173").strip())
    except ValueError:
        port = 5173
    return Settings(
        railradar_api_key=key,
        history_days=history_days,
        port=port,
        db_path=Path(os.getenv("RAILDISHA_DB_PATH", str(DB_PATH))),
        kaggle_dir=Path(os.getenv("RAILDISHA_KAGGLE_DIR", str(KAGGLE_DIR))),
        kaggle_parquet=Path(os.getenv("RAILDISHA_KAGGLE_PARQUET", str(KAGGLE_PARQUET))),
        artifacts_dir=ARTIFACTS_DIR,
        dist_dir=DIST_DIR,
    )
