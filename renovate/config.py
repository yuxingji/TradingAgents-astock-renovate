"""Application configuration and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache"
MARKET_TZ = timezone(timedelta(hours=8))


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Minimal zero-dependency .env loader (does not overwrite existing OS env)."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def market_today() -> date:
    """Current date in China A-share market timezone (Asia/Shanghai, UTC+8)."""
    return datetime.now(MARKET_TZ).date()


@dataclass(frozen=True)
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    em_min_interval: float = 0.8
    cache_db_path: Path = DATA_DIR / "market_cache.sqlite3"
    journal_db_path: Path = DATA_DIR / "journal.sqlite3"
    watchlist_db_path: Path = DATA_DIR / "watchlist.sqlite3"
    enable_scheduler: bool = True
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_api_key: str = ""
    llm_temperature: float = 0.15
    llm_timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "AppConfig":
        load_dotenv_file()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        sched_env = os.environ.get("RENOVATE_ENABLE_SCHEDULER", "1").strip().lower()
        return cls(
            host=os.environ.get("RENOVATE_HOST", "127.0.0.1"),
            port=int(os.environ.get("RENOVATE_PORT", "8765")),
            em_min_interval=float(os.environ.get("EM_MIN_INTERVAL", "0.8")),
            enable_scheduler=sched_env not in ("0", "false", "no", "off"),
            llm_base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1").strip(),
            llm_model=os.environ.get("LLM_MODEL", "deepseek-chat").strip(),
            llm_api_key=os.environ.get("LLM_API_KEY", "").strip(),
            llm_temperature=float(os.environ.get("LLM_TEMPERATURE", "0.15")),
            llm_timeout=float(os.environ.get("LLM_TIMEOUT", "60")),
        )
