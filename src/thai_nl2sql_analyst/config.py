"""Runtime configuration for thai-nl2sql-analyst."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = PACKAGE_ROOT / "data" / "thailand_analytics.duckdb"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    db_path: Path = DEFAULT_DB_PATH
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    max_rows: int = 200
    max_retries: int = 2
    max_question_length: int = 500
    query_timeout_s: float = 5.0
    query_memory_limit: str = "256MB"
    query_threads: int = 2

    @classmethod
    def from_env(cls, *, api_key_override: str | None = None, db_path_override: Path | None = None) -> Settings:
        """Build settings from environment variables with optional runtime overrides."""
        raw_db = os.getenv("ANALYST_DB_PATH")
        db_path = db_path_override or (Path(raw_db) if raw_db else DEFAULT_DB_PATH)
        api_key = (api_key_override or os.getenv("GEMINI_API_KEY") or "").strip() or None
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        return cls(
            db_path=db_path,
            gemini_api_key=api_key,
            gemini_model=model,
        )
