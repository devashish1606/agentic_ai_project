"""Read project settings from the environment.

Paths stay relative to this project so the same code works on another laptop.
Nothing in this module prints the API key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from app.utils.exceptions import ConfigError

# app/config/settings.py -> config -> app -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"


def _read_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number. Check your .env file.") from exc


def _resolve_path(value: str) -> Path:
    path = Path(value.strip())
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@dataclass(frozen=True)
class Settings:
    """Values the rest of the app needs, loaded once per call from the environment."""

    openai_api_key: str
    openai_model: str
    embedding_model: str
    chroma_db_path: Path
    uploads_dir: Path
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int

    @property
    def api_key_configured(self) -> bool:
        from app.utils.helpers import api_key_is_configured

        return api_key_is_configured(self.openai_api_key)


def get_settings() -> Settings:
    """Load ``.env`` from the project root and return the current settings.

    ``load_dotenv`` does not override variables that are already set. Restart
    the app after changing ``.env``.
    """
    load_dotenv(ENV_PATH, override=False)

    chunk_size = _read_int("CHUNK_SIZE", 1000)
    chunk_overlap = _read_int("CHUNK_OVERLAP", 200)
    retrieval_top_k = _read_int("RETRIEVAL_TOP_K", 4)

    if chunk_size < 1:
        raise ConfigError("CHUNK_SIZE must be at least 1.")
    if chunk_overlap < 0:
        raise ConfigError("CHUNK_OVERLAP cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ConfigError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
    if retrieval_top_k < 1:
        raise ConfigError("RETRIEVAL_TOP_K must be at least 1.")

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
        or "text-embedding-3-small",
        chroma_db_path=_resolve_path(os.getenv("CHROMA_DB_PATH", "./data/chroma_db")),
        uploads_dir=PROJECT_ROOT / "data" / "uploads",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_top_k=retrieval_top_k,
    )
