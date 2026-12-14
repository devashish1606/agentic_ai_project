"""Configuration management for the Enterprise Agentic AI Platform.

Loads settings from environment variables (and optional `.env` files) using
standard-library dataclasses so the platform runs cleanly both in full
production containers and in zero-dependency `--mock` test environments.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    """Parse common truthy/falsy environment variable strings."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: Optional[str], default: int) -> int:
    """Parse integer environment values with a safe fallback."""
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_float(value: Optional[str], default: float) -> float:
    """Parse floating-point environment values with a safe fallback."""
    if value is None or not value.strip():
        return default
    return float(value.strip())


def _load_dotenv_file(env_path: Path) -> None:
    """Load key=value pairs from a .env file without overriding OS env vars."""
    if not env_path.is_file():
        return

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for API, workers, memory, and LLM routing."""

    app_name: str = "Enterprise Agentic AI Platform"
    environment: str = "development"
    mock_mode: bool = False

    # Multi-Provider LLM Router (Modules 02, 04)
    llm_provider: str = "openai"
    llm_fallback_providers: List[str] = field(
        default_factory=lambda: ["gemini", "ollama", "mock"]
    )
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Resilience parameters
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    circuit_failure_threshold: int = 3
    circuit_recovery_seconds: float = 30.0

    # Vector Store & Async Queue (Modules 07, 08, 10)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "enterprise_knowledge"
    redis_url: str = "redis://localhost:6379/0"
    rq_queue_name: str = "agentic_jobs"

    # Checkpointing & Graph Memory (Modules 09, 11)
    mongo_uri: str = "mongodb://admin:password@localhost:27017/?authSource=admin"
    mongo_db_name: str = "agentic_platform"
    neo4j_uri: str = ""
    neo4j_username: str = "neo4j"
    neo4j_password: str = ""

    # Graph & MCP Tooling Limits (Modules 06, 09, 13)
    max_graph_steps: int = 8
    workspace_root: str = field(
        default_factory=lambda: str(Path(__file__).resolve().parent.parent)
    )

    @classmethod
    def from_env(
        cls,
        env_file: Optional[str | Path] = None,
        mock_override: Optional[bool] = None,
    ) -> "Settings":
        """Construct Settings from environment variables and an optional .env file."""
        if env_file is not None:
            _load_dotenv_file(Path(env_file))
        else:
            default_env = Path(__file__).resolve().parent.parent / ".env"
            _load_dotenv_file(default_env)

        mock_mode = (
            mock_override
            if mock_override is not None
            else _parse_bool(os.getenv("MOCK_MODE"), default=False)
        )
        default_provider = "mock" if mock_mode else "openai"
        raw_fallbacks = os.getenv("LLM_FALLBACK_PROVIDERS", "gemini,ollama,mock")
        fallbacks = [p.strip().lower() for p in raw_fallbacks.split(",") if p.strip()]

        settings = cls(
            app_name=os.getenv("APP_NAME", "Enterprise Agentic AI Platform"),
            environment=os.getenv("ENVIRONMENT", "development"),
            mock_mode=mock_mode,
            llm_provider=os.getenv("LLM_PROVIDER", default_provider).strip().lower(),
            llm_fallback_providers=fallbacks,
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            llm_timeout_seconds=_parse_float(os.getenv("LLM_TIMEOUT_SECONDS"), 30.0),
            llm_max_retries=_parse_int(os.getenv("LLM_MAX_RETRIES"), 2),
            circuit_failure_threshold=_parse_int(os.getenv("CIRCUIT_FAILURE_THRESHOLD"), 3),
            circuit_recovery_seconds=_parse_float(os.getenv("CIRCUIT_RECOVERY_SECONDS"), 30.0),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "enterprise_knowledge"),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            rq_queue_name=os.getenv("RQ_QUEUE_NAME", "agentic_jobs"),
            mongo_uri=os.getenv(
                "MONGO_URI",
                "mongodb://admin:password@localhost:27017/?authSource=admin",
            ),
            mongo_db_name=os.getenv("MONGO_DB_NAME", "agentic_platform"),
            neo4j_uri=os.getenv("NEO4J_URI", ""),
            neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
            max_graph_steps=_parse_int(os.getenv("MAX_GRAPH_STEPS"), 8),
            workspace_root=os.getenv(
                "WORKSPACE_ROOT",
                str(Path(__file__).resolve().parent.parent),
            ),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Validate critical invariants to fail fast on misconfiguration."""
        valid_providers = {"openai", "gemini", "ollama", "mock"}
        if self.llm_provider not in valid_providers:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{self.llm_provider}'. "
                f"Expected one of {sorted(valid_providers)}."
            )
        if self.max_graph_steps < 1:
            raise ValueError("MAX_GRAPH_STEPS must be >= 1.")
        if self.circuit_failure_threshold < 1:
            raise ValueError("CIRCUIT_FAILURE_THRESHOLD must be >= 1.")
        if self.llm_timeout_seconds <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be > 0.")

    def redacted_summary(self) -> Dict[str, object]:
        """Return safe diagnostics dictionary with secrets masked."""
        return {
            "app_name": self.app_name,
            "environment": self.environment,
            "mock_mode": self.mock_mode,
            "llm_provider": self.llm_provider,
            "llm_fallback_providers": list(self.llm_fallback_providers),
            "openai_configured": bool(self.openai_api_key),
            "gemini_configured": bool(self.gemini_api_key),
            "ollama_base_url": self.ollama_base_url,
            "qdrant_url": self.qdrant_url,
            "redis_url": self.redis_url,
            "mongo_configured": bool(self.mongo_uri),
            "neo4j_configured": bool(self.neo4j_uri),
            "max_graph_steps": self.max_graph_steps,
        }


def get_settings(mock_override: Optional[bool] = None) -> Settings:
    """Convenience factory returning validated Settings from environment."""
    return Settings.from_env(mock_override=mock_override)
