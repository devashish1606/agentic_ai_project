"""
Checkpointer factory with MongoDBSaver primary persistence and graceful InMemorySaver fallback.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from _compat import InMemorySaver

logger = logging.getLogger(__name__)

DEFAULT_MONGO_URI = "mongodb://admin:password@localhost:27017/?authSource=admin"
DEFAULT_DB_NAME = "langgraph_checkpoints"
DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days


def _mongodb_packages_available() -> bool:
    try:
        import pymongo  # noqa: F401
        from langgraph.checkpoint.mongodb import MongoDBSaver  # noqa: F401
        return True
    except ImportError:
        return False


def _ping_mongodb(mongo_uri: str, timeout_ms: int = 1500) -> bool:
    """Return True if MongoDB responds to an admin ping within timeout_ms."""
    try:
        from pymongo import MongoClient

        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=timeout_ms)
        try:
            client.admin.command("ping")
            return True
        finally:
            client.close()
    except Exception as exc:
        logger.info("MongoDB unreachable (%s); falling back to InMemorySaver.", exc)
        return False


@contextmanager
def create_checkpointer(
    mongo_uri: Optional[str] = None,
    db_name: Optional[str] = None,
    ttl_seconds: Optional[int] = DEFAULT_TTL_SECONDS,
    force_memory: bool = False,
) -> Iterator[tuple[Any, str]]:
    """
    Yield `(checkpointer, backend_name)` using MongoDBSaver when available,
    gracefully falling back to InMemorySaver when MongoDB is not running.
    """
    resolved_uri = mongo_uri or os.getenv("MONGO_URI", DEFAULT_MONGO_URI)
    resolved_db = db_name or os.getenv("MONGO_DB_NAME", DEFAULT_DB_NAME)
    env_force_mem = os.getenv("FORCE_IN_MEMORY", "0").lower() in ("1", "true", "yes")

    if force_memory or env_force_mem:
        logger.info("Using InMemorySaver (explicitly requested).")
        yield InMemorySaver(), "memory"
        return

    if not _mongodb_packages_available():
        logger.info("langgraph-checkpoint-mongodb / pymongo not installed; using InMemorySaver.")
        yield InMemorySaver(), "memory"
        return

    if not _ping_mongodb(resolved_uri):
        yield InMemorySaver(), "memory"
        return

    from pymongo import MongoClient
    from langgraph.checkpoint.mongodb import MongoDBSaver

    client = MongoClient(
        resolved_uri,
        maxPoolSize=25,
        minPoolSize=2,
        serverSelectionTimeoutMS=3000,
    )
    try:
        saver = MongoDBSaver(
            client=client,
            db_name=resolved_db,
            checkpoint_collection_name="checkpoints",
            writes_collection_name="checkpoint_writes",
            ttl=ttl_seconds,
        )
        logger.info("Connected to MongoDBSaver (db=%s, ttl=%ss).", resolved_db, ttl_seconds)
        yield saver, "mongodb"
    finally:
        client.close()
