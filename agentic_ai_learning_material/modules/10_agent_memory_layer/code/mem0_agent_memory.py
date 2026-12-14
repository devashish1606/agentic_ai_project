"""Mem0 + Qdrant Agent Memory Layer Reference Implementation.

Demonstrates production-grade setup, configuration, payload indexing,
multi-tenant isolation (user_id / agent_id / run_id), and full CRUD + audit
lifecycle operations using ``mem0ai`` backed by a dedicated Qdrant container.

Prerequisites:
    1. Start Qdrant:
       docker compose -f docker-compose.yml up -d
    2. Install dependencies:
       pip install mem0ai qdrant-client python-dotenv
    3. Configure environment variables (see .env.example):
       export OPENAI_API_KEY="sk-..."

Usage:
    # Validate configuration without making external API calls:
    python3 mem0_agent_memory.py --check-config

    # Run the full interactive Mem0 + Qdrant lifecycle demonstration:
    python3 mem0_agent_memory.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional if env vars are already exported
    load_dotenv = None


# Custom extraction prompt keeps extracted facts atomic, third-person, and
# free of transient conversational filler (e.g., "user said hello").
FACT_EXTRACTION_PROMPT = """
You are a precision memory extraction engine for an AI assistant.
Extract ONLY durable, atomic facts, explicit preferences, constraints, or
significant workflow outcomes from the conversation.
Rules:
1. Express each memory as a self-contained statement with explicit entities.
2. Omit greetings, pleasantries, and ephemeral small talk.
3. Preserve negations and corrections (e.g., "User no longer uses Flask; migrated to FastAPI").
4. Return JSON: {"facts": ["..."]}.
""".strip()


@dataclass(frozen=True)
class MemoryConfigSettings:
    """Typed environment settings for Mem0 + Qdrant."""

    openai_api_key: str
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 1536
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str | None = None
    collection_name: str = "agent_long_term_memory"

    @classmethod
    def from_env(cls) -> "MemoryConfigSettings":
        """Load settings from environment variables with safe defaults."""
        if load_dotenv is not None:
            load_dotenv()

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        qdrant_key = os.getenv("QDRANT_API_KEY", "").strip() or None
        return cls(
            openai_api_key=api_key,
            llm_model=os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dims=int(os.getenv("EMBEDDING_MODEL_DIMS", "1536")),
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            qdrant_api_key=qdrant_key,
            collection_name=os.getenv("QDRANT_COLLECTION", "agent_long_term_memory"),
        )


def build_mem0_config(settings: MemoryConfigSettings) -> dict[str, Any]:
    """Construct the dictionary passed to ``mem0.Memory.from_config``.

    Notice how each subsystem—LLM fact extractor, vector embedder, vector store,
    and extraction prompt—is explicitly configured so behavior is reproducible
    across staging and production environments.
    """
    vector_store_config: dict[str, Any] = {
        "collection_name": settings.collection_name,
        "host": settings.qdrant_host,
        "port": settings.qdrant_port,
        "embedding_model_dims": settings.embedding_dims,
        "on_disk": True,  # Keep payloads on disk; hot HNSW index stays in RAM
    }
    if settings.qdrant_api_key:
        vector_store_config["api_key"] = settings.qdrant_api_key

    return {
        "version": "v1.1",
        "llm": {
            "provider": "openai",
            "config": {
                "model": settings.llm_model,
                "temperature": 0.0,  # Deterministic extraction & reconciliation
                "max_tokens": 1500,
                "api_key": settings.openai_api_key,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": settings.embedding_model,
                "embedding_dims": settings.embedding_dims,
                "api_key": settings.openai_api_key,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": vector_store_config,
        },
        "custom_fact_extraction_prompt": FACT_EXTRACTION_PROMPT,
    }


def ensure_qdrant_payload_indexes(settings: MemoryConfigSettings) -> None:
    """Create Qdrant keyword payload indexes for multi-tenant pre-filtering.

    Without payload indexes on ``user_id``, ``agent_id``, and ``run_id``,
    filtered HNSW queries fall back to full payload scans as memory grows.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.models import PayloadSchemaType

    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key,
        timeout=10.0,
    )

    collections = {c.name for c in client.get_collections().collections}
    if settings.collection_name not in collections:
        # Collection will be auto-created by Mem0 on first add(); skip indexing until then.
        return

    for field_name in ("user_id", "agent_id", "run_id", "category"):
        client.create_payload_index(
            collection_name=settings.collection_name,
            field_name=field_name,
            field_schema=PayloadSchemaType.KEYWORD,
        )


class AgentMemoryService:
    """Thin production wrapper around ``mem0.Memory`` enforcing scoping rules."""

    def __init__(self, settings: MemoryConfigSettings) -> None:
        from mem0 import Memory

        if not settings.openai_api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is required to run Mem0 fact extraction and embeddings."
            )
        self.settings = settings
        self.config = build_mem0_config(settings)
        self.memory = Memory.from_config(self.config)

    @staticmethod
    def _validate_scope(
        user_id: str | None,
        agent_id: str | None,
        run_id: str | None,
    ) -> None:
        """Prevent accidental unscoped writes or reads across tenants."""
        if not any((user_id, agent_id, run_id)):
            raise ValueError(
                "At least one isolation scope (user_id, agent_id, or run_id) must be provided."
            )

    def add_interaction(
        self,
        messages: list[dict[str, str]],
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        infer: bool = True,
    ) -> dict[str, Any]:
        """Extract facts (if infer=True) and reconcile against existing memory."""
        self._validate_scope(user_id, agent_id, run_id)
        return self.memory.add(
            messages=messages,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            metadata=metadata or {},
            infer=infer,
        )

    def search_memories(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Retrieve semantically relevant memories inside an isolated tenant scope."""
        self._validate_scope(user_id, agent_id, run_id)
        return self.memory.search(
            query=query,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            limit=limit,
            filters=filters,
        )

    def list_memories(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """List all persisted memories for a given isolation scope."""
        self._validate_scope(user_id, agent_id, run_id)
        return self.memory.get_all(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
        )

    def get_history(self, memory_id: str) -> list[dict[str, Any]]:
        """Return the mutation audit log (ADD -> UPDATE -> DELETE) for a memory."""
        return self.memory.history(memory_id=memory_id)

    def update_memory(self, memory_id: str, new_text: str) -> dict[str, Any]:
        """Deterministically overwrite a memory record (e.g., user-initiated edit)."""
        return self.memory.update(memory_id=memory_id, data=new_text)

    def delete_memory(self, memory_id: str) -> dict[str, Any]:
        """Remove a single memory record by ID."""
        return self.memory.delete(memory_id=memory_id)

    def forget_user(self, user_id: str) -> dict[str, Any]:
        """GDPR Article 17 ('Right to be Forgotten') cascade erasure for a user."""
        if not user_id:
            raise ValueError("user_id must be non-empty for GDPR erasure.")
        return self.memory.delete_all(user_id=user_id)


def run_lifecycle_demo(settings: MemoryConfigSettings) -> None:
    """Execute an end-to-end Mem0 lifecycle demonstration against Qdrant."""
    service = AgentMemoryService(settings)
    user_id = "user_alice_42"
    agent_id = "support_architect_v1"
    run_id = "session_2026_12_05"

    print("\n[1] Adding initial user facts & preferences (infer=True)...")
    turn_1 = [
        {"role": "user", "content": "Hi, I'm Alice. I build backend services in Python using Flask."},
        {"role": "assistant", "content": "Nice to meet you Alice! I will keep your Python/Flask stack in mind."},
        {"role": "user", "content": "Also, I'm strictly allergic to peanuts and prefer concise bullet-point answers."},
    ]
    res_1 = service.add_interaction(
        turn_1,
        user_id=user_id,
        metadata={"category": "factual_profile", "source": "onboarding"},
    )
    print(json.dumps(res_1, indent=2, default=str))

    # Ensure Qdrant keyword payload indexes exist now that the collection is created
    ensure_qdrant_payload_indexes(settings)

    print("\n[2] Adding an agent-scoped episodic lesson (agent_id isolation)...")
    episodic_lesson = [
        {
            "role": "assistant",
            "content": "Post-mortem: Retrying Qdrant upserts without exponential backoff caused 429 bursts; always use jittered backoff.",
        }
    ]
    res_ep = service.add_interaction(
        episodic_lesson,
        agent_id=agent_id,
        run_id=run_id,
        metadata={"category": "episodic_reflection", "outcome": "mitigated"},
        infer=False,  # Store verbatim operational trajectory lesson
    )
    print(json.dumps(res_ep, indent=2, default=str))

    print("\n[3] Sending a contradicting update (Flask -> FastAPI)...")
    turn_2 = [
        {
            "role": "user",
            "content": "Quick update: our team migrated off Flask last month. I now build everything in FastAPI.",
        }
    ]
    res_2 = service.add_interaction(
        turn_2,
        user_id=user_id,
        metadata={"category": "factual_profile", "source": "chat_update"},
    )
    print(json.dumps(res_2, indent=2, default=str))

    print("\n[4] Searching user memories for 'Python web framework preference'...")
    search_hits = service.search_memories(
        query="What Python web framework and response style does the user prefer?",
        user_id=user_id,
        limit=5,
    )
    print(json.dumps(search_hits, indent=2, default=str))

    print("\n[5] Inspecting all memories & audit history for first returned ID...")
    all_memories = service.list_memories(user_id=user_id)
    results_list = all_memories.get("results", all_memories) if isinstance(all_memories, dict) else all_memories
    print(f"Total active memories for {user_id}: {len(results_list)}")

    if results_list:
        target_id = results_list[0]["id"]
        print(f"\nHistory for memory_id={target_id}:")
        print(json.dumps(service.get_history(target_id), indent=2, default=str))

        print(f"\n[6] Explicit deterministic update on memory_id={target_id}...")
        service.update_memory(target_id, f"{results_list[0]['memory']} (verified by user)")

    print(f"\n[7] GDPR Right-to-be-Forgotten cleanup for user_id={user_id}...")
    print(json.dumps(service.forget_user(user_id), indent=2, default=str))


def main() -> int:
    """CLI entrypoint supporting --check-config dry run and live execution."""
    parser = argparse.ArgumentParser(description="Mem0 + Qdrant Agent Memory Lifecycle Demo")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Print resolved Mem0 configuration (with redacted API key) and exit.",
    )
    args = parser.parse_args()

    settings = MemoryConfigSettings.from_env()
    resolved = build_mem0_config(settings)

    if args.check_config:
        # Redact secret before printing
        redacted = json.loads(json.dumps(resolved))
        for section in ("llm", "embedder"):
            key = redacted[section]["config"].get("api_key", "")
            redacted[section]["config"]["api_key"] = f"{key[:5]}...REDACTED" if key else "<NOT_SET>"
        if "api_key" in redacted["vector_store"]["config"]:
            redacted["vector_store"]["config"]["api_key"] = "<REDACTED>"
        print(json.dumps(redacted, indent=2))
        return 0

    try:
        run_lifecycle_demo(settings)
    except ImportError as exc:
        print(
            f"[ERROR] Missing dependency: {exc}. Install with: pip install mem0ai qdrant-client",
            file=sys.stderr,
        )
        return 1
    except EnvironmentError as exc:
        print(f"[ERROR] Configuration error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
