"""Neo4j Aura + Mem0 `graph_store` Memory Agent and Bolt Helper.

Demonstrates two complementary production patterns:
1. `build_mem0_graph_config()` & `Mem0GraphAgent`: Configures Mem0 (`mem0ai`)
   with `graph_store.provider = "neo4j"` for automatic LLM entity/relation
   extraction, deduplication, and graph-enhanced recall.
2. `Neo4jBoltMemoryClient`: Direct `neo4j` Bolt driver (`neo4j+s://` TLS)
   helper with Aura-tuned connection pooling, uniqueness constraint bootstrap,
   parameterized Cypher `UNWIND` `MERGE`, bi-temporal invalidation, and k-hop
   subgraph retrieval.

Environment variables (see `.env.example` convention):
    NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
    NEO4J_USERNAME=neo4j
    NEO4J_PASSWORD=your-aura-password
    NEO4J_DATABASE=neo4j
    OPENAI_API_KEY=sk-...

Run directly:
    python3 neo4j_mem0_agent.py
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

try:
    from neo4j import GraphDatabase  # type: ignore[import-not-found]

    NEO4J_DRIVER_AVAILABLE = True
except ImportError:
    GraphDatabase = None  # type: ignore[assignment]
    NEO4J_DRIVER_AVAILABLE = False

try:
    from mem0 import Memory  # type: ignore[import-not-found]

    MEM0_AVAILABLE = True
except ImportError:
    Memory = None  # type: ignore[assignment]
    MEM0_AVAILABLE = False


# Strict allowlist for validating dynamic Neo4j labels or relationship types
# (Cypher parameters cannot bind labels/types directly).
SAFE_IDENTIFIER_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,31}$")


def validate_cypher_identifier(identifier: str) -> str:
    """Validate a label or relationship type against an explicit allowlist regex."""
    candidate = identifier.strip().upper()
    if not SAFE_IDENTIFIER_RE.match(candidate):
        raise ValueError(
            f"Unsafe Cypher identifier '{identifier}'. "
            "Must match ^[A-Z][A-Z0-9_]{1,31}$."
        )
    return candidate


@dataclass(frozen=True)
class Neo4jConnectionSettings:
    """Runtime connection settings loaded strictly from environment variables."""

    uri: str
    username: str
    password: str
    database: str = "neo4j"

    @classmethod
    def from_env(cls) -> "Neo4jConnectionSettings":
        """Load Neo4j Aura/Bolt settings from environment variables."""
        uri = os.getenv("NEO4J_URI", "").strip()
        username = os.getenv("NEO4J_USERNAME", "neo4j").strip()
        password = os.getenv("NEO4J_PASSWORD", "").strip()
        database = os.getenv("NEO4J_DATABASE", "neo4j").strip()
        if not uri or not password:
            raise EnvironmentError(
                "Missing NEO4J_URI or NEO4J_PASSWORD environment variables. "
                "Export your AuraDB `neo4j+s://` URI and password before connecting."
            )
        return cls(uri=uri, username=username, password=password, database=database)


def build_mem0_graph_config(
    neo4j_uri: Optional[str] = None,
    neo4j_username: Optional[str] = None,
    neo4j_password: Optional[str] = None,
    neo4j_database: Optional[str] = None,
    llm_model: str = "gpt-4o-mini",
    embedding_model: str = "text-embedding-3-small",
) -> Dict[str, Any]:
    """Build a Mem0 configuration dict enabling Neo4j `graph_store`.

    Defaults to reading secrets from environment variables (`NEO4J_URI`,
    `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `OPENAI_API_KEY`) so secrets are never
    hardcoded in source files.
    """
    return {
        "version": "v1.1",
        "llm": {
            "provider": "openai",
            "config": {
                "model": llm_model,
                "temperature": 0.0,
                "api_key": os.getenv("OPENAI_API_KEY", ""),
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": embedding_model,
                "api_key": os.getenv("OPENAI_API_KEY", ""),
            },
        },
        "graph_store": {
            "provider": "neo4j",
            "config": {
                "url": neo4j_uri or os.getenv("NEO4J_URI", "neo4j+s://example.databases.neo4j.io"),
                "username": neo4j_username or os.getenv("NEO4J_USERNAME", "neo4j"),
                "password": neo4j_password or os.getenv("NEO4J_PASSWORD", ""),
                "database": neo4j_database or os.getenv("NEO4J_DATABASE", "neo4j"),
            },
        },
    }


class Mem0GraphAgent:
    """High-level conversational memory agent backed by Mem0 + Neo4j graph_store."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        if not MEM0_AVAILABLE:
            raise ImportError(
                "The 'mem0ai' package is not installed. "
                "Install with `pip install mem0ai langchain-neo4j neo4j`."
            )
        self.config = config or build_mem0_graph_config()
        self.memory = Memory.from_config(self.config)

    def add_turn(self, user_id: str, messages: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        """Extract facts & graph relationships from chat messages into Mem0 + Neo4j."""
        return self.memory.add(list(messages), user_id=user_id)

    def search_context(self, user_id: str, query: str, limit: int = 8) -> Dict[str, Any]:
        """Retrieve hybrid vector memories + Neo4j graph relations for `user_id`."""
        return self.memory.search(query=query, user_id=user_id, limit=limit)


class Neo4jBoltMemoryClient:
    """Direct Neo4j Bolt helper for custom temporal & multi-hop agent queries.

    Complements Mem0 when an agent needs explicit bi-temporal invalidation
    (`valid_until`), custom `UNWIND` batching, or deterministic `k`-hop Cypher.
    """

    BOOTSTRAP_STATEMENTS: tuple[str, ...] = (
        """
        CREATE CONSTRAINT entity_tenant_canonical_unique IF NOT EXISTS
        FOR (e:Entity)
        REQUIRE (e.tenant_id, e.canonical_id) IS UNIQUE
        """,
        """
        CREATE INDEX rel_valid_until_idx IF NOT EXISTS
        FOR ()-[r:RELATES_TO]-()
        ON (r.valid_until)
        """,
        """
        CREATE INDEX entity_tenant_name_idx IF NOT EXISTS
        FOR (e:Entity)
        ON (e.tenant_id, e.name)
        """,
    )

    BATCH_UPSERT_CYPHER: str = """
    UNWIND $triples AS row
    MERGE (s:Entity {tenant_id: $tenant_id, canonical_id: row.src_id})
      ON CREATE SET s.name = row.src_name, s.entity_type = row.src_type, s.created_at = datetime($now)
      ON MATCH SET  s.last_seen = datetime($now)
    MERGE (o:Entity {tenant_id: $tenant_id, canonical_id: row.dst_id})
      ON CREATE SET o.name = row.dst_name, o.entity_type = row.dst_type, o.created_at = datetime($now)
      ON MATCH SET  o.last_seen = datetime($now)
    MERGE (s)-[r:RELATES_TO {
        tenant_id: $tenant_id,
        predicate: row.predicate,
        is_active: true
    }]->(o)
      ON CREATE SET
        r.valid_from = datetime($now),
        r.valid_until = null,
        r.observed_at = datetime($now),
        r.confidence = row.confidence
      ON MATCH SET
        r.observed_at = datetime($now)
    RETURN count(r) AS upserted_edges
    """

    TEMPORAL_SUPERSEDE_CYPHER: str = """
    MATCH (s:Entity {tenant_id: $tenant_id, canonical_id: $src_id})
    OPTIONAL MATCH (s)-[old:RELATES_TO {
        tenant_id: $tenant_id,
        predicate: $predicate,
        is_active: true
    }]->(prev:Entity)
    WHERE prev.canonical_id <> $dst_id
    SET old.valid_until = datetime($now),
        old.is_active = false,
        old.superseded_by = $dst_id
    WITH s
    MERGE (o:Entity {tenant_id: $tenant_id, canonical_id: $dst_id})
      ON CREATE SET o.name = $dst_name, o.created_at = datetime($now)
      ON MATCH SET  o.last_seen = datetime($now)
    MERGE (s)-[r:RELATES_TO {
        tenant_id: $tenant_id,
        predicate: $predicate,
        is_active: true
    }]->(o)
      ON CREATE SET
        r.valid_from = datetime($now),
        r.valid_until = null,
        r.observed_at = datetime($now),
        r.confidence = $confidence
    RETURN s.canonical_id AS src, r.predicate AS predicate, o.canonical_id AS dst
    """

    K_HOP_ACTIVE_CYPHER: str = """
    MATCH path = (seed:Entity {tenant_id: $tenant_id, canonical_id: $seed_id})
                 -[r:RELATES_TO*1..3]-(neighbor:Entity)
    WHERE neighbor.tenant_id = $tenant_id
      AND length(path) <= $max_hops
      AND ALL(rel IN relationships(path)
              WHERE rel.tenant_id = $tenant_id AND rel.valid_until IS NULL)
    RETURN
      [n IN nodes(path) | n.name] AS chain,
      [rel IN relationships(path) | {
        src: startNode(rel).name,
        predicate: rel.predicate,
        dst: endNode(rel).name,
        confidence: rel.confidence
      }] AS edges,
      length(path) AS hops
    ORDER BY hops ASC
    LIMIT $limit
    """

    def __init__(self, settings: Neo4jConnectionSettings) -> None:
        if not NEO4J_DRIVER_AVAILABLE:
            raise ImportError(
                "The 'neo4j' driver is not installed. Install it with `pip install neo4j`."
            )
        self.settings = settings
        # Aura-safe connection pool settings prevent stale cloud socket errors.
        self.driver = GraphDatabase.driver(
            settings.uri,
            auth=(settings.username, settings.password),
            max_connection_lifetime=1800,
            liveness_check_timeout=30.0,
            max_connection_pool_size=50,
        )

    def close(self) -> None:
        """Close the underlying Neo4j Bolt driver pool."""
        self.driver.close()

    def verify_connectivity(self) -> None:
        """Verify TLS + Bolt handshake with AuraDB / Neo4j server."""
        self.driver.verify_connectivity()

    def bootstrap_schema(self) -> None:
        """Create mandatory uniqueness constraints and indexes idempotently."""
        with self.driver.session(database=self.settings.database) as session:
            for stmt in self.BOOTSTRAP_STATEMENTS:
                session.run(stmt)

    def upsert_triples_batch(
        self,
        tenant_id: str,
        triples: List[Dict[str, Any]],
        now_iso: Optional[str] = None,
    ) -> int:
        """Batch-upsert triples in a single Bolt transaction using UNWIND."""
        if not triples:
            return 0
        now = now_iso or datetime.now(timezone.utc).isoformat()
        with self.driver.session(database=self.settings.database) as session:
            result = session.run(
                self.BATCH_UPSERT_CYPHER,
                tenant_id=tenant_id,
                triples=triples,
                now=now,
            )
            record = result.single()
            return int(record["upserted_edges"]) if record else 0

    def supersede_exclusive_fact(
        self,
        tenant_id: str,
        src_id: str,
        dst_id: str,
        dst_name: str,
        predicate: str,
        confidence: float = 0.95,
        now_iso: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """Invalidate prior active exclusive edges and insert the new active edge."""
        safe_pred = validate_cypher_identifier(predicate)
        now = now_iso or datetime.now(timezone.utc).isoformat()
        with self.driver.session(database=self.settings.database) as session:
            record = session.run(
                self.TEMPORAL_SUPERSEDE_CYPHER,
                tenant_id=tenant_id,
                src_id=src_id,
                dst_id=dst_id,
                dst_name=dst_name,
                predicate=safe_pred,
                confidence=confidence,
                now=now,
            ).single()
            return dict(record) if record else None

    def query_active_k_hop(
        self,
        tenant_id: str,
        seed_id: str,
        max_hops: int = 2,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """Retrieve active, tenant-isolated subgraphs within `max_hops` (1..3)."""
        bounded_hops = max(1, min(int(max_hops), 3))
        with self.driver.session(database=self.settings.database) as session:
            records = session.run(
                self.K_HOP_ACTIVE_CYPHER,
                tenant_id=tenant_id,
                seed_id=seed_id,
                max_hops=bounded_hops,
                limit=limit,
            )
            return [dict(r) for r in records]


def main() -> None:
    """Inspect Mem0+Neo4j config and run a live smoke test if credentials exist."""
    config = build_mem0_graph_config()
    redacted_config = json.loads(json.dumps(config))
    if redacted_config["llm"]["config"]["api_key"]:
        redacted_config["llm"]["config"]["api_key"] = "***REDACTED***"
    if redacted_config["embedder"]["config"]["api_key"]:
        redacted_config["embedder"]["config"]["api_key"] = "***REDACTED***"
    if redacted_config["graph_store"]["config"]["password"]:
        redacted_config["graph_store"]["config"]["password"] = "***REDACTED***"

    print("Mem0 + Neo4j Graph Store Config Preview:")
    print(json.dumps(redacted_config, indent=2))
    print(
        f"\nEnvironment check: neo4j_driver={NEO4J_DRIVER_AVAILABLE}, "
        f"mem0={MEM0_AVAILABLE}, NEO4J_URI_set={bool(os.getenv('NEO4J_URI'))}"
    )

    if NEO4J_DRIVER_AVAILABLE and os.getenv("NEO4J_URI") and os.getenv("NEO4J_PASSWORD"):
        settings = Neo4jConnectionSettings.from_env()
        client = Neo4jBoltMemoryClient(settings)
        try:
            client.verify_connectivity()
            client.bootstrap_schema()
            print("Connected to Neo4j AuraDB and verified schema constraints!")
        finally:
            client.close()
    else:
        print(
            "Skipping live AuraDB connection (set NEO4J_URI, NEO4J_PASSWORD, "
            "and install `neo4j` / `mem0ai` to run against AuraDB)."
        )


if __name__ == "__main__":
    main()
