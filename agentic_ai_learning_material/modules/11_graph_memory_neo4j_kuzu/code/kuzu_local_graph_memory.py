"""Embedded Kuzu Graph Memory with Pure-Python PropertyGraph Fallback.

Provides a unified `GraphMemoryBackend` interface implemented by:
1. `KuzuGraphStore`: Embedded C++ Kuzu database (`pip install kuzu`), storing
   nodes/edges in typed columnar tables and CSR adjacency lists on disk.
2. `InMemoryPropertyGraph`: Pure-Python labeled property graph fallback with
   identical semantics (idempotent MERGE, bi-temporal invalidation, cycle-safe
   k-hop BFS, point-in-time queries, and strict tenant isolation).

Run directly:
    python3 kuzu_local_graph_memory.py
"""

from __future__ import annotations

import os
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Set, Tuple

try:
    import kuzu  # type: ignore[import-not-found]

    KUZU_AVAILABLE = True
except ImportError:
    kuzu = None  # type: ignore[assignment]
    KUZU_AVAILABLE = False


# Relations where only ONE active target per (tenant_id, subject, predicate)
# should remain valid at a given moment (e.g., primary residence or employer).
DEFAULT_EXCLUSIVE_PREDICATES: Set[str] = {
    "LIVES_IN",
    "WORKS_AT",
    "REPORTS_TO",
    "LOCATED_IN",
    "HAS_ROLE",
    "TIMEZONE_IS",
}

ALIAS_MAP: Dict[str, str] = {
    "nyc": "new york city",
    "new york": "new york city",
    "sf": "san francisco",
    "uk": "united kingdom",
    "usa": "united states",
    "u.s.": "united states",
}


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class GraphTriple:
    """Structured relational fact extracted for graph memory ingestion."""

    subject: str
    predicate: str
    object: str
    subject_type: str = "Entity"
    object_type: str = "Entity"
    confidence: float = 0.9
    exclusive: Optional[bool] = None

    def is_exclusive(self) -> bool:
        """Determine whether this predicate supersedes prior active targets."""
        if self.exclusive is not None:
            return self.exclusive
        return self.predicate.upper() in DEFAULT_EXCLUSIVE_PREDICATES


@dataclass
class GraphNode:
    """Node inside the labeled property graph."""

    tenant_id: str
    canonical_id: str
    name: str
    entity_type: str = "Entity"
    mention_count: int = 1
    created_at: str = field(default_factory=utc_now_iso)
    last_seen: str = field(default_factory=utc_now_iso)

    @property
    def uid(self) -> str:
        """Composite tenant-scoped unique identifier."""
        return f"{self.tenant_id}::{self.canonical_id}"


@dataclass
class GraphEdge:
    """Directed, bi-temporal labeled edge between two GraphNodes."""

    tenant_id: str
    src_id: str
    predicate: str
    dst_id: str
    valid_from: str
    valid_until: Optional[str] = None
    observed_at: str = field(default_factory=utc_now_iso)
    confidence: float = 0.9
    superseded_by: Optional[str] = None

    @property
    def is_active(self) -> bool:
        """Return True if the fact has not been invalidated."""
        return self.valid_until is None


@dataclass
class TraversalFact:
    """A retrieved edge enriched with hop distance and readable entity names."""

    hop: int
    src_id: str
    src_name: str
    predicate: str
    dst_id: str
    dst_name: str
    valid_from: str
    valid_until: Optional[str]
    confidence: float

    def to_sentence(self) -> str:
        """Format fact as compact, LLM-friendly natural text."""
        status = "active" if self.valid_until is None else f"ended {self.valid_until}"
        return (
            f"[hop={self.hop}, {status}, conf={self.confidence:.2f}] "
            f"{self.src_name} --({self.predicate})--> {self.dst_name}"
        )


class EntityCanonicalizer:
    """Normalizes surface entity names and predicates into canonical IDs."""

    def __init__(self, extra_aliases: Optional[Dict[str, str]] = None) -> None:
        self.aliases: Dict[str, str] = dict(ALIAS_MAP)
        if extra_aliases:
            for k, v in extra_aliases.items():
                self.aliases[k.strip().lower()] = v.strip().lower()

    def normalize_name(self, raw_name: str) -> str:
        """Collapse whitespace, trim punctuation, and resolve known aliases."""
        cleaned = re.sub(r"\s+", " ", raw_name.strip())
        lowered = cleaned.lower().strip(".,!?;:\"'")
        resolved = self.aliases.get(lowered, lowered)
        return resolved

    def canonical_id(self, raw_name: str, entity_type: str = "Entity") -> str:
        """Create a deterministic, tenant-independent canonical entity key."""
        norm = self.normalize_name(raw_name)
        slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
        type_prefix = re.sub(r"[^a-z0-9]+", "_", entity_type.lower()).strip("_") or "entity"
        return f"{type_prefix}:{slug or 'unknown'}"

    @staticmethod
    def normalize_predicate(raw_predicate: str) -> str:
        """Convert relation label into UPPER_SNAKE_CASE."""
        slug = re.sub(r"[^A-Za-z0-9]+", "_", raw_predicate.strip()).strip("_").upper()
        return slug or "RELATES_TO"


class GraphMemoryBackend(Protocol):
    """Protocol shared by KuzuGraphStore and InMemoryPropertyGraph."""

    def upsert_triple(
        self,
        tenant_id: str,
        triple: GraphTriple,
        timestamp: Optional[str] = None,
    ) -> None:
        """Idempotently ingest a triple with optional temporal invalidation."""
        ...

    def query_k_hop(
        self,
        tenant_id: str,
        seed_name_or_id: str,
        max_hops: int = 2,
        include_expired: bool = False,
        as_of: Optional[str] = None,
        limit: int = 50,
    ) -> List[TraversalFact]:
        """Traverse up to `max_hops` from a seed entity within a tenant."""
        ...

    def count_entities(self, tenant_id: str) -> int:
        """Count distinct entities owned by a tenant."""
        ...

    def count_edges(self, tenant_id: str, active_only: bool = False) -> int:
        """Count edges owned by a tenant."""
        ...

    def delete_tenant(self, tenant_id: str) -> int:
        """Delete all nodes and edges belonging to a tenant."""
        ...


class InMemoryPropertyGraph:
    """Pure-Python Labeled Property Graph backend (zero external dependencies).

    Maintains O(1) dictionary-based adjacency lists keyed by `(tenant_id, canonical_id)`
    so unit tests and local agents work cleanly even when `kuzu` is not installed.
    """

    def __init__(self, canonicalizer: Optional[EntityCanonicalizer] = None) -> None:
        self.canonicalizer = canonicalizer or EntityCanonicalizer()
        self._nodes: Dict[Tuple[str, str], GraphNode] = {}
        self._edges: List[GraphEdge] = []
        # Outgoing & incoming edge index lists for fast adjacency lookup.
        self._out_adj: Dict[Tuple[str, str], List[int]] = {}
        self._in_adj: Dict[Tuple[str, str], List[int]] = {}

    def _merge_node(
        self,
        tenant_id: str,
        raw_name: str,
        entity_type: str,
        now: str,
    ) -> GraphNode:
        cid = self.canonicalizer.canonical_id(raw_name, entity_type)
        key = (tenant_id, cid)
        existing = self._nodes.get(key)
        if existing is not None:
            existing.last_seen = now
            existing.mention_count += 1
            return existing

        display = raw_name.strip()
        node = GraphNode(
            tenant_id=tenant_id,
            canonical_id=cid,
            name=display,
            entity_type=entity_type,
            mention_count=1,
            created_at=now,
            last_seen=now,
        )
        self._nodes[key] = node
        self._out_adj.setdefault(key, [])
        self._in_adj.setdefault(key, [])
        return node

    def upsert_triple(
        self,
        tenant_id: str,
        triple: GraphTriple,
        timestamp: Optional[str] = None,
    ) -> None:
        """Idempotently merge source/target nodes and edge with temporal superseding."""
        now = timestamp or utc_now_iso()
        pred = self.canonicalizer.normalize_predicate(triple.predicate)
        src_node = self._merge_node(tenant_id, triple.subject, triple.subject_type, now)
        dst_node = self._merge_node(tenant_id, triple.object, triple.object_type, now)

        src_key = (tenant_id, src_node.canonical_id)
        dst_key = (tenant_id, dst_node.canonical_id)

        # Step 1: If predicate is exclusive, invalidate conflicting active edges.
        if triple.is_exclusive():
            for edge_idx in self._out_adj.get(src_key, []):
                edge = self._edges[edge_idx]
                if (
                    edge.predicate == pred
                    and edge.valid_until is None
                    and edge.dst_id != dst_node.canonical_id
                ):
                    edge.valid_until = now
                    edge.superseded_by = dst_node.canonical_id

        # Step 2: Idempotent MERGE for an active identical edge (src, pred, dst).
        for edge_idx in self._out_adj.get(src_key, []):
            edge = self._edges[edge_idx]
            if (
                edge.predicate == pred
                and edge.dst_id == dst_node.canonical_id
                and edge.valid_until is None
            ):
                edge.observed_at = now
                edge.confidence = max(edge.confidence, triple.confidence)
                return

        # Step 3: Insert new active edge.
        new_edge = GraphEdge(
            tenant_id=tenant_id,
            src_id=src_node.canonical_id,
            predicate=pred,
            dst_id=dst_node.canonical_id,
            valid_from=now,
            valid_until=None,
            observed_at=now,
            confidence=triple.confidence,
        )
        idx = len(self._edges)
        self._edges.append(new_edge)
        self._out_adj[src_key].append(idx)
        self._in_adj[dst_key].append(idx)

    def _resolve_seed_keys(self, tenant_id: str, seed_name_or_id: str) -> List[Tuple[str, str]]:
        """Resolve either a canonical ID or a human surface name within `tenant_id`."""
        direct = (tenant_id, seed_name_or_id)
        if direct in self._nodes:
            return [direct]

        norm_target = self.canonicalizer.normalize_name(seed_name_or_id)
        matches: List[Tuple[str, str]] = []
        for key, node in self._nodes.items():
            if key[0] != tenant_id:
                continue
            if self.canonicalizer.normalize_name(node.name) == norm_target:
                matches.append(key)
        return matches

    @staticmethod
    def _edge_visible(
        edge: GraphEdge,
        include_expired: bool,
        as_of: Optional[str],
    ) -> bool:
        """Check temporal visibility of an edge."""
        if as_of is not None:
            started = edge.valid_from <= as_of
            not_ended = edge.valid_until is None or edge.valid_until > as_of
            return started and not_ended
        if include_expired:
            return True
        return edge.valid_until is None

    def query_k_hop(
        self,
        tenant_id: str,
        seed_name_or_id: str,
        max_hops: int = 2,
        include_expired: bool = False,
        as_of: Optional[str] = None,
        limit: int = 50,
    ) -> List[TraversalFact]:
        """Run cycle-safe BFS up to `max_hops` strictly isolated to `tenant_id`."""
        if max_hops < 1:
            return []

        seeds = self._resolve_seed_keys(tenant_id, seed_name_or_id)
        if not seeds:
            return []

        results: List[TraversalFact] = []
        visited_nodes: Set[Tuple[str, str]] = set(seeds)
        seen_edge_indices: Set[int] = set()
        queue: deque[Tuple[Tuple[str, str], int]] = deque((s, 0) for s in seeds)

        while queue and len(results) < limit:
            current_key, depth = queue.popleft()
            if depth >= max_hops:
                continue

            # Traverse both outgoing and incoming edges for undirected context discovery
            candidate_indices = self._out_adj.get(current_key, []) + self._in_adj.get(current_key, [])
            for edge_idx in candidate_indices:
                if edge_idx in seen_edge_indices:
                    continue
                edge = self._edges[edge_idx]
                if edge.tenant_id != tenant_id:
                    continue
                if not self._edge_visible(edge, include_expired=include_expired, as_of=as_of):
                    continue

                seen_edge_indices.add(edge_idx)
                src_key = (tenant_id, edge.src_id)
                dst_key = (tenant_id, edge.dst_id)
                src_node = self._nodes[src_key]
                dst_node = self._nodes[dst_key]

                results.append(
                    TraversalFact(
                        hop=depth + 1,
                        src_id=edge.src_id,
                        src_name=src_node.name,
                        predicate=edge.predicate,
                        dst_id=edge.dst_id,
                        dst_name=dst_node.name,
                        valid_from=edge.valid_from,
                        valid_until=edge.valid_until,
                        confidence=edge.confidence,
                    )
                )
                if len(results) >= limit:
                    break

                next_key = dst_key if current_key == src_key else src_key
                if next_key not in visited_nodes:
                    visited_nodes.add(next_key)
                    queue.append((next_key, depth + 1))

        return results

    def count_entities(self, tenant_id: str) -> int:
        """Return total entities belonging to `tenant_id`."""
        return sum(1 for (tid, _) in self._nodes if tid == tenant_id)

    def count_edges(self, tenant_id: str, active_only: bool = False) -> int:
        """Return total (or active) edges belonging to `tenant_id`."""
        return sum(
            1
            for e in self._edges
            if e.tenant_id == tenant_id and (not active_only or e.valid_until is None)
        )

    def delete_tenant(self, tenant_id: str) -> int:
        """Remove all nodes and edges for `tenant_id` and rebuild adjacency indices."""
        removed = sum(1 for (tid, _) in self._nodes if tid == tenant_id)
        self._nodes = {k: v for k, v in self._nodes.items() if k[0] != tenant_id}
        self._edges = [e for e in self._edges if e.tenant_id != tenant_id]
        self._out_adj = {k: [] for k in self._nodes}
        self._in_adj = {k: [] for k in self._nodes}
        for idx, edge in enumerate(self._edges):
            self._out_adj[(edge.tenant_id, edge.src_id)].append(idx)
            self._in_adj[(edge.tenant_id, edge.dst_id)].append(idx)
        return removed


class KuzuGraphStore:
    """Embedded Kuzu C++ graph database implementation of `GraphMemoryBackend`."""

    def __init__(
        self,
        db_path: str | Path,
        canonicalizer: Optional[EntityCanonicalizer] = None,
    ) -> None:
        if not KUZU_AVAILABLE:
            raise ImportError(
                "The 'kuzu' package is not installed. "
                "Install it with `pip install kuzu`, or use `InMemoryPropertyGraph`."
            )
        self.db_path = str(db_path)
        self.canonicalizer = canonicalizer or EntityCanonicalizer()
        self.db = kuzu.Database(self.db_path)
        self.conn = kuzu.Connection(self.db)
        self._init_schema()

    def _init_schema(self) -> None:
        """Create strongly typed Kuzu node and relationship tables idempotently."""
        self.conn.execute(
            """
            CREATE NODE TABLE IF NOT EXISTS Entity(
                uid STRING,
                tenant_id STRING,
                canonical_id STRING,
                name STRING,
                entity_type STRING,
                mention_count INT64,
                created_at STRING,
                last_seen STRING,
                PRIMARY KEY (uid)
            )
            """
        )
        self.conn.execute(
            """
            CREATE REL TABLE IF NOT EXISTS RELATES_TO(
                FROM Entity TO Entity,
                tenant_id STRING,
                predicate STRING,
                valid_from STRING,
                valid_until STRING,
                observed_at STRING,
                confidence DOUBLE,
                is_active BOOLEAN,
                superseded_by STRING
            )
            """
        )

    def _merge_node(self, tenant_id: str, raw_name: str, entity_type: str, now: str) -> str:
        cid = self.canonicalizer.canonical_id(raw_name, entity_type)
        uid = f"{tenant_id}::{cid}"
        self.conn.execute(
            """
            MERGE (e:Entity {uid: $uid})
            ON CREATE SET
                e.tenant_id = $tenant_id,
                e.canonical_id = $cid,
                e.name = $name,
                e.entity_type = $etype,
                e.mention_count = 1,
                e.created_at = $now,
                e.last_seen = $now
            ON MATCH SET
                e.last_seen = $now,
                e.mention_count = e.mention_count + 1
            """,
            parameters={
                "uid": uid,
                "tenant_id": tenant_id,
                "cid": cid,
                "name": raw_name.strip(),
                "etype": entity_type,
                "now": now,
            },
        )
        return cid

    def upsert_triple(
        self,
        tenant_id: str,
        triple: GraphTriple,
        timestamp: Optional[str] = None,
    ) -> None:
        """Idempotently ingest a triple into Kuzu with exclusive-edge invalidation."""
        now = timestamp or utc_now_iso()
        pred = self.canonicalizer.normalize_predicate(triple.predicate)
        src_cid = self._merge_node(tenant_id, triple.subject, triple.subject_type, now)
        dst_cid = self._merge_node(tenant_id, triple.object, triple.object_type, now)
        src_uid = f"{tenant_id}::{src_cid}"
        dst_uid = f"{tenant_id}::{dst_cid}"

        if triple.is_exclusive():
            self.conn.execute(
                """
                MATCH (s:Entity {uid: $src_uid})-[r:RELATES_TO]->(o:Entity)
                WHERE r.tenant_id = $tenant_id
                  AND r.predicate = $pred
                  AND r.is_active = true
                  AND o.canonical_id <> $dst_cid
                SET r.valid_until = $now,
                    r.is_active = false,
                    r.superseded_by = $dst_cid
                """,
                parameters={
                    "src_uid": src_uid,
                    "tenant_id": tenant_id,
                    "pred": pred,
                    "dst_cid": dst_cid,
                    "now": now,
                },
            )

        existing = self.conn.execute(
            """
            MATCH (s:Entity {uid: $src_uid})-[r:RELATES_TO]->(o:Entity {uid: $dst_uid})
            WHERE r.predicate = $pred AND r.is_active = true
            RETURN count(r) AS cnt
            """,
            parameters={"src_uid": src_uid, "dst_uid": dst_uid, "pred": pred},
        )
        row = existing.get_next() if existing.has_next() else [0]
        if row[0] > 0:
            self.conn.execute(
                """
                MATCH (s:Entity {uid: $src_uid})-[r:RELATES_TO]->(o:Entity {uid: $dst_uid})
                WHERE r.predicate = $pred AND r.is_active = true
                SET r.observed_at = $now,
                    r.confidence = CASE WHEN $conf > r.confidence THEN $conf ELSE r.confidence END
                """,
                parameters={
                    "src_uid": src_uid,
                    "dst_uid": dst_uid,
                    "pred": pred,
                    "now": now,
                    "conf": float(triple.confidence),
                },
            )
            return

        self.conn.execute(
            """
            MATCH (s:Entity {uid: $src_uid}), (o:Entity {uid: $dst_uid})
            CREATE (s)-[r:RELATES_TO {
                tenant_id: $tenant_id,
                predicate: $pred,
                valid_from: $now,
                valid_until: '',
                observed_at: $now,
                confidence: $conf,
                is_active: true,
                superseded_by: ''
            }]->(o)
            """,
            parameters={
                "src_uid": src_uid,
                "dst_uid": dst_uid,
                "tenant_id": tenant_id,
                "pred": pred,
                "now": now,
                "conf": float(triple.confidence),
            },
        )

    def query_k_hop(
        self,
        tenant_id: str,
        seed_name_or_id: str,
        max_hops: int = 2,
        include_expired: bool = False,
        as_of: Optional[str] = None,
        limit: int = 50,
    ) -> List[TraversalFact]:
        """Execute tenant-isolated BFS over Kuzu active/point-in-time edges."""
        if max_hops < 1:
            return []

        res = self.conn.execute(
            """
            MATCH (e:Entity)
            WHERE e.tenant_id = $tenant_id
              AND (e.canonical_id = $seed OR lower(e.name) = $seed_lower)
            RETURN e.canonical_id, e.name
            """,
            parameters={
                "tenant_id": tenant_id,
                "seed": seed_name_or_id,
                "seed_lower": self.canonicalizer.normalize_name(seed_name_or_id),
            },
        )
        seeds: List[str] = []
        while res.has_next():
            seeds.append(res.get_next()[0])
        if not seeds:
            return []

        visited: Set[str] = set(seeds)
        seen_edges: Set[Tuple[str, str, str, str]] = set()
        queue: deque[Tuple[str, int]] = deque((s, 0) for s in seeds)
        facts: List[TraversalFact] = []

        while queue and len(facts) < limit:
            cur_cid, depth = queue.popleft()
            if depth >= max_hops:
                continue
            cur_uid = f"{tenant_id}::{cur_cid}"
            neighbors = self.conn.execute(
                """
                MATCH (a:Entity {uid: $cur_uid})-[r:RELATES_TO]-(b:Entity)
                WHERE r.tenant_id = $tenant_id AND b.tenant_id = $tenant_id
                RETURN startNode(r).canonical_id, startNode(r).name,
                       r.predicate, endNode(r).canonical_id, endNode(r).name,
                       r.valid_from, r.valid_until, r.confidence, r.is_active, b.canonical_id
                """,
                parameters={"cur_uid": cur_uid, "tenant_id": tenant_id},
            )
            while neighbors.has_next() and len(facts) < limit:
                s_cid, s_name, pred, d_cid, d_name, v_from, v_until, conf, is_act, b_cid = neighbors.get_next()
                v_until_opt = v_until if v_until else None
                if as_of is not None:
                    if not (v_from <= as_of and (v_until_opt is None or v_until_opt > as_of)):
                        continue
                elif not include_expired and not is_act:
                    continue

                edge_key = (s_cid, pred, d_cid, v_from)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)

                facts.append(
                    TraversalFact(
                        hop=depth + 1,
                        src_id=s_cid,
                        src_name=s_name,
                        predicate=pred,
                        dst_id=d_cid,
                        dst_name=d_name,
                        valid_from=v_from,
                        valid_until=v_until_opt,
                        confidence=float(conf),
                    )
                )
                if b_cid not in visited:
                    visited.add(b_cid)
                    queue.append((b_cid, depth + 1))

        return facts

    def count_entities(self, tenant_id: str) -> int:
        res = self.conn.execute(
            "MATCH (e:Entity {tenant_id: $tid}) RETURN count(e)",
            parameters={"tid": tenant_id},
        )
        return int(res.get_next()[0]) if res.has_next() else 0

    def count_edges(self, tenant_id: str, active_only: bool = False) -> int:
        query = (
            "MATCH (:Entity)-[r:RELATES_TO]->(:Entity) "
            "WHERE r.tenant_id = $tid"
            + (" AND r.is_active = true" if active_only else "")
            + " RETURN count(r)"
        )
        res = self.conn.execute(query, parameters={"tid": tenant_id})
        return int(res.get_next()[0]) if res.has_next() else 0

    def delete_tenant(self, tenant_id: str) -> int:
        before = self.count_entities(tenant_id)
        self.conn.execute(
            "MATCH (e:Entity {tenant_id: $tid}) DETACH DELETE e",
            parameters={"tid": tenant_id},
        )
        return before


def create_local_graph_backend(db_path: Optional[str | Path] = None) -> GraphMemoryBackend:
    """Factory that uses Kuzu when installed and falls back to InMemoryPropertyGraph."""
    if KUZU_AVAILABLE and db_path is not None:
        return KuzuGraphStore(db_path=db_path)
    return InMemoryPropertyGraph()


class LocalGraphMemoryAgent:
    """Agentic memory orchestrator combining extraction, storage, and k-hop recall."""

    # Simple deterministic patterns for zero-API-key offline demos & tests.
    _PATTERNS: Tuple[Tuple[re.Pattern[str], str, str, str], ...] = (
        (
            re.compile(r"\b([A-Z][a-zA-Z]+)\s+lives in\s+([A-Z][a-zA-Z\s]+?)(?:[.,;]|$)"),
            "LIVES_IN",
            "Person",
            "City",
        ),
        (
            re.compile(r"\b([A-Z][a-zA-Z]+)\s+moved to\s+([A-Z][a-zA-Z\s]+?)(?:[.,;]|$)"),
            "LIVES_IN",
            "Person",
            "City",
        ),
        (
            re.compile(r"\b([A-Z][a-zA-Z]+)\s+works at\s+([A-Z][a-zA-Z0-9\s]+?)(?:[.,;]|$)"),
            "WORKS_AT",
            "Person",
            "Company",
        ),
        (
            re.compile(r"\b([A-Z][a-zA-Z]+)\s+joined\s+([A-Z][a-zA-Z0-9\s]+?)(?:[.,;]|$)"),
            "WORKS_AT",
            "Person",
            "Company",
        ),
        (
            re.compile(r"\b([A-Z][a-zA-Z0-9]+)\s+is headquartered in\s+([A-Z][a-zA-Z\s]+?)(?:[.,;]|$)"),
            "LOCATED_IN",
            "Company",
            "City",
        ),
        (
            re.compile(r"\b([A-Z][a-zA-Z]+)\s+knows\s+([A-Z][a-zA-Z]+)(?:[.,;]|$)"),
            "KNOWS",
            "Person",
            "Person",
        ),
    )

    def __init__(
        self,
        backend: Optional[GraphMemoryBackend] = None,
        llm_extractor: Optional[Callable[[str], List[GraphTriple]]] = None,
    ) -> None:
        self.backend: GraphMemoryBackend = backend or InMemoryPropertyGraph()
        self.llm_extractor = llm_extractor

    def extract_triples(self, text: str) -> List[GraphTriple]:
        """Extract triples using custom LLM extractor if configured, else regex rules."""
        if self.llm_extractor is not None:
            return self.llm_extractor(text)

        triples: List[GraphTriple] = []
        for pattern, pred, s_type, o_type in self._PATTERNS:
            for match in pattern.finditer(text):
                subj = match.group(1).strip()
                obj = match.group(2).strip()
                triples.append(
                    GraphTriple(
                        subject=subj,
                        predicate=pred,
                        object=obj,
                        subject_type=s_type,
                        object_type=o_type,
                        confidence=0.92,
                    )
                )
        return triples

    def remember(
        self,
        tenant_id: str,
        text: str,
        timestamp: Optional[str] = None,
    ) -> List[GraphTriple]:
        """Extract and persist triples from a conversation utterance."""
        triples = self.extract_triples(text)
        for triple in triples:
            self.backend.upsert_triple(tenant_id=tenant_id, triple=triple, timestamp=timestamp)
        return triples

    def recall_context(
        self,
        tenant_id: str,
        seed_entity: str,
        max_hops: int = 2,
        include_expired: bool = False,
        as_of: Optional[str] = None,
    ) -> str:
        """Assemble a compact relational prompt block for the LLM."""
        facts = self.backend.query_k_hop(
            tenant_id=tenant_id,
            seed_name_or_id=seed_entity,
            max_hops=max_hops,
            include_expired=include_expired,
            as_of=as_of,
        )
        if not facts:
            return f"No graph memory found for '{seed_entity}' (tenant={tenant_id})."
        lines = [f"Graph Memory Context (seed={seed_entity}, hops<= {max_hops}):"]
        lines.extend(f"- {fact.to_sentence()}" for fact in facts)
        return "\n".join(lines)


def main() -> None:
    """Demonstrate multi-hop recall and temporal superseding locally."""
    db_dir = os.getenv("KUZU_DB_PATH")
    backend = create_local_graph_backend(db_path=db_dir)
    agent = LocalGraphMemoryAgent(backend=backend)
    backend_name = type(backend).__name__
    print(f"Running LocalGraphMemoryAgent with backend={backend_name} (kuzu_installed={KUZU_AVAILABLE})")

    tenant = "user_alice"
    agent.remember(tenant, "Alice lives in NYC.", timestamp="2024-01-10T10:00:00+00:00")
    agent.remember(tenant, "Alice works at BetaCorp.", timestamp="2024-02-01T10:00:00+00:00")
    agent.remember(tenant, "BetaCorp is headquartered in Boston.", timestamp="2024-02-01T10:00:00+00:00")

    # Temporal state change: Alice changes jobs and moves cities
    agent.remember(tenant, "Alice joined Acme.", timestamp="2025-05-01T10:00:00+00:00")
    agent.remember(tenant, "Acme is headquartered in Zurich.", timestamp="2025-05-01T10:00:00+00:00")
    agent.remember(tenant, "Alice moved to Berlin.", timestamp="2025-06-01T10:00:00+00:00")

    print("\n--- Current Active 2-Hop Context for Alice ---")
    print(agent.recall_context(tenant, "Alice", max_hops=2))

    print("\n--- Historical Audit (as_of=2024-06-01) ---")
    print(agent.recall_context(tenant, "Alice", max_hops=2, as_of="2024-06-01T00:00:00+00:00"))


if __name__ == "__main__":
    main()
