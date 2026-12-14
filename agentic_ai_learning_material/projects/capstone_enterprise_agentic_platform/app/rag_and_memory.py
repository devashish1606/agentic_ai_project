"""Hybrid RAG + Factual/Episodic Memory + Graph Entity-Relation Layer.

Connects Module 07 (RAG & Qdrant Vector Search), Module 10 (Agent Memory Layer
& ADD/UPDATE/NOOP Reconciliation), and Module 11 (Graph Memory with Neo4j/Kuzu).
Provides pure-Python in-memory engines as zero-dependency fallbacks alongside
production Qdrant and Neo4j integration hooks.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def deterministic_embed(text: str, dims: int = 128) -> List[float]:
    """Compute a deterministic L2-normalized dense vector using word + 3-gram hashing."""
    vec = [0.0] * dims
    tokens = _tokenize(text)
    if not tokens:
        return vec

    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 3:
            for idx in range(len(tok) - 2):
                features.append((f"g:{tok[idx:idx + 3]}", 0.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class DocumentChunk:
    """Chunk indexed in the semantic vector store."""

    doc_id: str
    text: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    vector: List[float] = field(default_factory=list)


@dataclass
class MemoryRecord:
    """Factual or episodic memory item tracked per user/tenant."""

    memory_id: str
    user_id: str
    text: str
    memory_type: str  # "factual" | "episodic" | "semantic"
    key: Optional[str] = None
    version: int = 1
    updated_at: float = field(default_factory=time.time)
    vector: List[float] = field(default_factory=list)


@dataclass(frozen=True)
class GraphTriple:
    """Directed labeled edge in the enterprise entity-relation graph."""

    subject: str
    relation: str
    obj: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorKnowledgeStore:
    """Qdrant-backed semantic search with pure-Python in-memory fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chunks: Dict[str, DocumentChunk] = {}
        self._qdrant_client: Any = None

        if not settings.mock_mode and settings.qdrant_url:
            try:
                from qdrant_client import QdrantClient  # type: ignore

                self._qdrant_client = QdrantClient(url=settings.qdrant_url, timeout=3.0)
            except Exception:  # noqa: BLE001
                self._qdrant_client = None

    @property
    def backend_name(self) -> str:
        return "qdrant" if self._qdrant_client is not None else "in_memory_cosine"

    def upsert_document(
        self,
        text: str,
        source: str,
        doc_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DocumentChunk:
        """Index a document chunk into Qdrant (if active) and local fallback cache."""
        cid = doc_id or str(uuid.uuid4())
        vec = deterministic_embed(text)
        chunk = DocumentChunk(
            doc_id=cid,
            text=text,
            source=source,
            metadata=metadata or {},
            vector=vec,
        )
        self._chunks[cid] = chunk

        if self._qdrant_client is not None:
            try:
                from qdrant_client.models import Distance, PointStruct, VectorParams  # type: ignore

                if not self._qdrant_client.collection_exists(self.settings.qdrant_collection):
                    self._qdrant_client.create_collection(
                        collection_name=self.settings.qdrant_collection,
                        vectors_config=VectorParams(size=len(vec), distance=Distance.COSINE),
                    )
                self._qdrant_client.upsert(
                    collection_name=self.settings.qdrant_collection,
                    points=[
                        PointStruct(
                            id=abs(hash(cid)) % (2**63 - 1),
                            vector=vec,
                            payload={"doc_id": cid, "text": text, "source": source, **(metadata or {})},
                        )
                    ],
                )
            except Exception:  # noqa: BLE001
                # Fall back cleanly to local store if Qdrant is temporarily unreachable
                pass

        return chunk

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top-k semantically relevant chunks."""
        q_vec = deterministic_embed(query)

        if self._qdrant_client is not None:
            try:
                hits = self._qdrant_client.search(
                    collection_name=self.settings.qdrant_collection,
                    query_vector=q_vec,
                    limit=top_k,
                )
                if hits:
                    return [
                        {
                            "doc_id": str(h.payload.get("doc_id", h.id)),
                            "text": h.payload.get("text", ""),
                            "source": h.payload.get("source", "qdrant"),
                            "score": round(float(h.score), 4),
                        }
                        for h in hits
                    ]
            except Exception:  # noqa: BLE001
                pass

        scored: List[Tuple[float, DocumentChunk]] = []
        q_tokens = set(_tokenize(query))
        for chunk in self._chunks.values():
            cos = cosine_similarity(q_vec, chunk.vector)
            c_tokens = set(_tokenize(chunk.text))
            lexical = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            hybrid_score = 0.7 * cos + 0.3 * lexical
            scored.append((hybrid_score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "source": chunk.source,
                "score": round(score, 4),
                "metadata": chunk.metadata,
            }
            for score, chunk in scored[:top_k]
        ]


class MemoryLayer:
    """Factual & Episodic memory store with Mem0-style ADD / UPDATE / NOOP reconciliation."""

    def __init__(self) -> None:
        self._records: Dict[str, List[MemoryRecord]] = {}

    def reconcile_and_store(
        self,
        user_id: str,
        text: str,
        memory_type: str = "factual",
        key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Reconcile incoming memory against existing user memories (`ADD`/`UPDATE`/`NOOP`)."""
        user_memories = self._records.setdefault(user_id, [])
        cleaned = " ".join(text.strip().split())
        vec = deterministic_embed(cleaned)

        best_match: Optional[MemoryRecord] = None
        best_sim = 0.0
        for rec in user_memories:
            if key and rec.key == key:
                best_match = rec
                best_sim = cosine_similarity(vec, rec.vector)
                break
            sim = cosine_similarity(vec, rec.vector)
            if sim > best_sim:
                best_sim = sim
                best_match = rec

        if best_match is not None:
            if best_match.text.lower() == cleaned.lower() or best_sim >= 0.94:
                return {
                    "operation": "NOOP",
                    "memory_id": best_match.memory_id,
                    "similarity": round(best_sim, 4),
                    "text": best_match.text,
                }
            if (key and best_match.key == key) or (
                memory_type == "factual" and best_sim >= 0.58
            ):
                best_match.text = cleaned
                best_match.version += 1
                best_match.updated_at = time.time()
                best_match.vector = vec
                return {
                    "operation": "UPDATE",
                    "memory_id": best_match.memory_id,
                    "version": best_match.version,
                    "similarity": round(best_sim, 4),
                    "text": best_match.text,
                }

        new_rec = MemoryRecord(
            memory_id=str(uuid.uuid4()),
            user_id=user_id,
            text=cleaned,
            memory_type=memory_type,
            key=key,
            vector=vec,
        )
        user_memories.append(new_rec)
        return {
            "operation": "ADD",
            "memory_id": new_rec.memory_id,
            "version": new_rec.version,
            "text": new_rec.text,
        }

    def retrieve(
        self,
        user_id: str,
        query: str,
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """Retrieve ranked factual/episodic memories for a user."""
        user_memories = self._records.get(user_id, [])
        if not user_memories:
            return []
        q_vec = deterministic_embed(query)
        scored = [
            (cosine_similarity(q_vec, rec.vector), rec)
            for rec in user_memories
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "memory_id": rec.memory_id,
                "memory_type": rec.memory_type,
                "key": rec.key,
                "version": rec.version,
                "text": rec.text,
                "score": round(score, 4),
            }
            for score, rec in scored[:top_k]
        ]


class GraphMemoryStore:
    """Entity-relation graph store with Neo4j driver hook and pure-Python BFS fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._triples: List[GraphTriple] = []
        self._adj: Dict[str, List[GraphTriple]] = {}
        self._neo4j_driver: Any = None

        if not settings.mock_mode and settings.neo4j_uri and settings.neo4j_password:
            try:
                from neo4j import GraphDatabase  # type: ignore

                self._neo4j_driver = GraphDatabase.driver(
                    settings.neo4j_uri,
                    auth=(settings.neo4j_username, settings.neo4j_password),
                )
            except Exception:  # noqa: BLE001
                self._neo4j_driver = None

    @property
    def backend_name(self) -> str:
        return "neo4j" if self._neo4j_driver is not None else "in_memory_property_graph"

    def add_relation(
        self,
        subject: str,
        relation: str,
        obj: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GraphTriple:
        """Insert a directed `(subject)-[relation]->(obj)` edge."""
        triple = GraphTriple(
            subject=subject.strip(),
            relation=relation.strip().upper().replace(" ", "_"),
            obj=obj.strip(),
            metadata=metadata or {},
        )
        if triple not in self._triples:
            self._triples.append(triple)
            self._adj.setdefault(triple.subject.lower(), []).append(triple)
            # Also index reverse lookup handle for undirected discovery
            reverse = GraphTriple(
                subject=triple.obj,
                relation=f"INVERSE_{triple.relation}",
                obj=triple.subject,
                metadata=triple.metadata,
            )
            self._adj.setdefault(triple.obj.lower(), []).append(reverse)

        if self._neo4j_driver is not None:
            try:
                cypher = (
                    "MERGE (s:Entity {name: $sub}) "
                    "MERGE (o:Entity {name: $obj}) "
                    f"MERGE (s)-[r:{triple.relation}]->(o)"
                )
                with self._neo4j_driver.session() as session:
                    session.run(cypher, sub=triple.subject, obj=triple.obj)
            except Exception:  # noqa: BLE001
                pass

        return triple

    def lookup_entity_paths(
        self,
        query: str,
        max_hops: int = 2,
        limit: int = 8,
    ) -> List[Dict[str, str]]:
        """Find entity-relation paths matching tokens in the user query using BFS."""
        q_tokens = set(_tokenize(query))
        seed_entities: List[str] = []
        for entity_key in self._adj:
            entity_tokens = set(_tokenize(entity_key))
            if entity_tokens & q_tokens:
                seed_entities.append(entity_key)

        if not seed_entities:
            return []

        results: List[Dict[str, str]] = []
        seen_edges: set[Tuple[str, str, str]] = set()
        queue: deque[Tuple[str, int]] = deque((e, 0) for e in seed_entities)
        visited: set[str] = set(seed_entities)

        while queue and len(results) < limit:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self._adj.get(current, []):
                sig = (edge.subject.lower(), edge.relation, edge.obj.lower())
                if sig not in seen_edges:
                    seen_edges.add(sig)
                    results.append(
                        {
                            "subject": edge.subject,
                            "relation": edge.relation,
                            "object": edge.obj,
                            "hop": str(depth + 1),
                        }
                    )
                next_key = edge.obj.lower()
                if next_key not in visited:
                    visited.add(next_key)
                    queue.append((next_key, depth + 1))

        return results[:limit]


class HybridRAGAndMemory:
    """Unified Hybrid Retrieval facade combining Qdrant RAG, Memory, and Graph lookups."""

    def __init__(self, settings: Settings, seed_defaults: bool = True) -> None:
        self.settings = settings
        self.vector_store = VectorKnowledgeStore(settings)
        self.memory_layer = MemoryLayer()
        self.graph_store = GraphMemoryStore(settings)
        if seed_defaults:
            self._seed_enterprise_knowledge()

    def _seed_enterprise_knowledge(self) -> None:
        docs = [
            (
                "doc-arch-1",
                "Enterprise Agentic AI Platform routes synchronous requests through FastAPI "
                "/v1/chat/sync and offloads heavy multimodal/RAG tasks via HTTP 202 "
                "/v1/chat/enqueue onto Valkey (Redis-compatible) Python RQ workers.",
                "architecture_overview.md",
            ),
            (
                "doc-arch-2",
                "LangGraph cyclic workflow executes Triage -> RetrieveContext -> "
                "ReasonAndCallMCPTools -> QualityCritic -> Checkpoint with MongoDBSaver "
                "persistence keyed by thread_id and bounded by MAX_GRAPH_STEPS loop guard.",
                "langgraph_orchestration.md",
            ),
            (
                "doc-arch-3",
                "Hybrid Memory combines Qdrant semantic search, Mem0-style ADD/UPDATE/NOOP "
                "factual/episodic memory reconciliation, and Neo4j/Kuzu graph traversal.",
                "memory_architecture.md",
            ),
            (
                "doc-arch-4",
                "Production containers run as non-root appuser on Python 3.12-slim multi-stage "
                "builds deployed to AWS ECS Fargate behind an Application Load Balancer.",
                "deployment_runbook.md",
            ),
        ]
        for doc_id, text, source in docs:
            self.vector_store.upsert_document(text=text, source=source, doc_id=doc_id)

        triples = [
            ("FastAPI_Gateway", "ENQUEUES_TO", "Valkey_RQ_Queue"),
            ("Valkey_RQ_Queue", "CONSUMED_BY", "RQ_Worker"),
            ("RQ_Worker", "EXECUTES", "LangGraph_Workflow"),
            ("LangGraph_Workflow", "CHECKPOINTS_TO", "MongoDB_Saver"),
            ("LangGraph_Workflow", "QUERIES", "Qdrant_VectorDB"),
            ("LangGraph_Workflow", "QUERIES", "Graph_Memory"),
            ("LangGraph_Workflow", "INVOKES", "MCP_Tool_Server"),
            ("LLM_Router", "ROUTES_TO", "OpenAI_Gemini_Ollama"),
        ]
        for s, r, o in triples:
            self.graph_store.add_relation(s, r, o)

    def retrieve(
        self,
        query: str,
        user_id: str = "default-user",
        top_k_docs: int = 3,
        top_k_memories: int = 3,
    ) -> Dict[str, Any]:
        """Execute parallel-friendly hybrid retrieval across Vector, Memory, and Graph stores."""
        documents = self.vector_store.search(query, top_k=top_k_docs)
        memories = self.memory_layer.retrieve(user_id=user_id, query=query, top_k=top_k_memories)
        graph_paths = self.graph_store.lookup_entity_paths(query, max_hops=2, limit=6)
        return {
            "documents": documents,
            "memories": memories,
            "graph_paths": graph_paths,
            "backends": {
                "vector": self.vector_store.backend_name,
                "graph": self.graph_store.backend_name,
            },
        }
