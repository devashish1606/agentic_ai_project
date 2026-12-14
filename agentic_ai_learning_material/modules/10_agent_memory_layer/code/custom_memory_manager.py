"""Pure-Python Short-Term & Long-Term Agent Memory Manager.

A dependency-free, production-patterned reference implementation of:
1. Short-Term Context Window Management:
   - Token-budget counting with per-message framing overhead
   - ``trim_messages`` with system-prompt pinning & atomic tool-call pair preservation
   - Rolling summary buffer with explicit KV-cache prefix preservation awareness
2. Long-Term Persistent Memory Store:
   - Distinct Factual, Episodic, and Semantic memory partitions
   - Reconciliation state machine (``ADD`` / ``UPDATE`` / ``DELETE`` / ``NOOP``)
   - Immutable mutation audit history
   - Pre-filtered vector retrieval with composite scoring:
     ``alpha * cosine_sim + beta * exp(-lambda * age_hours) + gamma * importance``
   - Multi-tenant isolation & GDPR right-to-be-forgotten erasure

Run built-in unit tests:
    python3 custom_memory_manager.py
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import unittest
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence


# ==============================================================================
# 1. SHORT-TERM MEMORY: TOKEN BUDGETING, TRIMMING & ROLLING SUMMARY BUFFER
# ==============================================================================


@dataclass(frozen=True)
class ChatMessage:
    """Represents a single LLM conversation turn or tool interaction."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    tool_calls: tuple[str, ...] = ()
    tool_call_id: str | None = None
    pinned: bool = False


class TokenCounter:
    """Deterministic lightweight token estimator for context-budget math.

    Approximates BPE tokenization (~3.8 chars/token for English prose +
    4 tokens of chat-template framing overhead per message) without requiring
    external tokenizer packages.
    """

    def __init__(self, chars_per_token: float = 3.8, message_overhead: int = 4) -> None:
        self.chars_per_token = chars_per_token
        self.message_overhead = message_overhead

    def count_text(self, text: str) -> int:
        """Estimate token count for raw text."""
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self.chars_per_token))

    def count_message(self, msg: ChatMessage) -> int:
        """Estimate token count for a single message including framing overhead."""
        total = self.message_overhead + self.count_text(msg.role) + self.count_text(msg.content)
        for tc_id in msg.tool_calls:
            total += self.count_text(tc_id) + 2
        if msg.tool_call_id:
            total += self.count_text(msg.tool_call_id) + 2
        return total

    def count_messages(self, messages: Sequence[ChatMessage]) -> int:
        """Estimate total tokens across a sequence of messages (plus 3 reply primer tokens)."""
        return sum(self.count_message(m) for m in messages) + 3


def _group_atomic_units(messages: Sequence[ChatMessage]) -> list[list[ChatMessage]]:
    """Group messages into atomic units that cannot be split during trimming.

    Critical invariant: an ``assistant`` message emitting ``tool_calls`` and its
    subsequent ``tool`` response messages MUST be kept or evicted together.
    Evicting the assistant message while keeping a ``tool`` message causes HTTP
    400 validation errors in OpenAI/Anthropic APIs.
    """
    units: list[list[ChatMessage]] = []
    i = 0
    while i < len(messages):
        current = messages[i]
        if current.role == "assistant" and current.tool_calls:
            expected_ids = set(current.tool_calls)
            unit = [current]
            j = i + 1
            while j < len(messages) and messages[j].role == "tool":
                if messages[j].tool_call_id in expected_ids or not expected_ids:
                    unit.append(messages[j])
                    j += 1
                else:
                    break
            units.append(unit)
            i = j
        else:
            units.append([current])
            i += 1
    return units


def trim_messages(
    messages: Sequence[ChatMessage],
    max_tokens: int,
    counter: TokenCounter | None = None,
    *,
    preserve_system_prefix: bool = True,
) -> list[ChatMessage]:
    """Trim conversation history to fit within ``max_tokens``.

    Preserves:
      1. Leading pinned/system messages (keeping the prompt prefix byte-identical
         to maximize LLM KV-cache prefix reuse).
      2. The most recent atomic message units (so tool-call/tool-response pairs
         are never orphaned).
    """
    counter = counter or TokenCounter()
    if max_tokens <= 3:
        raise ValueError("max_tokens must exceed message framing baseline (> 3).")

    prefix: list[ChatMessage] = []
    body_start = 0
    if preserve_system_prefix:
        while body_start < len(messages) and (
            messages[body_start].role == "system" or messages[body_start].pinned
        ):
            prefix.append(messages[body_start])
            body_start += 1

    prefix_tokens = counter.count_messages(prefix)
    if prefix_tokens > max_tokens:
        raise ValueError(
            f"Pinned system prefix alone ({prefix_tokens} tokens) exceeds max_tokens ({max_tokens})."
        )

    remaining_budget = max_tokens - prefix_tokens
    units = _group_atomic_units(messages[body_start:])

    kept_units_reversed: list[list[ChatMessage]] = []
    used_tokens = 0
    for unit in reversed(units):
        unit_tokens = sum(counter.count_message(m) for m in unit)
        if used_tokens + unit_tokens <= remaining_budget:
            kept_units_reversed.append(unit)
            used_tokens += unit_tokens
        else:
            # Stop at the first unit from the tail that overflows to preserve chronology
            break

    kept_body = [msg for unit in reversed(kept_units_reversed) for msg in unit]
    return prefix + kept_body


class ShortTermMemoryManager:
    """Manages working memory with sliding-window or rolling-summary compaction.

    Supports two KV-cache strategies:
      - ``kv_cache_safe=True``: Keeps the system prefix immutable and places any
        rolling summary *after* the static system prompt (or avoids mutating
        prefix messages until a compaction checkpoint) so provider KV caches
        retain high prefix hit rates.
      - ``kv_cache_safe=False``: Aggressively compacts evicted turns into a
        condensed summary block whenever the budget overflows.
    """

    def __init__(
        self,
        max_tokens: int = 2048,
        summary_trigger_ratio: float = 0.85,
        summarizer: Callable[[Sequence[ChatMessage], str], str] | None = None,
        counter: TokenCounter | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.summary_trigger_ratio = summary_trigger_ratio
        self.counter = counter or TokenCounter()
        self.summarizer = summarizer or self._default_extractive_summarizer
        self.rolling_summary: str = ""
        self._messages: list[ChatMessage] = []

    @staticmethod
    def _default_extractive_summarizer(evicted: Sequence[ChatMessage], prior_summary: str) -> str:
        """Deterministic fallback summarizer (replace with an LLM call in production)."""
        snippets = [
            f"{m.role}: {m.content[:90].strip()}"
            for m in evicted
            if m.role in ("user", "assistant") and m.content.strip()
        ]
        merged = " | ".join(snippets[-6:])
        if prior_summary:
            return f"{prior_summary} -> {merged}"[-500:]
        return merged[-500:]

    def append(self, message: ChatMessage) -> None:
        """Append a message and compact evicted history if budget threshold is exceeded."""
        self._messages.append(message)
        self._compact_if_needed()

    def _compact_if_needed(self) -> None:
        current_tokens = self.counter.count_messages(self.build_context())
        trigger_tokens = int(self.max_tokens * self.summary_trigger_ratio)
        if current_tokens <= trigger_tokens:
            return

        # Keep system prefix + rolling summary slot within max_tokens
        prefix = [m for m in self._messages if m.role == "system" or m.pinned]
        non_prefix = [m for m in self._messages if not (m.role == "system" or m.pinned)]

        summary_reserve = 180
        tail_budget = max(64, self.max_tokens - self.counter.count_messages(prefix) - summary_reserve)
        kept_tail = trim_messages(non_prefix, max_tokens=tail_budget, counter=self.counter, preserve_system_prefix=False)

        evicted_count = len(non_prefix) - len(kept_tail)
        if evicted_count > 0:
            evicted = non_prefix[:evicted_count]
            self.rolling_summary = self.summarizer(evicted, self.rolling_summary)
            self._messages = prefix + kept_tail

    def build_context(self) -> list[ChatMessage]:
        """Assemble final prompt messages: [Immutable System Prefix] + [Rolling Summary] + [Tail]."""
        prefix = [m for m in self._messages if m.role == "system" or m.pinned]
        tail = [m for m in self._messages if not (m.role == "system" or m.pinned)]
        summary_msg = (
            [ChatMessage(role="system", content=f"[Compacted Conversation Summary] {self.rolling_summary}")]
            if self.rolling_summary
            else []
        )
        assembled = prefix + summary_msg + tail
        return trim_messages(assembled, max_tokens=self.max_tokens, counter=self.counter)


# ==============================================================================
# 2. DETERMINISTIC PURE-PYTHON VECTOR EMBEDDER
# ==============================================================================


class HashedNgramEmbedder:
    """Pure-Python dense embedder using signed feature hashing over word & char n-grams.

    Produces L2-normalized vectors in R^dims. While real deployments use dense
    transformer embeddings (e.g. text-embedding-3-small, BGE-M3), this embedder
    requires zero external libraries and yields realistic cosine similarities.
    """

    _TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(self, dims: int = 128) -> None:
        self.dims = dims

    def embed(self, text: str) -> list[float]:
        """Compute an L2-normalized embedding vector for ``text``."""
        vec = [0.0] * self.dims
        tokens = self._TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        features: list[tuple[str, float]] = []
        # Word unigrams (higher weight) + bigrams + character trigrams
        for tok in tokens:
            features.append((f"w1:{tok}", 2.0))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 0.5))
        for i in range(len(tokens) - 1):
            features.append((f"w2:{tokens[i]}_{tokens[i+1]}", 1.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "big")
            idx = raw % self.dims
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


# ==============================================================================
# 3. LONG-TERM MEMORY: FACTUAL / EPISODIC / SEMANTIC + RECONCILIATION
# ==============================================================================


class MemoryType(str, Enum):
    """Cognitive partition for long-term agent memories."""

    FACTUAL = "factual"      # Per-user structured facts & preferences
    EPISODIC = "episodic"    # Timestamped trajectory/event lessons
    SEMANTIC = "semantic"    # Shared canonical domain knowledge


class MemoryAction(str, Enum):
    """Mem0-style reconciliation state transitions."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NOOP = "NOOP"


@dataclass
class MemoryRecord:
    """Single persisted long-term memory entry with vector & metadata."""

    memory_id: str
    content: str
    memory_type: MemoryType
    embedding: list[float]
    user_id: str | None = None
    agent_id: str | None = None
    run_id: str | None = None
    attribute_key: str | None = None  # e.g., "web_framework" for contradiction resolution
    importance: float = 0.5           # Normalized [0.0, 1.0]
    tags: tuple[str, ...] = ()
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    access_count: int = 0
    active: bool = True


@dataclass(frozen=True)
class MemoryAuditEvent:
    """Immutable audit log entry capturing every memory mutation."""

    event_id: str
    memory_id: str
    action: MemoryAction
    previous_content: str | None
    new_content: str | None
    reason: str
    timestamp: float


@dataclass(frozen=True)
class ScoreBreakdown:
    """Transparent composite score decomposition for observability."""

    record: MemoryRecord
    cosine_sim: float
    recency_score: float
    importance_score: float
    total_score: float


@dataclass(frozen=True)
class ReconciliationResult:
    """Outcome of processing a candidate memory through ADD/UPDATE/DELETE/NOOP."""

    action: MemoryAction
    memory_id: str | None
    reason: str


class LongTermMemoryStore:
    """In-process vector + metadata long-term memory engine with reconciliation.

    Implements:
      - Scope isolation (user_id / agent_id / run_id) + shared Semantic tier
      - Deduplication & attribute/semantic contradiction resolution
      - Metadata pre-filtering prior to composite scoring
      - Composite scoring: alpha * cosine_sim + beta * exp(-lambda * age) + gamma * importance
      - GDPR Article 17 per-user erasure
    """

    def __init__(
        self,
        embedder: HashedNgramEmbedder | None = None,
        *,
        dedup_threshold: float = 0.90,
        contradiction_sim_threshold: float = 0.58,
    ) -> None:
        self.embedder = embedder or HashedNgramEmbedder(dims=128)
        self.dedup_threshold = dedup_threshold
        self.contradiction_sim_threshold = contradiction_sim_threshold
        self._records: dict[str, MemoryRecord] = {}
        self._audit_log: list[MemoryAuditEvent] = []

    def _active_in_scope(
        self,
        *,
        user_id: str | None,
        agent_id: str | None,
        memory_type: MemoryType,
    ) -> list[MemoryRecord]:
        """Metadata pre-filter isolating candidate records to the exact tenant scope."""
        candidates: list[MemoryRecord] = []
        for rec in self._records.values():
            if not rec.active or rec.memory_type != memory_type:
                continue
            if memory_type == MemoryType.SEMANTIC:
                # Shared semantic knowledge is global unless explicitly bound to an agent
                if agent_id is not None and rec.agent_id not in (None, agent_id):
                    continue
                candidates.append(rec)
            else:
                if rec.user_id == user_id and rec.agent_id == agent_id:
                    candidates.append(rec)
        return candidates

    def _record_audit(
        self,
        memory_id: str,
        action: MemoryAction,
        previous_content: str | None,
        new_content: str | None,
        reason: str,
        now: float,
    ) -> None:
        self._audit_log.append(
            MemoryAuditEvent(
                event_id=str(uuid.uuid4()),
                memory_id=memory_id,
                action=action,
                previous_content=previous_content,
                new_content=new_content,
                reason=reason,
                timestamp=now,
            )
        )

    @staticmethod
    def _looks_like_retraction(text: str) -> bool:
        lowered = text.lower()
        markers = ("no longer", "stopped using", "delete ", "forget ", "never use", "not allergic anymore")
        return any(m in lowered for m in markers)

    def reconcile_and_store(
        self,
        content: str,
        *,
        memory_type: MemoryType,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
        attribute_key: str | None = None,
        importance: float = 0.5,
        tags: Iterable[str] = (),
        is_retraction: bool = False,
        now: float | None = None,
    ) -> ReconciliationResult:
        """Execute Mem0-style ADD / UPDATE / DELETE / NOOP reconciliation."""
        if memory_type == MemoryType.FACTUAL and not user_id:
            raise ValueError("FACTUAL memories require a non-empty user_id for tenant isolation.")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be normalized within [0.0, 1.0].")

        now_ts = now if now is not None else time.time()
        candidate_vec = self.embedder.embed(content)
        scope_records = self._active_in_scope(
            user_id=user_id,
            agent_id=agent_id,
            memory_type=memory_type,
        )

        # Step 1: Attribute-key exact match (deterministic contradiction resolution)
        attr_match: MemoryRecord | None = None
        if attribute_key:
            for rec in scope_records:
                if rec.attribute_key == attribute_key:
                    attr_match = rec
                    break

        # Step 2: Semantic nearest-neighbor search inside scope
        best_sim = -1.0
        best_rec: MemoryRecord | None = None
        for rec in scope_records:
            sim = cosine_similarity(candidate_vec, rec.embedding)
            if sim > best_sim:
                best_sim = sim
                best_rec = rec

        retract = is_retraction or self._looks_like_retraction(content)
        target = attr_match or (best_rec if best_sim >= self.contradiction_sim_threshold else None)

        # Case A: Retraction / Deletion of an existing fact
        if retract and target is not None:
            prev = target.content
            target.active = False
            target.updated_at = now_ts
            self._record_audit(
                target.memory_id,
                MemoryAction.DELETE,
                prev,
                None,
                reason="Explicit retraction or negation matched existing memory.",
                now=now_ts,
            )
            return ReconciliationResult(
                action=MemoryAction.DELETE,
                memory_id=target.memory_id,
                reason=f"Deleted superseded memory '{prev}'.",
            )

        # Case B: Exact/near-duplicate -> NOOP (refresh access timestamp & importance max)
        if best_rec is not None and best_sim >= self.dedup_threshold and best_rec.content.strip().lower() == content.strip().lower():
            best_rec.importance = max(best_rec.importance, importance)
            best_rec.last_accessed_at = now_ts
            self._record_audit(
                best_rec.memory_id,
                MemoryAction.NOOP,
                best_rec.content,
                best_rec.content,
                reason=f"Duplicate suppressed (cosine={best_sim:.3f}).",
                now=now_ts,
            )
            return ReconciliationResult(
                action=MemoryAction.NOOP,
                memory_id=best_rec.memory_id,
                reason="Duplicate fact suppressed.",
            )

        # Case C: Contradiction / evolution on same attribute_key (or high semantic overlap) -> UPDATE
        if attr_match is not None and attr_match.content != content:
            prev = attr_match.content
            attr_match.content = content
            attr_match.embedding = candidate_vec
            attr_match.importance = max(attr_match.importance, importance)
            attr_match.updated_at = now_ts
            attr_match.last_accessed_at = now_ts
            if tags:
                attr_match.tags = tuple(sorted(set(attr_match.tags) | set(tags)))
            self._record_audit(
                attr_match.memory_id,
                MemoryAction.UPDATE,
                prev,
                content,
                reason=f"Attribute '{attribute_key}' updated.",
                now=now_ts,
            )
            return ReconciliationResult(
                action=MemoryAction.UPDATE,
                memory_id=attr_match.memory_id,
                reason=f"Updated attribute '{attribute_key}'.",
            )

        if best_rec is not None and best_sim >= self.dedup_threshold:
            # Semantically equivalent phrasing -> NOOP
            self._record_audit(
                best_rec.memory_id,
                MemoryAction.NOOP,
                best_rec.content,
                best_rec.content,
                reason=f"Near-duplicate suppressed (cosine={best_sim:.3f}).",
                now=now_ts,
            )
            return ReconciliationResult(
                action=MemoryAction.NOOP,
                memory_id=best_rec.memory_id,
                reason=f"Near-duplicate suppressed (cosine={best_sim:.3f}).",
            )

        # Case D: Novel memory -> ADD
        new_id = str(uuid.uuid4())
        record = MemoryRecord(
            memory_id=new_id,
            content=content,
            memory_type=memory_type,
            embedding=candidate_vec,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            attribute_key=attribute_key,
            importance=importance,
            tags=tuple(sorted(set(tags))),
            created_at=now_ts,
            updated_at=now_ts,
            last_accessed_at=now_ts,
        )
        self._records[new_id] = record
        self._record_audit(
            new_id,
            MemoryAction.ADD,
            None,
            content,
            reason="Novel memory persisted.",
            now=now_ts,
        )
        return ReconciliationResult(
            action=MemoryAction.ADD,
            memory_id=new_id,
            reason="Added new memory.",
        )

    def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        memory_types: Iterable[MemoryType] = (MemoryType.FACTUAL, MemoryType.EPISODIC, MemoryType.SEMANTIC),
        required_tags: Iterable[str] = (),
        include_shared_semantic: bool = True,
        limit: int = 5,
        alpha: float = 0.60,
        beta: float = 0.25,
        gamma: float = 0.15,
        decay_lambda_per_hour: float = 0.01,
        now: float | None = None,
    ) -> list[ScoreBreakdown]:
        """Metadata pre-filtered search with Cosine + Recency + Importance scoring.

        Composite formula:
            score = alpha * cosine_sim + beta * exp(-lambda * age_hours) + gamma * importance
        """
        now_ts = now if now is not None else time.time()
        allowed_types = set(memory_types)
        req_tags = set(required_tags)
        query_vec = self.embedder.embed(query)

        # Stage 1: Metadata Pre-Filtering (Tenant + Partition + Tag isolation)
        filtered: list[MemoryRecord] = []
        for rec in self._records.values():
            if not rec.active or rec.memory_type not in allowed_types:
                continue
            if req_tags and not req_tags.issubset(rec.tags):
                continue

            if rec.memory_type == MemoryType.SEMANTIC:
                if not include_shared_semantic:
                    continue
                if agent_id is not None and rec.agent_id not in (None, agent_id):
                    continue
            else:
                if user_id is not None and rec.user_id != user_id:
                    continue
                if agent_id is not None and rec.agent_id != agent_id:
                    continue
            filtered.append(rec)

        # Stage 2: Composite Vector + Temporal Decay + Importance Scoring
        scored: list[ScoreBreakdown] = []
        for rec in filtered:
            cos_sim = cosine_similarity(query_vec, rec.embedding)
            age_hours = max(0.0, (now_ts - rec.last_accessed_at) / 3600.0)
            recency = math.exp(-decay_lambda_per_hour * age_hours)
            total = (alpha * cos_sim) + (beta * recency) + (gamma * rec.importance)
            scored.append(
                ScoreBreakdown(
                    record=rec,
                    cosine_sim=cos_sim,
                    recency_score=recency,
                    importance_score=rec.importance,
                    total_score=total,
                )
            )

        scored.sort(key=lambda item: item.total_score, reverse=True)
        top_k = scored[:limit]
        for hit in top_k:
            hit.record.last_accessed_at = now_ts
            hit.record.access_count += 1
        return top_k

    def get_history(self, memory_id: str) -> list[MemoryAuditEvent]:
        """Return chronological mutation audit events for a given memory_id."""
        return [ev for ev in self._audit_log if ev.memory_id == memory_id]

    def forget_user(self, user_id: str) -> int:
        """GDPR Article 17 erasure: hard-delete all per-user records & audit entries.

        Shared SEMANTIC records (where user_id is None) remain intact.
        """
        if not user_id:
            raise ValueError("user_id must be non-empty.")
        target_ids = {
            mid for mid, rec in self._records.items() if rec.user_id == user_id
        }
        for mid in target_ids:
            del self._records[mid]
        self._audit_log = [ev for ev in self._audit_log if ev.memory_id not in target_ids]
        return len(target_ids)


# ==============================================================================
# 4. BUILT-IN UNIT TESTS
# ==============================================================================


class TestAgentMemoryManager(unittest.TestCase):
    """Comprehensive verification suite for Short-Term & Long-Term Memory."""

    def test_trim_messages_preserves_system_and_atomic_tool_pairs(self) -> None:
        counter = TokenCounter()
        sys_msg = ChatMessage(role="system", content="You are a careful systems architect.", pinned=True)
        old_user = ChatMessage(role="user", content="Old turn 1 " * 20)
        old_assistant = ChatMessage(role="assistant", content="Old reply 1 " * 20)
        # Tool call pair that would be orphaned if trimmed naively
        call_msg = ChatMessage(
            role="assistant",
            content="Let me look up Qdrant status.",
            tool_calls=("tc_1",),
        )
        tool_resp = ChatMessage(
            role="tool",
            content='{"status": "healthy", "vectors": 4200}',
            tool_call_id="tc_1",
        )
        latest_user = ChatMessage(role="user", content="Summarize the cluster health.")

        convo = [sys_msg, old_user, old_assistant, call_msg, tool_resp, latest_user]
        budget = (
            counter.count_messages([sys_msg, call_msg, tool_resp, latest_user]) + 5
        )
        trimmed = trim_messages(convo, max_tokens=budget, counter=counter)

        self.assertEqual(trimmed[0], sys_msg)
        self.assertLessEqual(counter.count_messages(trimmed), budget)
        # Ensure call_msg and tool_resp stay paired together
        roles = [m.role for m in trimmed]
        self.assertEqual(roles, ["system", "assistant", "tool", "user"])

        # Tighter budget that forces evicting the tool pair must evict BOTH call and response
        tight_budget = counter.count_messages([sys_msg, latest_user]) + 5
        tight_trimmed = trim_messages(convo, max_tokens=tight_budget, counter=counter)
        self.assertEqual([m.role for m in tight_trimmed], ["system", "user"])

    def test_rolling_summary_buffer_compaction(self) -> None:
        mgr = ShortTermMemoryManager(max_tokens=160, summary_trigger_ratio=0.75)
        mgr.append(ChatMessage(role="system", content="System policy.", pinned=True))
        for i in range(6):
            mgr.append(ChatMessage(role="user", content=f"Question number {i} about Kubernetes pod scheduling."))
            mgr.append(ChatMessage(role="assistant", content=f"Answer number {i} explaining taints and tolerations."))

        ctx = mgr.build_context()
        self.assertTrue(mgr.rolling_summary != "")
        self.assertLessEqual(mgr.counter.count_messages(ctx), 160)
        self.assertEqual(ctx[0].content, "System policy.")
        self.assertIn("[Compacted Conversation Summary]", ctx[1].content)

    def test_reconciliation_add_noop_update_delete_and_audit(self) -> None:
        store = LongTermMemoryStore()
        t0 = 1_700_000_000.0

        # 1. ADD
        res_add = store.reconcile_and_store(
            "User builds backend APIs in Python with Flask.",
            memory_type=MemoryType.FACTUAL,
            user_id="u_1",
            attribute_key="web_framework",
            importance=0.8,
            now=t0,
        )
        self.assertEqual(res_add.action, MemoryAction.ADD)
        mid = res_add.memory_id
        assert mid is not None

        # 2. NOOP (exact duplicate suppressed)
        res_noop = store.reconcile_and_store(
            "User builds backend APIs in Python with Flask.",
            memory_type=MemoryType.FACTUAL,
            user_id="u_1",
            attribute_key="web_framework",
            importance=0.8,
            now=t0 + 10,
        )
        self.assertEqual(res_noop.action, MemoryAction.NOOP)

        # 3. UPDATE (contradicting attribute evolution: Flask -> FastAPI)
        res_upd = store.reconcile_and_store(
            "User migrated to FastAPI for all Python backend APIs.",
            memory_type=MemoryType.FACTUAL,
            user_id="u_1",
            attribute_key="web_framework",
            importance=0.9,
            now=t0 + 60,
        )
        self.assertEqual(res_upd.action, MemoryAction.UPDATE)
        self.assertEqual(res_upd.memory_id, mid)

        # 4. DELETE (explicit retraction)
        res_del = store.reconcile_and_store(
            "User no longer uses FastAPI.",
            memory_type=MemoryType.FACTUAL,
            user_id="u_1",
            attribute_key="web_framework",
            is_retraction=True,
            now=t0 + 120,
        )
        self.assertEqual(res_del.action, MemoryAction.DELETE)

        history = store.get_history(mid)
        self.assertEqual(
            [e.action for e in history],
            [MemoryAction.ADD, MemoryAction.NOOP, MemoryAction.UPDATE, MemoryAction.DELETE],
        )

        # Retracted memory must not appear in search results
        hits = store.search("Python backend API framework", user_id="u_1", now=t0 + 130)
        self.assertEqual(len(hits), 0)

    def test_composite_scoring_recency_and_importance(self) -> None:
        store = LongTermMemoryStore()
        base_t = 1_700_000_000.0

        # Old low-importance memory vs recent high-importance memory on same topic
        store.reconcile_and_store(
            "Deployment runbook notes for Qdrant backups.",
            memory_type=MemoryType.EPISODIC,
            user_id="u_ops",
            importance=0.2,
            now=base_t,
        )
        store.reconcile_and_store(
            "Critical incident runbook for Qdrant snapshots and backups.",
            memory_type=MemoryType.EPISODIC,
            user_id="u_ops",
            importance=0.95,
            now=base_t + (72 * 3600),  # 72 hours newer
        )

        hits = store.search(
            "Qdrant backups runbook",
            user_id="u_ops",
            alpha=0.50,
            beta=0.30,
            gamma=0.20,
            decay_lambda_per_hour=0.05,
            now=base_t + (72 * 3600),
        )
        self.assertEqual(len(hits), 2)
        self.assertIn("Critical incident", hits[0].record.content)
        self.assertGreater(hits[0].total_score, hits[1].total_score)

    def test_tenant_isolation_shared_semantic_and_gdpr_erasure(self) -> None:
        store = LongTermMemoryStore()
        now = 1_700_000_000.0

        store.reconcile_and_store(
            "Alice prefers dark mode and metric units.",
            memory_type=MemoryType.FACTUAL,
            user_id="alice",
            tags=("preferences",),
            now=now,
        )
        store.reconcile_and_store(
            "Bob prefers light mode and imperial units.",
            memory_type=MemoryType.FACTUAL,
            user_id="bob",
            tags=("preferences",),
            now=now,
        )
        store.reconcile_and_store(
            "HNSW (Hierarchical Navigable Small World) is an approximate nearest-neighbor graph index.",
            memory_type=MemoryType.SEMANTIC,
            importance=0.9,
            tags=("vector_db",),
            now=now,
        )

        # Alice sees only Alice's factual memories + shared semantic knowledge
        alice_hits = store.search("dark mode HNSW index", user_id="alice", now=now + 5)
        alice_texts = [h.record.content for h in alice_hits]
        self.assertTrue(any("Alice" in t for t in alice_texts))
        self.assertTrue(any("HNSW" in t for t in alice_texts))
        self.assertFalse(any("Bob" in t for t in alice_texts))

        # GDPR Article 17 erasure deletes Alice's facts but preserves Bob & shared Semantic
        deleted_count = store.forget_user("alice")
        self.assertEqual(deleted_count, 1)

        post_erase_alice = store.search(
            "dark mode",
            user_id="alice",
            include_shared_semantic=False,
            now=now + 10,
        )
        self.assertEqual(len(post_erase_alice), 0)

        bob_hits = store.search("light mode HNSW", user_id="bob", now=now + 10)
        self.assertEqual(len(bob_hits), 2)


if __name__ == "__main__":
    print("Running Module 10 Custom Agent Memory Manager Unit Tests...\n")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAgentMemoryManager)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
