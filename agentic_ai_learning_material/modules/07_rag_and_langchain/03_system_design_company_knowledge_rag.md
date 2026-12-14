# 03. System Design: Enterprise Company Knowledge RAG

Moving from a laptop script over 10 PDFs to a **10,000-employee company knowledge assistant** changes everything. Documents change every minute across Slack, Notion, Confluence, Google Drive, and SharePoint; an intern must never retrieve a board compensation memo; PII must never leak into embeddings or traces; and every prompt change must be gated by quantitative quality metrics.

This lesson walks through the complete **System Design** of an enterprise Company Knowledge RAG platform, from beginner mental models to principal-level distributed architecture.

---

## 1. Requirements & Scale Estimation

### Beginner Intuition
Before drawing boxes and arrows, a senior architect asks: *"Who is using this, how fast must it feel, how fresh must the data be, and what is the worst thing that could go wrong?"*
For company knowledge, the worst failure is **not** slow latency — it is **leaking confidential HR/M&A data to unauthorized employees**, followed closely by **confident hallucinations about outdated policies**.

### Intermediate Mechanics: Functional & Non-Functional Requirements

| Category | Requirement / Target SLO |
|---|---|
| **Data Sources** | Slack channels/threads, Notion pages, Confluence spaces, Google Drive (Docs/PDFs), GitHub Markdown runbooks |
| **Freshness SLA (CDC)** | Slack & Confluence updates searchable within `< 5 minutes`; permission revocations enforced within `< 60 seconds` |
| **Query Latency SLO** | Retrieval + Rerank `< 250ms` (p95); Time-To-First-Token (TTFT) `< 800ms` (p95) |
| **Security / RBAC** | Zero cross-tenant or unauthorized chunk leakage; strict source-system ACL parity |
| **Scale Baseline** | `2,000,000` source documents $\rightarrow$ `~20,000,000` chunks (`1536`-dim `float32` + sparse vectors) |
| **Traffic Profile** | `100 QPS` peak internal queries, `500 writes/sec` during backfill/CDC bursts |

### Very Advanced / Production Internals: Back-of-the-Envelope Capacity Math

Let's size Qdrant RAM & Storage for $N = 20{,}000{,}000$ chunks at $d = 1536$:
- **Raw `float32` vectors:** $2 \times 10^7 \times 1536 \times 4\text{ B} = 122.88\text{ GB}$
- **HNSW graph overhead (`m=16`, ~`128 B/vector`):** $2 \times 10^7 \times 128\text{ B} = 2.56\text{ GB}$
- **Payloads + Inverted Indexes (`~1 KB/chunk`):** $\approx 20\text{ GB}$
- **With Int8 Scalar Quantization (`sq` in Qdrant):** Raw vectors in RAM compress $4\times$ from $122.88\text{ GB} \rightarrow \mathbf{30.72\text{ GB}}$ while keeping `float32` vectors on NVMe `mmap` for top-candidate rescoring (`~99%` recall!).
- **Cluster Sizing:** 3 Qdrant shards across 3 nodes (`64 GB RAM` each, `replication_factor=2` for HA) comfortably holds 20M vectors in quantized RAM with high availability.

---

## 2. Full Enterprise Architecture

### Beginner Intuition
Think of the system as **two completely separate factories** meeting at the vector database:
1. **The Ingestion Factory (Back-office):** Watches Slack, Notion, Confluence, and Google Drive for changes, scrubs sensitive personal info (SSNs, API keys), chops text cleanly, attaches "who is allowed to read this" tags, and files vectors into Qdrant.
2. **The Query Factory (Front-office):** Verifies the employee's identity, checks if an identical authorized question was recently answered (Semantic Cache), runs hybrid search + ACL filters in Qdrant, reranks the best evidence, asks the LLM for a cited answer, and logs quality telemetry.

### Intermediate & Very Advanced Architecture Diagram

```mermaid
flowchart TB
    subgraph SRC["Enterprise Connectors (Sources)"]
        SL["Slack Events API"]
        NO["Notion Webhooks / API"]
        CF["Confluence REST / CQL"]
        GD["Google Drive Changes API"]
        PDF["S3 / SharePoint PDFs"]
    end

    subgraph ING["Async Ingestion & CDC Pipeline"]
        BUS["Kafka / Redis Streams (CDC Events)"]
        PII["Parser + OCR + PII Redactor (Presidio)"]
        CHK["Structural Chunker + Content Hasher"]
        EMB["Batched Embedding Worker (Dense + SPLADE/BM25)"]
        DOC[("DocStore: Postgres / S3 (Parent Chunks & Manifest)")]
    end

    subgraph VDB["Vector & Cache Layer"]
        QD[("Qdrant Cluster (Sharded, Payload Indexes, HNSW + SQ)")]
        CACHE[("Redis Semantic Cache (ACL-Keyed)")]
    end

    subgraph QRY["Online Query & Security Gateway"]
        AUTH["OIDC / JWT -> Identity & Group Expander"]
        API["FastAPI RAG Orchestrator"]
        RET["Hybrid Search + ACL Pre-Filter + Cross-Encoder Rerank"]
        LLM["LLM Gateway (Guardrails + Citations)"]
        OBS["OpenTelemetry + RAGAS Offline Eval"]
    end

    SL & NO & CF & GD & PDF --> BUS
    BUS --> PII --> CHK --> EMB
    CHK --> DOC
    EMB --> QD

    AUTH --> API
    API --> CACHE
    CACHE -- Miss --> RET
    QD --> RET
    DOC --> RET
    RET --> LLM
    API --> OBS
```

---

## 3. Incremental CDC Sync & Tombstone Deletes

### Beginner Intuition
If your company has 2 million documents, you **cannot** re-download and re-embed all 2 million documents every night (that would cost thousands of dollars in embedding API calls and take hours). Instead, you only process **what changed since 5 minutes ago** — new docs, edited docs, and deleted docs.

### Intermediate Mechanics: Connector Sync Patterns

| Source System | Change Detection Mechanism | Subtle Engineering Gotcha |
|---|---|---|
| **Slack** | Real-time Events API (`message`, `message_deleted`, `channel_archive`) | Thread replies arrive out of order; group messages by `thread_ts` window before embedding! |
| **Confluence / Notion** | `last_edited_time` cursor polling + Webhooks | Moving a page to a private space changes **ACLs without changing text** (`page.updated_at` might not fire!). |
| **Google Drive** | `changes.list(pageToken=saved_token)` | Shared-drive permission inheritance changes require syncing a separate `permissions` feed. |
| **PDF / S3 Buckets** | S3 Event Notifications (`ObjectCreated`, `ObjectRemoved`) + `ETag` | Multipart uploads change `ETag` format; always compare SHA-256 of normalized text. |

### Very Advanced / Production Internals: Manifest Diffing & Tombstone Deletes

```mermaid
sequenceDiagram
    participant CDC as CDC Connector
    participant MAN as Manifest DB (Postgres)
    participant QDR as Qdrant Vector DB

    Note over CDC,QDR: Case 1: Document Updated
    CDC->>MAN: Lookup doc_id="conf_9821" (old_sha256, old_version=4)
    alt sha256 unchanged & acl unchanged
        CDC-->>CDC: Skip (0 embedding cost)
    else text modified
        CDC->>QDR: Upsert new chunks with ingest_version=5
        CDC->>QDR: Delete points WHERE doc_id="conf_9821" AND ingest_version < 5
        CDC->>MAN: Commit new_sha256, version=5
    end

    Note over CDC,QDR: Case 2: Document Deleted / Archived
    CDC->>MAN: Mark doc_id="conf_9821" status=TOMBSTONED, deleted_at=now()
    CDC->>QDR: Delete points WHERE metadata.doc_id="conf_9821"
```

**Why Tombstone Records Matter:**
Never simply `DELETE FROM manifest WHERE doc_id = X`. Keep a **soft-delete tombstone** (`status = 'TOMBSTONED'`, `deleted_at`) for 30 days because:
1. Out-of-order Kafka/webhook retries from an earlier edit event might arrive *after* the delete event — checking the tombstone prevents **zombie resurrection** of a deleted confidential document!
2. If an ingestion worker crashes mid-delete, a periodic **reconciliation sweeper** replays pending tombstones against Qdrant until confirmed deleted.

---

## 4. Document-Level ACL / RBAC Pre-Filtering in Vector DB

### Beginner Intuition
Suppose Alice is in `["engineering", "oncall"]` and Bob is in `["sales"]`. Every chunk stored in Qdrant carries an `allowed_principals` list (e.g., `["group:engineering", "group:security"]`). When Alice asks a question, Qdrant **only considers chunks whose `allowed_principals` overlaps with Alice's groups**.

### Intermediate Mechanics: Identity Propagation & Filter Construction

```python
from qdrant_client.http import models

def build_acl_filter(
    user_id: str,
    user_groups: list[str],
    tenant_id: str,
    department: str | None = None,
) -> models.Filter:
    """
    Construct a strict RBAC pre-filter for Qdrant.
    Every returned chunk MUST belong to `tenant_id` AND share at least one
    principal (user_id, group, or 'public') with the caller.
    """
    principals = [f"user:{user_id}", "public", *[f"group:{g}" for g in user_groups]]

    must_conditions: list[models.Condition] = [
        models.FieldCondition(
            key="metadata.tenant_id",
            match=models.MatchValue(value=tenant_id),
        ),
        models.FieldCondition(
            key="metadata.allowed_principals",
            match=models.MatchAny(any=principals),
        ),
    ]

    if department:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.department",
                match=models.MatchValue(value=department),
            )
        )

    return models.Filter(must=must_conditions)
```

### Very Advanced / Production Internals: ACL Pitfalls at Scale

1. **Deny Lists Override Allow Lists (`must_not`):** In Google Drive / SharePoint, a user can be in `group:all-employees` (allowed) *and* explicitly denied or excluded from a restricted sub-folder. Support a `denied_principals` payload array evaluated with Qdrant `must_not=[FieldCondition(key="metadata.denied_principals", match=MatchAny(any=principals))]`.
2. **Permission Update Latency (`< 60s` SLA):** When an engineer leaves the `security` team or a Notion page becomes private, **do not re-embed the document!** Call `qdrant_client.set_payload(collection_name=..., payload={"metadata.allowed_principals": new_list}, points=FilterSelector(filter=...))`. Qdrant updates the payload + inverted index in milliseconds without touching a single vector!
3. **Group Explosion & Indirection:** If a user belongs to 400 nested Active Directory groups, passing 400 values in `MatchAny` slows bitmask union. Resolve transitive groups in an IdP cache (Okta/Redis) to canonical team IDs, and for ultra-complex ReBAC (Google Zanzibar / SpiceDB), keep coarse tenant/visibility filters in Qdrant (`public` vs `restricted`) and verify fine-grained ACLs on top-100 candidates via SpiceDB in `< 5ms` before reranking.

> [!CAUTION]
> **Never Post-Filter ACLs in the Application Layer:** If you fetch top-10 from Qdrant *without* the ACL filter and then drop unauthorized chunks in Python, two bad things happen: (1) authorized users get `0` results because confidential docs hogged all 10 slots, and (2) **timing / count side-channels** reveal the existence of restricted documents. Always **pre-filter inside Qdrant** using indexed payload fields.

---

## 5. Semantic Caching (with ACL Isolation)

### Beginner Intuition
In any company, 30–40% of questions are variations of the exact same queries: *"How do I set up the VPN?"*, *"What is our parental leave policy?"*, *"When is code freeze?"*.
A **Semantic Cache** stores `(query_embedding, cached_answer, citations)`. If a new user asks *"VPN setup guide please?"*, its cosine similarity to *"How do I set up the VPN?"* is `0.97` ($\ge \tau = 0.95$), so we return the cached answer in **15ms at $0 LLM cost**!

### Intermediate & Very Advanced Mechanics: Cache Poisoning & Invalidation

```mermaid
flowchart LR
    Q["Query + User Principals"] --> EMB["Embed Query (15ms)"]
    EMB --> SC{"Semantic Cache Lookup (Partitioned by ACL Hash / Public Scope, sim >= 0.95)"}
    SC -- "Hit & Doc Versions Valid" --> HIT["Return Cached Answer + Citations (~20ms, $0 LLM)"]
    SC -- "Miss / Stale / Different ACL" --> RAG["Full RAG Pipeline -> Store in Cache with source_doc_ids + ttl"]
```

**Three Fatal Semantic Cache Bugs (and How Seniors Prevent Them):**
1. **Cross-Permission Cache Leakage (CRITICAL SECURITY BUG):**
   - *Bug:* CFO asks *"What is our Q4 layoff plan?"* $\rightarrow$ cached under query vector. Later, an intern asks *"What is our Q4 layoff plan?"* $\rightarrow$ cache hits at `0.99` and **leaks the CFO's secret answer to the intern**, bypassing Qdrant ACLs!
   - *Fix:* **Never** cache globally across unrestricted permissions! Partition cache lookups by `acl_scope_hash = sha256(sorted(principals))` (or only enable semantic caching for `scope = "public"` company-wide policies, bypassing cache for private/restricted queries).
2. **Negation & Parameter Sensitivity at $\tau = 0.90$:**
   - *"How to **enable** MFA?"* vs *"How to **disable** MFA?"* often have cosine similarity `~0.92`!
   - *Fix:* Set strict threshold $\tau \ge 0.95\text{–}0.97$, OR run a tiny cross-encoder / lexical polarity check (`enable` vs `disable`, `2024` vs `2025`) before accepting a cache hit.
3. **Stale Cache After Document Edit:**
   - *Fix:* Store `cited_doc_versions: {"doc_12": 5}` alongside the cached entry (or maintain a Redis inverted set `doc_cache_keys:doc_12 -> {cache_key_1, ...}`). Whenever CDC updates or tombstones `doc_12`, immediately `DEL` all dependent cache keys!

---

## 6. RAGAS Evaluation Metrics

### Beginner Intuition
How do you know if changing `chunk_size` from `800` to `400` or swapping `text-embedding-3-small` for `bge-large` actually improved your RAG system — instead of just "feeling better" on 3 test questions?
**RAGAS (Retrieval Augmented Generation Assessment)** gives you 4 automated, reference-grade metrics separating **Retrieval quality** from **Generation quality**.

### Intermediate & Very Advanced Mechanics: The Four Core Metrics

```mermaid
flowchart TB
    Q["Question (Q)"]
    C["Retrieved Contexts (C)"]
    A["Generated Answer (A)"]
    GT["Ground Truth Answer (GT)"]

    A & C -->|"Faithfulness (No Hallucination)"| F["F = Supported Claims / Total Claims"]
    Q & A -->|"Answer Relevance (On-Topic)"| AR["AR = Mean cos(Q, Q_generated_i)"]
    Q & C & GT -->|"Context Precision (Signal-to-Noise Rank)"| CP["CP = Weighted Precision@k"]
    C & GT -->|"Context Recall (Retrieval Completeness)"| CR["CR = Attributed GT Claims / Total GT Claims"]
```

1. **Faithfulness (Generation Groundedness) — $[0, 1]$:**
   Decomposes generated answer $A$ into atomic factual claims $\{c_1, \dots, c_m\}$ and uses an NLI/LLM judge to verify whether each claim is logically entailed by retrieved contexts $C$:
   $$\text{Faithfulness} = \frac{|\{c_i \in A : C \models c_i\}|}{|A|}$$
   *Low Faithfulness?* Your LLM is hallucinating outside the retrieved context $\rightarrow$ tighten system prompt, lower temperature to `0.0`, add NLI refusal guardrail.

2. **Answer Relevance — $[0, 1]$:**
   Prompts an LLM to reverse-engineer $N$ synthetic questions $\{q'_1, \dots, q'_N\}$ from the generated answer $A$, embeds them, and computes average cosine similarity to the original user question $q$:
   $$\text{Answer Relevance} = \frac{1}{N} \sum_{i=1}^{N} \text{sim}_{\cos}\big(E(q), E(q'_i)\big)$$
   *Low Answer Relevance?* Answer is incomplete, evasive, or rambling off-topic.

3. **Context Precision — $[0, 1]$:**
   Measures whether *relevant* chunks appear at the **top ranks** ($1, 2, \dots$) rather than buried at rank 9 below noise:
   $$\text{Context Precision@}K = \frac{\sum_{k=1}^{K} \left(\text{Precision@}k \times v_k\right)}{\text{Total relevant items in top } K}$$
   where $v_k \in \{0, 1\}$ indicates if chunk $k$ is useful for answering $q$ (evaluated against ground truth).
   *Low Context Precision?* Your retriever pulls noisy chunks at top ranks $\rightarrow$ add a **Cross-Encoder reranker** or **Hybrid Search + RRF**.

4. **Context Recall — $[0, 1]$:**
   Decomposes the human-labeled **Ground Truth answer** $GT$ into atomic statements and measures what fraction can be attributed to retrieved context $C$:
   $$\text{Context Recall} = \frac{|\{s_i \in GT : C \models s_i\}|}{|GT|}$$
   *Low Context Recall?* The right information never made it into top-$k$ $\rightarrow$ increase $k$, fix PDF extraction/chunking, enable HyDE/Multi-Query, or add BM25 sparse search.

> [!IMPORTANT]
> **CI/CD Golden Dataset Gate:** Curate a versioned golden set of `100–300` `(question, ground_truth, required_doc_ids)` triples covering single-hop, multi-hop, negative/unanswerable queries, and RBAC boundary tests. Run RAGAS on every PR touching prompts, chunkers, or embedding models, and block merges if `Faithfulness < 0.90` or `Context Recall < 0.85`.

---

## 7. Observability, Tracing & PII Redaction

### Beginner Intuition
When an employee complains *"The bot gave me a weird answer yesterday"*, you need an X-ray view into every millisecond of that request: *Which query rewrite ran? What ACL filter was applied? Which 5 chunks came back with what scores? How long did Qdrant vs. OpenAI take?* — **without** accidentally saving employees' Social Security Numbers or passwords into your observability logs!

### Intermediate & Very Advanced Mechanics

#### A. OpenTelemetry Span Hierarchy for RAG
Instrument every request with a single `trace_id` spanning:
1. `rag.auth_expand` (`~8ms`) — OIDC verify + group lookup
2. `rag.cache_lookup` (`~12ms`) — Semantic cache check
3. `rag.embed_query` (`~35ms`) — Query embedding RTT
4. `rag.qdrant_search` (`~18ms`) — Hybrid search + ACL filter (`hits`, `top_score`)
5. `rag.rerank` (`~75ms`) — Cross-encoder scoring (`pre_rerank_ids` vs `post_rerank_ids`)
6. `rag.llm_generate` (`~650ms`) — TTFT, total tokens, finish reason, citation validity check

#### B. PII Redaction Before Embedding & Logging
Never wait until output to think about PII. Sensitive fields (credit cards, SSNs, bearer tokens `sk-...`, private keys `-----BEGIN RSA`) embedded in Slack messages or PDFs must be scrubbed **during ingestion** (before calling external embedding APIs!) and **before logging prompts** to LangSmith/Datadog:

```mermaid
flowchart LR
    RAW["Raw Slack / PDF Text"] --> DET["1. Regex Secret Scanner (API keys, JWTs, SSNs)"]
    DET --> NER["2. NER PII Redactor (Microsoft Presidio: PERSON, PHONE, IBAN)"]
    NER --> MASK["Replace with Typed Placeholders: <SECRET_REDACTED>, <EMAIL_1>"]
    MASK --> EMB["Safe to Embed & Index in Qdrant"]
```

- **Ingestion Redaction:** Strip secrets (`AWS_SECRET`, `sk-...`, private keys) irreversibly (`[REDACTED_SECRET]`) before embedding so an employee asking *"Give me an example API key from Slack"* can never retrieve a live credential!
- **Observability Log Scrubbing:** Hash `user_id` (`sha256(user_id + salt)`) and redact PII from query/response telemetry spans in compliance with GDPR/SOC2 Type II retention policies.

---

## ✅ Enterprise Design Review Checklist

- [ ] **CDC & Tombstones:** Do updates use versioned blue/green chunk replacement and preserve deletion tombstones to prevent zombie resurrection?
- [ ] **Zero-Trust RBAC:** Are ACL filters enforced *inside Qdrant* via indexed `metadata.allowed_principals` + `denied_principals` rather than post-filtered in Python?
- [ ] **Fast Permission Sync:** Are ACL changes applied via Qdrant `set_payload` without re-embedding vectors?
- [ ] **Safe Semantic Cache:** Is the semantic cache partitioned by `acl_scope_hash` and invalidated via `cited_doc_versions` on document mutations?
- [ ] **Continuous Quality & Safety:** Are RAGAS metrics (`Faithfulness`, `Context Recall`) gated in CI, and are secrets/PII scrubbed prior to external embedding API calls?
