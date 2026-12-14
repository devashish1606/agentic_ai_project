# 01. RAG Architecture & Internals

This lesson takes you from first principles — *why* Retrieval-Augmented Generation (RAG) exists even in an era of million-token context windows — all the way down to HNSW graph traversal, IVF-PQ quantization math, Reciprocal Rank Fusion (RRF), and Qdrant's Rust storage engine.

---

## 1. Intro to RAG & LangChain – Section Overview

### Beginner Intuition
Think of an LLM like a brilliant, well-read consultant who took a closed-book exam six months ago. They know grammar, reasoning, coding patterns, and world history, **but**:
- They have never seen your company's internal Slack threads, Notion runbooks, or yesterday's billing incident.
- If you ask them a question about your private policies, they may either refuse or confidently invent a plausible-sounding fake policy (**hallucination**).

**Retrieval-Augmented Generation (RAG)** turns that closed-book exam into an **open-book exam**. Before the LLM generates a single token, a fast search engine fetches the exact pages of relevant evidence from your private knowledge base and hands them to the model inside its prompt.

**Where does LangChain fit in?**
RAG is not one API call — it is an orchestration graph connecting PDF/Markdown parsers, text splitters, embedding models, vector databases, metadata filters, rerankers, and LLM prompt templates. **LangChain** (`langchain-core`, `langchain-qdrant`, `langchain-openai`) provides standardized interfaces (`Document`, `Embeddings`, `VectorStore`, `Retriever`, and the `Runnable` expression language LCEL) so you can compose and swap components cleanly without rewriting glue code.

### Intermediate Mechanics
At runtime, every RAG system splits into two decoupled pipelines:

```mermaid
flowchart LR
    subgraph IDX["Offline / Async Indexing Pipeline"]
        direction LR
        S["Raw Sources (PDF, MD, Slack)"] --> EX["Extract & Normalize"]
        EX --> CH["Chunk + Enrich Metadata"]
        CH --> EM["Batch Embedder"]
        EM --> DB[("Vector DB (Qdrant)")]
    end

    subgraph RET["Online Retrieval & Generation Pipeline"]
        direction LR
        Q["User Query + Identity"] --> QE["Query Transform / Embed"]
        QE --> SR["Hybrid Search + ACL Filter"]
        DB --> SR
        SR --> RR["Cross-Encoder Reranker"]
        RR --> PR["Grounded Prompt Builder"]
        PR --> LLM["LLM Generator"]
        LLM --> ANS["Cited Answer"]
    end
```

1. **Indexing Pipeline (Write Path):** Runs asynchronously whenever documents are created or updated. Turns unstructured bytes into fixed-dimension dense vectors (plus optional sparse lexical vectors) and structured JSON payloads.
2. **Retrieval & Generation Pipeline (Read Path):** Runs on the critical latency path (target: `< 300ms` for retrieval before LLM time-to-first-token). Converts a user query + security identity into top-$k$ verified chunks and grounds the LLM response.

### Very Advanced / Production Internals
In production AI engineering, **RAG is an Information Retrieval (IR) + Distributed Systems problem disguised as an LLM problem**. Roughly 80% of "LLM hallucination" bugs in RAG apps are actually:
- **Extraction bugs** (garbled PDF tables or missed OCR),
- **Chunking bugs** (splitting a clause from its negation),
- **Indexing drift** (stale vectors left behind after document edits), or
- **Retrieval blind spots** (pure dense embeddings failing on exact SKUs, error codes, or acronyms).

> [!IMPORTANT]
> **Mental Shift:** Never treat a vector database as a magical semantic oracle. Treat it as a high-dimensional approximate nearest-neighbor index that must be paired with lexical matching, strict metadata filtering, deterministic ID management, and empirical IR metrics (Recall@k, MRR, NDCG).

---

## 2. Defining the Core Problem in RAG Systems

### Beginner Intuition
Why not just either:
1. **Fine-tune** the LLM on every company document?
2. **Paste the entire company Google Drive** into a 1-million-token prompt?

Both intuitive ideas break down rapidly in real organizations. Let's inspect why.

### Intermediate Mechanics: The Five Core Forces

#### A. Parametric vs. Non-Parametric Knowledge
- **Parametric knowledge** lives inside the neural network weights ($W_Q, W_K, W_V, W_{MLP}$) learned during pre-training and fine-tuning. Updating it requires gradient steps (hours/days of GPU compute), cannot be selectively deleted (GDPR "right to be forgotten" is notoriously hard in weights), and provides **zero citation provenance**.
- **Non-parametric knowledge** lives outside the model in an external index (Qdrant, Elasticsearch, Neo4j). It can be updated in milliseconds, audited row-by-row, cited with exact document IDs, and deleted atomically.

#### B. Hallucinations & Epistemic Unreliability
When an autoregressive Transformer predicts $P(x_t \mid x_{<t})$, its objective is fluent continuation, not truth verification. Without retrieved ground-truth tokens in $x_{<t}$, the model interpolates over compressed statistical associations — inventing API flags, legal thresholds, or medical dosages with identical log-probability confidence.

#### C. Stale Data & High Mutation Velocity
Enterprise knowledge changes constantly: pricing tiers, incident status pages, Kubernetes manifests, HR leave balances. Fine-tuned weights are stale the moment training starts.

#### D. Enterprise RBAC (Role-Based Access Control)
An intern asking *"What was the Q4 executive compensation adjustment?"* must **never** see CFO board-deck chunks — even if those chunks are semantically the #1 match. You **cannot** enforce per-user ACLs reliably inside shared model weights without training a separate model per permission group (combinatorially impossible: $2^N$ permission combinations).

#### E. Long-Context Cost, Latency & "Lost in the Middle"
Even with 128K–2M token context windows, stuffing 500 pages into every query fails on three dimensions:
1. **Cost:** Sending 200,000 input tokens per query vs. 2,500 retrieved tokens increases API spend by **80×**.
2. **Prefill Latency & KV-Cache Pressure:** Attention prefill scales super-linearly with sequence length.
3. **Attention Decay ("Lost in the Middle"):** Liu et al. (2023) demonstrated that LLMs exhibit a **U-shaped accuracy curve**: they attend strongly to tokens at the *very beginning* (primacy bias) and *very end* (recency bias) of the prompt, while accuracy drops sharply when the needle sits in the middle of a massive context.

```text
Retrieval Accuracy (%)
100% | *                                                     *
 85% |   *                                                 *
 70% |     *                                             *
 55% |       * *                                     * *
 45% |           * * * *                     * * * *
 35% |                   * * * * * * * * * *
     +--------------------------------------------------------->
      Position 1         Middle of Context          Position N
      (Primacy)        ("Lost in the Middle")       (Recency)
```

### Very Advanced / Production Internals: Long-Context Complexity Math

Consider stuffing $T = 128{,}000$ tokens into a 70B-parameter Llama-3-style Transformer (with $L = 80$ layers, $H_{kv} = 8$ GQA KV heads, $d_h = 128$, `bf16` = 2 bytes):

1. **Prefill Compute (FLOPs):** Self-attention computes $Q K^\top \in \mathbb{R}^{T \times T}$ per layer. Even with FlashAttention-2 tiling SRAM (avoiding $O(T^2)$ HBM materialization), total attention FLOPs scale as $O(L \cdot d \cdot T^2)$. Going from $T = 2{,}000$ (RAG) to $T = 128{,}000$ ($64\times$ longer) increases quadratic attention FLOPs by **$64^2 = 4{,}096\times$**!
2. **KV-Cache Memory Footprint:**
   $$\text{KV Bytes} = 2 \times L \times H_{kv} \times d_h \times T \times \text{bytes\_per\_elem}$$
   At $T = 128{,}000$:
   $$2 \times 80 \times 8 \times 128 \times 128{,}000 \times 2\text{ B} \approx 41.94\text{ GB per concurrent user!}$$
   At $T = 2{,}500$ (RAG top-5 chunks):
   $$2 \times 80 \times 8 \times 128 \times 2{,}500 \times 2\text{ B} \approx 0.82\text{ GB per user (51}\times\text{ higher concurrency).}$$

> [!TIP]
> **Architectural Rule of Thumb:** Use **RAG** to select the exact 1,500–4,000 tokens of verified, ACL-filtered evidence, and reserve **long-context windows** for synthesizing *already-retrieved* multi-document evidence (e.g., 15 full retrieved contracts) rather than replacing retrieval altogether.

---

## 3. Naive Retrieval-Based Solution Approach

### Beginner Intuition
The "Hello World" of RAG — often called **Naive RAG** — takes three steps:
1. Chop every document into fixed 500-character blocks.
2. Embed each block into a vector and store it in a vector database.
3. On user query, embed the query, grab the top-$k$ (e.g., $k=4$) nearest vectors, paste them into a prompt, and ask the LLM to answer.

It takes 30 lines of Python to build and looks magical on 5 clean demo PDFs. Then it hits production and breaks in predictable, brutal ways.

### Intermediate Mechanics: Exact Failure Modes of Naive RAG

```mermaid
flowchart TD
    Q["Query: Why did ERR_409_CONFLICT spike after v2.4.1?"] --> F1["Failure 1: Vocabulary Mismatch (Dense vector blurs ERR_409_CONFLICT with generic errors)"]
    Q --> F2["Failure 2: Chunk Splitting Context (Header on Chunk 12, table row on Chunk 13)"]
    Q --> F3["Failure 3: Multi-Hop Gap (Chunk A names service X; Chunk B has service X limits)"]
    Q --> F4["Failure 4: Semantic Drift & Noisy Top-k (4 irrelevant chunks crowd out 1 good chunk)"]
```

| Failure Mode | Concrete Example | Why Naive RAG Fails | Production Fix |
|---|---|---|---|
| **1. Vocabulary / Exact-Token Mismatch** | User searches `"ERR_409_CONFLICT"` or SKU `"XJ-9940-B"`. | Dense embeddings compress text into smooth semantic averages; rare error codes, UUIDs, and acronyms are often subword-fragmented and mapped near generic `"error"` vectors. | **Hybrid Search** (Dense + BM25/SPLADE sparse vectors) with RRF. |
| **2. Chunk Splitting Context (Orphaned Clauses)** | Chunk 1 ends with `"Exceptions to this refund rule:"` and Chunk 2 starts with `"1. Enterprise annual plans..."` | Fixed character windows slice mid-sentence, mid-table, or separate a bullet list from its **negation** (`"Do NOT run in production:"`). | **Structure-aware splitting** (`MarkdownHeaderTextSplitter`), overlap, and **Parent-Child retrieval**. |
| **3. Multi-Hop Reasoning Failures** | Q: *"Does the service owning `checkout-db` comply with SOC2 backup SLA?"* Doc A maps `checkout-db -> Payments Team`. Doc B maps `Payments Team -> 15-min RPO`. | Single-step cosine similarity against the original question misses Doc B because Doc B never mentions `checkout-db`. | **Query Decomposition / Multi-Query**, iterative agentic retrieval, or GraphRAG. |
| **4. Noisy Top-$k$ & Near-Duplicate Flooding** | Top-5 chunks are 5 slightly different revisions of the same boilerplate intro paragraph. | Standard top-$k$ optimizes pure query similarity without penalizing redundancy among selected chunks. | **Maximal Marginal Relevance (MMR)** + **Cross-Encoder Reranker**. |
| **5. Missing Global / Aggregation Queries** | Q: *"Summarize the top 3 recurring themes across all 200 postmortems."* | Top-$k$ ($k=5$) can only ever inspect 2.5% of the corpus. | Metadata aggregation, map-reduce summarization, or SQL/structured extraction. |

### Very Advanced / Production Internals: Embedding Space Geometry & Anisotropy
Why do dense embeddings struggle with fine-grained factual queries?
1. **Information Bottleneck:** An embedding model compresses a 512-token paragraph ($512 \times 128{,}000$ possible discrete states) into a single vector $\mathbf{v} \in \mathbb{R}^{1536}$ (`float32`, 6 KB). High-frequency conceptual themes dominate the variance, while exact entity names or negations (`"not enabled"`) lose orthogonal signal.
2. **Asymmetry between Query and Document:** A query is short and interrogative (*"Qdrant WAL corruption recovery"*), whereas a document chunk is long and declarative (*"Step 1: Stop container... check segments..."*). Bi-encoders project both through the same geometric space without cross-attention between query tokens and document tokens — which is why **Cross-Encoder rerankers** (which run full self-attention over `[CLS] query [SEP] chunk [SEP]`) dramatically outperform bi-encoder cosine scores on precision.

---

## 4. RAG Pipeline – Indexing Workflow Explained

### Beginner Intuition
Before you can search a library, a librarian has to:
1. Open every binder and extract clean text (no scanner smudges or raw printer codes).
2. Stamp each page with metadata (*Department*, *Author*, *Date*, *Page Number*, *Who is allowed to read it*).
3. Split long chapters into indexable cards of roughly equal size.
4. Compute a numeric coordinate ("embedding") for each card and file it cleanly — making sure that if a document is re-uploaded, old cards are replaced rather than duplicated.

### Intermediate Mechanics: End-to-End Indexing Stage by Stage

```mermaid
flowchart LR
    A["1. Document Extraction (PDF, MD, HTML, DOCX)"] --> B["2. Text Normalization (Unicode NFKC, De-hyphenation, Boilerplate Strip)"]
    B --> C["3. Metadata & ACL Enrichment (doc_id, source, page, allowed_roles, updated_at)"]
    C --> D["4. Structural Chunking (Markdown Headers -> Recursive Token Split)"]
    D --> E["5. Content Hashing & Deterministic ID (UUIDv5 of source + chunk_index + sha256)"]
    E --> F["6. Batched Embedding (Retry/Backoff, Rate Limit Control)"]
    F --> G["7. Idempotent Upsert + Stale Chunk Pruning (Qdrant PointStruct)"]
```

Let's unpack the non-obvious engineering rules at each stage:

1. **Extraction & Normalization:**
   - Normalize Unicode with `unicodedata.normalize("NFKC", text)` so ligatures like `ﬁ` (`\ufb01`) become `fi` and match queries.
   - Strip repeating PDF headers/footers (e.g., `"CONFIDENTIAL — Page 4 of 42"` appearing at identical y-coordinates across pages) so they don't pollute embeddings.
   - Preserve tables as **Markdown tables** (`| Col | Col |`) rather than flattened space-separated words.
2. **Metadata Enrichment:**
   - Every chunk must carry **provenance** (`source`, `title`, `page`, `section_header`, `url`) for inline citations, and **filtering fields** (`tenant_id`, `department`, `allowed_roles`, `doc_version`, `ingested_at`).
3. **Chunking Strategies:**
   - Fixed-size character splitting breaks mid-word.
   - Recursive splitting tries `["\n\n", "\n", ". ", " ", ""]` in priority order to preserve paragraphs and sentences.
   - **Contextual Enrichment (Anthropic "Contextual Retrieval" pattern):** Prepend a short document/section breadcrumb (`"[Doc: Security Policy > RBAC > S3 Buckets]\n"`) to each chunk *before* embedding so isolated chunks never lose their topic anchor.
4. **Embedding Batching:**
   - Never call an embedding API one chunk at a time in a `for` loop (500 chunks $\times$ 100ms RTT = 50 seconds). Batch 64–256 chunks per request, respecting both **max items per batch** and **max tokens per batch** (e.g., OpenAI's 8,191 tokens per input / 300K tokens per request limit) with exponential backoff on HTTP `429`.

### Very Advanced / Production Internals: Idempotent Content-Hash Upserts & Stale-Chunk Pruning

A classic production disaster: You re-run `ingest.py` after editing paragraph 3 of `handbook.md` (which shrinks the doc from 12 chunks to 10 chunks).
- If you use random `uuid4()` IDs, you **duplicate all 10 chunks** (22 chunks now exist in Qdrant!).
- Even if you use deterministic IDs `uuid5(source + chunk_index)`, chunks `10` and `11` from the *previous* version remain as **ghost chunks** in the vector DB, feeding outdated policy to users!

**Production Solution (Two-Level Content Hashing):**
1. Compute `doc_sha256 = sha256(raw_normalized_text)`. Store a lightweight manifest (in Redis/Postgres or query Qdrant payload by `metadata.source`). If `doc_sha256` hasn't changed, **skip embedding completely** (saves 100% of embedding API cost).
2. If `doc_sha256` changed:
   - Delete existing points for `metadata.source == doc_path` (or delete stale `chunk_index >= new_count` / mark `doc_version` and delete older versions after upsert for zero-downtime blue/green replacement).
   - Generate deterministic point IDs via `uuid.uuid5(NAMESPACE, f"{source}::{chunk_index}::{chunk_sha256}")`.

```python
import hashlib
import uuid

QDRANT_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

def deterministic_chunk_id(source: str, chunk_index: int, content: str) -> str:
    """Return a deterministic UUIDv5 string for idempotent Qdrant upserts."""
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    key = f"{source}::chunk_{chunk_index}::{content_hash}"
    return str(uuid.uuid5(QDRANT_NAMESPACE, key))
```

> [!WARNING]
> **Blue/Green Zero-Downtime Document Replacement:** Never run `delete(source)` followed by `upsert(new_chunks)` during live traffic if embedding takes 5 seconds — queries arriving in that 5-second window see *zero* chunks for that document! Instead, tag new chunks with `ingest_run_id = new_uuid`, upsert them first, and then delete all points matching `source == X AND ingest_run_id != new_uuid`.

---

## 5. RAG Pipeline – Retrieval Mechanism in Depth

### Beginner Intuition
Once millions of chunk vectors live inside a vector database, how does the database find the best 10 chunks in **under 20 milliseconds** without scanning every single vector one by one? And how do we combine "meaning search" (vectors) with "exact keyword search" (BM25) and then double-check the winners?

Let's examine every layer of a modern retrieval stack.

### Intermediate & Very Advanced Mechanics

#### 5.1 Distance Metrics: Cosine vs. Dot-Product vs. Euclidean ($L_2$)

Given query vector $\mathbf{q} \in \mathbb{R}^d$ and document vector $\mathbf{d} \in \mathbb{R}^d$:

1. **Cosine Similarity** (measures angle $\theta$, ignores magnitude):
   $$\text{sim}_{\cos}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \|\mathbf{d}\|_2} = \sum_{i=1}^{d} \hat{q}_i \hat{d}_i \quad \text{where } \hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$
   *(Cosine Distance = $1 - \text{sim}_{\cos}(\mathbf{q}, \mathbf{d}) \in [0, 2]$.)*
2. **Dot Product (Inner Product / MIPS):**
   $$\text{dot}(\mathbf{q}, \mathbf{d}) = \sum_{i=1}^{d} q_i d_i = \|\mathbf{q}\|_2 \|\mathbf{d}\|_2 \cos(\theta)$$
3. **Squared Euclidean Distance ($L_2^2$):**
   $$\|\mathbf{q} - \mathbf{d}\|_2^2 = \|\mathbf{q}\|_2^2 + \|\mathbf{d}\|_2^2 - 2(\mathbf{q} \cdot \mathbf{d})$$

**Crucial Equivalence Theorem (Production Optimization):**
If all embeddings are **$L_2$-normalized** ($\|\mathbf{q}\|_2 = \|\mathbf{d}\|_2 = 1$, which OpenAI `text-embedding-3-*` and BGE models output by default):
- $\text{dot}(\mathbf{q}, \mathbf{d}) = \text{sim}_{\cos}(\mathbf{q}, \mathbf{d})$
- $\|\mathbf{q} - \mathbf{d}\|_2^2 = 2 - 2\cos(\theta)$

All three metrics produce **identical rankings** on unit vectors! However, **Dot Product** avoids dividing by norms at search time, making SIMD (`AVX-512` / `NEON`) inner loops slightly faster. Note: if a model encodes document popularity or confidence in vector magnitude (unnormalized vectors), Cosine discards magnitude while Dot Product preserves it.

---

#### 5.2 Approximate Nearest Neighbor (ANN): HNSW & IVF-PQ

Exact k-NN scan over $N = 10{,}000{,}000$ vectors of dimension $d = 1536$ in `float32` requires scanning $10^7 \times 1536 \times 4\text{ B} \approx 61.4\text{ GB}$ of RAM per query — hundreds of milliseconds even with SIMD. ANN algorithms trade tiny recall loss (`98–99.5%` recall vs `100%`) for $O(\log N)$ millisecond latency.

##### A. HNSW (Hierarchical Navigable Small World)
HNSW builds a multi-layer proximity graph inspired by **skip lists**:
- **Layer $L_{max}$ (Top):** Very sparse graph containing a few long-range "highway" nodes.
- **Middle Layers:** Progressively denser local clusters.
- **Layer $0$ (Bottom):** Contains **all** $N$ vectors with short-range connections.

```text
Layer 2 (Sparse Highways):    [v12] ----------------------> [v88]
                                |                             |
Layer 1 (Regional Hubs):      [v12] ---- [v41] ------------ [v88] ---- [v95]
                                |          |                  |          |
Layer 0 (All N Vectors):      [v12]-[v19]-[v41]-[v53]-[v70]-[v88]-[v91]-[v95]
                                                       ^ Query lands here!
```

**Search Algorithm (Greedy Beam Search):**
1. Enter at the fixed entry point on the top layer.
2. Greedily hop to neighbors closer to $\mathbf{q}$ until reaching a local minimum on that layer.
3. Drop down to the next layer using that node as the new entry point.
4. At **Layer 0**, run a **beam search** maintaining a dynamic candidate list of size `ef` (exploration factor) and return the top-$k$.

**Key HNSW Tuning Parameters:**
- `m` (default `16`, range `8–64`): Max bidirectional links per node on upper layers ($2m$ on Layer 0). Higher `m` improves recall on high-dimensional data at the cost of RAM: roughly $m \times 2 \times 4\text{–}8$ bytes overhead per vector.
- `ef_construct` (default `100–200`): Beam width during index build. Higher = better graph quality, slower ingestion, zero search-time penalty.
- `ef` (or `hnsw_ef` at query time): Beam width during search (`ef >= k`). Higher = higher recall, higher query latency.

##### B. IVF-PQ (Inverted File with Product Quantization)
When 100M vectors exceed RAM (`100M * 1536 * 4B = 614 GB`), you combine:
1. **IVF (Coarse Quantizer):** Run k-means to partition the space into $C$ Voronoi cells (e.g., $C = 4096$ centroids). At query time, probe only the nearest `nprobe` (e.g., `16`) cells instead of all $4096$.
2. **PQ (Product Quantization Compression):** Slice each $d=1536$-dim vector into $M=96$ sub-vectors of $16$ dims each. Quantize each sub-vector to its nearest centroid out of $2^8 = 256$ centroids (`1 byte` ID!).
   - **Memory Compression:** $1536 \times 4\text{ B} = 6{,}144\text{ bytes}$ shrinks to **$96\text{ bytes}$** (**$64\times$ compression**!). $614\text{ GB}$ drops to **$9.6\text{ GB}$**!
   - **Asymmetric Distance Computation (ADC):** Precompute a tiny $M \times 256$ lookup table between the query's sub-vectors and all centroids, then sum 96 byte lookups per candidate — blazingly fast, though with quantization error (typically paired with rescoring top candidates from disk using full `float32` vectors, or using **Scalar/Binary Quantization** in Qdrant).

---

#### 5.3 Sparse Vectors: BM25 & SPLADE

Dense vectors excel at synonyms (*"car"* $\leftrightarrow$ *"automobile"*), but fail on exact rare tokens (`"CVE-2024-3094"`, `"pg_stat_activity"`). Sparse vectors assign weights to vocabulary terms (most dimensions are `0`):

1. **BM25 (Best Matching 25):** Probabilistic TF-IDF variant with term-frequency saturation ($k_1 \approx 1.2\text{–}1.5$) and document length normalization ($b \approx 0.75$):
   $$\text{BM25}(Q, D) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
   Notice how $k_1$ prevents keyword stuffing (having `"Qdrant"` 100 times doesn't give $100\times$ score).
2. **SPLADE (Sparse Lexical and Expansion Model):** Uses a masked-language-model head over BERT/DistilBERT to produce a $30{,}522$-dim sparse vector that **learns** term importance *and* performs contextual synonym expansion (e.g., a doc mentioning `"HIPAA"` gets non-zero weight on `"healthcare"` and `"compliance"` too!). Qdrant natively stores sparse vectors alongside dense vectors in a single collection.

---

#### 5.4 Hybrid Search & Reciprocal Rank Fusion (RRF)

Why can't you just add raw Cosine scores (`0.81`) and BM25 scores (`14.73`)? Their scales and distributions are completely incompatible! Min-max normalization is brittle because a single outlier shifts every score.

**Reciprocal Rank Fusion (RRF)** (Cormack et al., 2009) discards raw scores entirely and fuses **ranks**:
$$\text{RRF\_score}(d) = \sum_{r \in \mathcal{R}} \frac{w_r}{k_{\text{rrf}} + \text{rank}_r(d)}$$
where $\mathcal{R}$ is the set of retrievers (e.g., `{Dense, BM25}`), $\text{rank}_r(d) \in \{1, 2, \dots\}$ is the 1-based rank of document $d$ in retriever $r$, $w_r$ is an optional modality weight (default `1.0`), and $k_{\text{rrf}} = 60$ is a smoothing constant.

**Why $k_{\text{rrf}} = 60$?**
- Rank 1 scores $1/(60+1) \approx 0.01639$; Rank 2 scores $1/(60+2) \approx 0.01613$.
- A document ranked **#2 in BOTH dense and sparse** gets $0.01613 + 0.01613 = 0.03226$, easily beating a document ranked **#1 in dense only** ($0.01639 + 0 = 0.01639$).
- Smoothly dampens outlier rank spikes while rewarding multi-signal consensus.

---

#### 5.5 Cross-Encoder Reranking (Two-Stage Retrieval)

```mermaid
flowchart LR
    Q["Query"] --> H["Stage 1: Bi-Encoder Dense + BM25 + RRF (Top-50 in ~15ms)"]
    H --> C["Stage 2: Cross-Encoder Reranker (Cohere / BGE-Reranker-v2, Top-50 -> Top-5 in ~80ms)"]
    C --> L["Stage 3: LLM Generation"]
```

- **Bi-Encoder (Stage 1):** Encodes $Q$ and $D$ *independently*, allowing pre-computation of all document embeddings. Complexity per query against index: $O(\log N)$ via HNSW.
- **Cross-Encoder (Stage 2):** Feeds `[CLS] query [SEP] candidate_doc [SEP]` jointly into a Transformer (`bge-reranker-large`, `ms-marco-MiniLM`, or `rerank-v3.5`). Every query token cross-attends to every document token, outputting a calibrated relevance logit $s \in \mathbb{R}$. Complexity: $O(K)$ forward passes on top-$K$ candidates ($K \approx 25\text{–}100$), typically adding `50–120ms` on GPU/API while boosting Precision@5 by **+10% to +25%**.

---

#### 5.6 Query Transformation: HyDE & Multi-Query

1. **Multi-Query Expansion:** A user asks *"Why is prod slow?"*. An LLM rewrites it into 3–4 focused sub-queries (*"Kubernetes CPU throttling prod"*, *"Postgres slow query lock contention"*, *"Redis eviction latency spike"*), runs parallel searches, and deduplicates/RRF-fuses results.
2. **HyDE (Hypothetical Document Embeddings):** Queries are short questions; chunks are detailed answers. In HyDE, a fast LLM generates a *hypothetical* answer paragraph (even if slightly hallucinated in specifics), and you **embed the hypothetical answer** to search the vector DB! Because the hypothetical answer shares the same vocabulary, tone, and declarative structure as real answer chunks, its embedding lands much closer to the true document cluster. *(Caution: Never use HyDE for exact IDs/SKUs — pair it with BM25!)*

---

## 6. Local Vector DB Setup with Docker Compose

### Beginner Intuition
While in-memory Python arrays or FAISS files work for toy scripts, production RAG needs a real database server that:
- Persists vectors safely to disk across container restarts,
- Filters by JSON metadata *during* vector search (not after!), and
- Exposes fast gRPC and REST APIs.

**Qdrant** (written in Rust) is one of the strongest open-source vector databases for both local development and distributed production.

### Intermediate Mechanics: Qdrant Architecture Internals

```mermaid
flowchart TB
    CLIENT["Client (Python qdrant-client REST:6333 / gRPC:6334)"] --> COL["Collection: company_knowledge"]
    COL --> SHARD["Shard 0..S (Horizontal Partition)"]
    SHARD --> SEG1["Appendable Segment (WAL + Dynamic Buffer)"]
    SHARD --> SEG2["Immutable Optimized Segment (Sealed)"]
    SEG2 --> VEC["Vector Storage (mmap / RAM float32 or Quantized)"]
    SEG2 --> HNSW["HNSW Graph Index (m=16, ef_construct=100)"]
    SEG2 --> PAY["Payload Storage (RocksDB / mmap JSON) + Payload Inverted Indexes"]
```

Key Qdrant concepts every engineer must know:
1. **Collection:** Analogous to a SQL table. Defines vector dimensions (`size=1536`), distance metric (`Cosine`, `Dot`, `Euclid`), optional sparse vector configs, and quantization settings.
2. **Points:** Analogous to SQL rows. Each point has:
   - `id`: UUID string or `uint64` integer.
   - `vector`: Dense array (or named vectors `{"dense": [...], "sparse": {...}}`).
   - `payload`: Arbitrary JSON object (e.g., `{"metadata": {"department": "eng", "allowed_roles": ["engineering"]}}`).
3. **Segments & WAL (Write-Ahead Log):** Incoming writes land immediately in the **WAL** on disk (crash durability) and an appendable segment. Background optimizer threads merge small segments, compact deleted tombstones, and build immutable HNSW graphs.
4. **Payload Indexes (`create_payload_index`):** Without a payload index on `metadata.allowed_roles`, filtered vector search must scan raw JSON payloads. Creating `PayloadSchemaType.KEYWORD` builds an inverted index for instant bitmask evaluation during HNSW traversal!

### Very Advanced / Production Internals: Filtered HNSW & Quantization Trade-offs

**Why Naive "Pre-Filter vs Post-Filter" Fails — and How Qdrant Solves It:**
- **Post-filtering** (search top-10 HNSW, *then* filter `role == "legal"`): If only 2% of docs belong to `legal`, 0 of the top-10 unfiltered results may pass the filter — returning **0 results**!
- **Pure Pre-filtering** (skip HNSW, brute-force all matching vectors): Works great if 0.5% of docs match (say 5,000 docs), but terrible if 90% of docs match (9M brute-force comparisons).
- **Qdrant's Filterable HNSW:** Qdrant dynamically inspects the **cardinality** of the payload index bitmask:
  - *High selectivity (few matching points, < ~10%):* Falls back to exact/indexed scan on the matching subset.
  - *Low selectivity (many matching points):* Traverses the HNSW graph while adding extra **intra-cluster links** among matching payload subsets so graph traversal never gets trapped in dead-end disconnected components!

**Production Docker Compose Configuration:**

Notice the healthcheck below uses Bash's built-in `/dev/tcp/127.0.0.1/6333` against Qdrant's `/readyz` endpoint because minimal Qdrant images omit `curl`.

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.13.4
    container_name: qdrant_local
    restart: unless-stopped
    ports:
      - "6333:6333" # REST API & Web Dashboard (http://localhost:6333/dashboard)
      - "6334:6334" # High-throughput gRPC API
    volumes:
      - qdrant_storage:/qdrant/storage
    environment:
      QDRANT__SERVICE__GRPC_PORT: 6334
      QDRANT__LOG_LEVEL: INFO
    healthcheck:
      test:
        [
          "CMD-SHELL",
          "bash -c 'exec 3<>/dev/tcp/127.0.0.1/6333 && echo -e \"GET /readyz HTTP/1.1\\r\\nHost: localhost\\r\\nConnection: close\\r\\n\\r\\n\" >&3 && grep -q \"HTTP/1.1 200\" <&3' || exit 1"
        ]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 15s

volumes:
  qdrant_storage:
    driver: local
```

> [!WARNING]
> **Critical Qdrant Docker Gotcha:** Always mount a named volume (`qdrant_storage:/qdrant/storage`) or bind mount. Running without a volume stores vectors in the container's ephemeral writable layer — one `docker compose down` deletes your entire index. Also, in production over networks, always set `QDRANT__SERVICE__API_KEY` and TLS; never expose port `6333` unauthenticated on a public interface.

---

## ✅ Quick Diagnostic Checklist

- [ ] Are you computing **L2-normalized** embeddings? If yes, `Dot` and `Cosine` give identical rankings.
- [ ] Are you using **Hybrid Search (Dense + BM25)** + **RRF** when users search error codes, SKUs, or proper nouns?
- [ ] Are your Qdrant point IDs **deterministic** (`uuid5` over `source + chunk_index + content_hash`) with stale-chunk cleanup?
- [ ] Have you created **Qdrant payload indexes** (`create_payload_index`) on every field used in RBAC/tenant filters?
- [ ] Does your `docker-compose.yml` mount `/qdrant/storage` persistently and expose gRPC (`6334`) for high-throughput batch ingestion?
