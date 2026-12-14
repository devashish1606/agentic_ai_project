# Module 07: Retrieval-Augmented Generation (RAG) & LangChain

Welcome to **Module 07** — where you bridge stateless Large Language Models with **private, live, verifiable, and permission-scoped enterprise knowledge**.

LLMs are frozen snapshots of public internet text compressed into neural weights. In production engineering, you rarely retrain a 70B model when a company policy changes at 2:00 PM. Instead, you build a **Retrieval-Augmented Generation (RAG)** pipeline: an indexing architecture that transforms raw documents into searchable geometric + lexical representations, and a retrieval-and-generation runtime that injects *only* the right, access-controlled evidence into the model's context window.

---

## 🗺️ Module Mindmap

```mermaid
flowchart TB
    M07["Module 07: RAG & LangChain"]

    M07 --> L1["01. RAG Architecture & Internals"]
    M07 --> L2["02. LangChain RAG Implementation"]
    M07 --> L3["03. System Design: Company Knowledge RAG"]
    M07 --> PROJ["project_company_knowledge_rag/"]

    L1 --> L1A["Core Problem (Parametric vs Non-Parametric, RBAC, Lost in the Middle)"]
    L1 --> L1B["Naive RAG & Failure Modes"]
    L1 --> L1C["Indexing Pipeline (Extract, Chunk, Embed, Idempotent Upsert)"]
    L1 --> L1D["Retrieval Internals (Cosine/Dot/L2, HNSW, IVF-PQ, BM25, RRF, Rerankers, HyDE)"]
    L1 --> L1E["Local Vector DB (Qdrant Architecture & Docker Compose)"]

    L2 --> L2A["LangChain v0.3 Modular Setup & LCEL Runnables"]
    L2 --> L2B["PDF Loaders (PyPDF, PyMuPDF, Tables & OCR Fallback)"]
    L2 --> L2C["Chunking & Splitting (Recursive, Token, Markdown, Parent-Child)"]
    L2 --> L2D["VectorStoreRetriever (Similarity, MMR, Threshold, Pre-Filtering)"]
    L2 --> L2E["LCEL RAG Chain, Citations & Groundedness Guardrails"]

    L3 --> L3A["Enterprise Connectors (Slack, Notion, Confluence, Drive, PDF)"]
    L3 --> L3B["Incremental CDC Sync & Tombstone Deletes"]
    L3 --> L3C["ACL/RBAC Security Pre-Filtering & Semantic Caching"]
    L3 --> L3D["RAGAS Metrics, Observability & PII Redaction"]

    PROJ --> P1["docker-compose.yml (Qdrant + Healthcheck)"]
    PROJ --> P2["ingest.py (PDF/MD + Deterministic UUID5 Upsert)"]
    PROJ --> P3["retriever.py (ACL Filters + MMR/Similarity)"]
    PROJ --> P4["rag_chain.py (LCEL + Inline Citations + CLI)"]
```

---

## 📚 Lesson Navigation & Complete Topic Map

| File | Topics Covered (100% Coverage) | Depth Progression |
|---|---|---|
| **[01_rag_architecture_and_internals.md](01_rag_architecture_and_internals.md)** | • Intro to RAG & LangChain – Section Overview<br>• Defining the Core Problem in RAG Systems (parametric vs non-parametric, hallucinations, stale data, RBAC, long-context cost & "Lost in the Middle")<br>• Naive Retrieval-Based Solution Approach & exact failure modes<br>• RAG Pipeline – Indexing Workflow Explained (extraction, normalization, metadata, chunking, batching, idempotent content-hash upserts)<br>• RAG Pipeline – Retrieval Mechanism in Depth (Cosine/Dot/Euclidean, HNSW & IVF-PQ, BM25/SPLADE, Hybrid + RRF, Cross-Encoder Reranking, HyDE & Multi-Query)<br>• Local Vector DB Setup with Docker Compose (Qdrant collections, segments, HNSW config, payload indexes, volumes) | Mental models → Pipeline dataflow & formulas → HNSW graph traversal, IVF-PQ byte math, RRF derivation & Qdrant RocksDB/mmap internals |
| **[02_langchain_rag_implementation.md](02_langchain_rag_implementation.md)** | • LangChain Installation & Setup (`langchain-core`, `langchain-openai`, `langchain-qdrant`, LCEL `Runnable`, `invoke`/`stream`/`batch`)<br>• LangChain Document Loaders for PDF (`PyPDFLoader`, `PyMuPDFLoader`, PDF stream/table pitfalls, OCR fallback)<br>• LangChain Document Chunking & Splitting (`RecursiveCharacterTextSplitter`, `TokenTextSplitter`, `MarkdownHeaderTextSplitter`, overlap math, parent-child retrieval)<br>• LangChain Vector Store as Retrievers (`VectorStoreRetriever`, `similarity`, `mmr`, `similarity_score_threshold`, metadata pre-filtering)<br>• LangChain-Powered RAG Retrieval Execution (LCEL chains, source attribution/citations, groundedness guardrails) | Modular package architecture → LCEL composition & loader mechanics → Token/overlap calculus, MMR optimization, HNSW filter selectivity & citation verification |
| **[03_system_design_company_knowledge_rag.md](03_system_design_company_knowledge_rag.md)** | • Full Enterprise Architecture (Slack, Notion, Confluence, Google Drive, PDF connectors)<br>• Incremental CDC Sync & Tombstone Deletes<br>• Document-Level ACL/RBAC Pre-Filtering in Vector DB<br>• Semantic Caching (and ACL cache-poisoning prevention)<br>• RAGAS Evaluation Metrics (Faithfulness, Answer Relevance, Context Precision/Recall)<br>• Observability, Tracing & PII Redaction | Enterprise blueprint → Event-driven CDC & ACL propagation → Multi-tenant security isolation, RAGAS judge equations & indirect prompt-injection defense |
| **[project_company_knowledge_rag/](project_company_knowledge_rag/README.md)** | Complete runnable RAG system with Qdrant Docker Compose, PDF/Markdown ingestion, deterministic UUIDv5 upserts, ACL-filtered MMR retrieval, and an LCEL RAG CLI with inline citations | Production-patterned reference implementation |

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:
1. **Diagnose why naive RAG fails** on vocabulary mismatch, multi-hop queries, split tables, and "Lost in the Middle" attention decay — and quantify long-context KV-cache costs vs retrieval latency.
2. **Design and tune vector indexing and search** using cosine/dot/L2 geometry, HNSW (`m`, `ef_construct`, `ef`), IVF-PQ memory compression, BM25 + dense Hybrid Search with Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and HyDE.
3. **Deploy and operate Qdrant locally** with persistent volumes, payload indexes, and zero-dependency `/readyz` Docker healthchecks.
4. **Build production LangChain v0.3 pipelines** using LCEL `Runnable` primitives, layout-aware PDF/Markdown splitting, MMR retrieval, metadata pre-filtering, and strict citation/groundedness guardrails.
5. **Architect a multi-source enterprise RAG system** supporting incremental CDC sync, tombstone deletes, document-level RBAC pre-filtering, semantic caching, PII redaction, and automated RAGAS CI evaluation.

---

## 🚀 Quickstart: Running the Reference Project

```bash
# 1. Start local Qdrant vector database
cd modules/07_rag_and_langchain/project_company_knowledge_rag
docker compose up -d

# 2. Configure environment variables (copy and set OPENAI_API_KEY)
cp ../../../.env.example .env

# 3. Ingest sample company knowledge docs (Markdown & PDFs)
python3 ingest.py --docs-dir ./sample_docs

# 4. Query with RBAC role filtering, MMR diversity, and inline citations
python3 rag_chain.py --role engineering --mode mmr --query "What is our Qdrant backup and RBAC policy?"
```

> [!TIP]
> **Recommended Study Order:** Read `01_rag_architecture_and_internals.md` first to master the underlying math and vector database mechanics. Move to `02_langchain_rag_implementation.md` to map every concept to modern LangChain LCEL primitives. Then inspect and run `project_company_knowledge_rag/` before studying enterprise scale patterns in `03_system_design_company_knowledge_rag.md`.
