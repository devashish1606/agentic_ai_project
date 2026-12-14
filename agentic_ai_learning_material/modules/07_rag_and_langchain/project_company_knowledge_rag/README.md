# Project: Company Knowledge RAG System

A production-patterned, runnable **Company Knowledge RAG** implementation powered by **Qdrant** (via Docker Compose) and **LangChain v0.3+ (LCEL)**.

---

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    DOCS["sample_docs/ (.md & .pdf)"] --> ING["ingest.py (Split + Metadata + UUIDv5 Upsert + Stale Prune)"]
    ING --> QD[("Qdrant (Docker Compose + Persistent Volume)")]
    CLI["rag_chain.py (--role, --mode, --query)"] --> RET["retriever.py (ACL Pre-Filter + MMR / Similarity)"]
    QD --> RET
    RET --> LCEL["LCEL Chain (Empty Short-Circuit + <evidence> Prompt + Citations)"]
    LCEL --> OUT["Cited Answer + Verified Sources"]
```

---

## 📁 Project Files

| File | Responsibility |
|---|---|
| **[docker-compose.yml](docker-compose.yml)** | Runs `qdrant/qdrant:v1.13.4` with persistent `qdrant_data` volume, REST (`6333`), gRPC (`6334`), and a Bash `/dev/tcp` `/readyz` healthcheck |
| **[ingest.py](ingest.py)** | Loads `.md` & `.pdf` files, normalizes Unicode/hyphens, splits structurally (`MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`), builds Qdrant payload indexes, upserts with deterministic `uuid5` IDs, and prunes stale chunks |
| **[retriever.py](retriever.py)** | Wraps `QdrantVectorStore` with RBAC `models.Filter` (`metadata.allowed_roles`, `metadata.department`), supporting `mmr`, `similarity`, and `similarity_score_threshold` |
| **[rag_chain.py](rag_chain.py)** | LCEL chain (`RunnableBranch` + `RunnablePassthrough.assign`) with XML `<evidence>` prompt-injection delimiters, inline `[S#]` citation verification, streaming support, and CLI |
| **[sample_docs/](sample_docs/)** | Three realistic company docs with embedded ACL tags (`engineering`, `security`, `public`) to test RBAC retrieval immediately |

---

## 🚀 Step-by-Step Setup & Usage

### 1. Start Qdrant via Docker Compose
```bash
cd modules/07_rag_and_langchain/project_company_knowledge_rag
docker compose up -d
docker compose ps   # Wait until status shows (healthy)
```
Open the Qdrant Web Dashboard at `http://localhost:6333/dashboard` to inspect collections and payload indexes visually.

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

### 3. Install Dependencies (from repo root)
```bash
pip install -r ../../../requirements.txt
# Optional faster PDF parser:
pip install pymupdf
```

### 4. Ingest Sample Documents (or Your Own PDFs)
```bash
python3 ingest.py --docs-dir ./sample_docs
```
Re-running `ingest.py` is **idempotent**: unchanged chunks keep identical deterministic `uuid5` IDs, and edited files automatically prune orphaned chunks from prior versions.

### 5. Test the Retriever Directly (Inspect RBAC & MMR)
```bash
# Public employee only sees public docs (employee_benefits_public.md):
python3 retriever.py --role public --mode mmr --query "How are Qdrant backups scheduled?"

# Engineering role sees both engineering/security and public docs:
python3 retriever.py --role engineering --mode mmr --query "How are Qdrant backups scheduled?"
```

### 6. Run the Full LCEL RAG Chain with Citations
```bash
# Single query with streaming & inline [S#] citations
python3 rag_chain.py --role engineering --mode mmr --stream \
  --query "What is our Qdrant backup schedule and HNSW configuration?"

# Test RBAC isolation (public role should NOT see engineering/security runbooks)
python3 rag_chain.py --role public --mode similarity_score_threshold \
  --query "What is our Qdrant backup schedule?"

# Interactive Q&A session
python3 rag_chain.py --role security --interactive
```

> [!TIP]
> **Testing Your Own PDFs:** Drop any `.pdf` files into a folder (e.g., `./my_pdfs/`) and run:
> `python3 ingest.py --docs-dir ./my_pdfs --default-department finance --default-roles finance,admin`
