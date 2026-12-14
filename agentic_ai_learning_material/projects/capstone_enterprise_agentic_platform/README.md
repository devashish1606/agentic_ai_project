# Enterprise Agentic AI Platform — Unified Capstone Project

Welcome to the **Capstone Project** uniting all 16 modules of the **Agentic AI, LLMs, RAG, LangGraph, MCP, Git, Docker & AWS ECS** curriculum into a single, cohesive, production-architected Python platform.

This repository is engineered to run in **two seamless modes**:
1. **Zero-Dependency `--mock` Mode**: Runs the entire cyclic workflow, hybrid RAG + Graph memory, JSON-RPC 2.0 MCP tool registry, circuit-breaker LLM router, async queue lifecycle, and `unittest` suite on bare Python 3.12+ with zero external databases or API keys.
2. **Full Production Stack**: Connects **FastAPI + Uvicorn**, **Valkey (Redis) + Python RQ Workers**, **LangGraph + MongoDB Checkpointing**, **Qdrant Vector Search**, **Neo4j Graph Memory**, **OpenAI / Gemini (OpenAI-Compat) / Local Ollama**, **Multi-Stage Non-Root Docker**, and **AWS ECS Fargate**.

---

## 1. System Architecture & Visual Diagrams

### 1.1 High-Level Platform Topology

> **Beginner Intuition:** Think of the platform like an enterprise hospital triage center. **FastAPI** is the front desk: quick questions go straight to an attending specialist (`/v1/chat/sync`), while heavy multi-page chart reviews and X-rays (heavy RAG / multimodal jobs) get a numbered ticket (`HTTP 202` from `/v1/chat/enqueue`) placed onto a conveyor belt (**Valkey + Python RQ**) for background specialists (**RQ Workers**). Every specialist consults three filing cabinets (**Qdrant** for documents, **MemoryLayer** for user facts, and **GraphMemory** for entity relationships), uses standardized instruments (**MCP Tools**), verifies their diagnosis (**QualityCritic**), and saves chart history (**MongoDB Checkpointer**).

```mermaid
flowchart TB
    Client["Client / Web App / CLI"] -->|"HTTPS / JSON"| GW["FastAPI Gateway (app/api.py)"]

    subgraph SyncPath["Synchronous & Async Request Plane"]
        GW -->|"POST /v1/chat/sync"| WF["Cyclic Agent Workflow (app/graph.py)"]
        GW -->|"POST /v1/chat/enqueue (HTTP 202)"| Valkey["Valkey / Redis Queue (app/tasks.py)"]
        Valkey -->|"Pop Job"| Worker["Python RQ Worker (app/worker.py)"]
        Worker --> WF
        GW -->|"POST /v1/mcp/rpc"| MCP["MCP Tool Registry (app/mcp_tools.py)"]
    end

    subgraph Orchestration["Orchestration, Memory & Knowledge Plane"]
        WF -->|"JSON-RPC tools/call"| MCP
        WF -->|"Hybrid Retrieval"| Hybrid["Hybrid RAG + Memory (app/rag_and_memory.py)"]
        Hybrid --> Qdrant["Qdrant Vector DB"]
        Hybrid --> Mem["Factual & Episodic Memory (ADD/UPDATE/NOOP)"]
        Hybrid --> Neo4j["Neo4j / Property Graph"]
        WF -->|"Save & Resume thread_id"| Mongo["MongoDB Checkpointer"]
    end

    subgraph LLMPlane["Resilient Multi-Provider LLM Plane"]
        WF -->|"Retry + Circuit Breaker"| Router["LLM Router (app/llm_router.py)"]
        Router --> OpenAI["OpenAI API"]
        Router --> Gemini["Gemini OpenAI-Compat API"]
        Router --> Ollama["Local Ollama Runtime"]
        Router --> Mock["Deterministic Mock Backend"]
    end
```

### 1.2 Synchronous vs. Asynchronous Request Sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as "Client"
    participant API as "FastAPI Gateway"
    participant Q as "Valkey + RQ Queue"
    participant W as "RQ Worker"
    participant G as "Cyclic Graph Engine"
    participant DB as "MongoDB Checkpointer"

    Note over C,API: Path A: Fast Interactive Sync Chat
    C->>API: "POST /v1/chat/sync (query, thread_id)"
    API->>DB: "load(thread_id)"
    API->>G: "Triage -> Retrieve -> Reason+MCP -> Critic"
    G->>DB: "save(thread_id, updated_state)"
    API-->>C: "200 OK (answer, trace, checkpoint_id)"

    Note over C,W: Path B: Heavy Multimodal / Deep RAG Async Job
    C->>API: "POST /v1/chat/enqueue (query, attachments)"
    API->>Q: "enqueue(AsyncChatJobPayload)"
    API-->>C: "202 Accepted (job_id, status_url)"
    Q->>W: "Deliver job payload"
    W->>G: "Execute workflow with multimodal metadata"
    G->>DB: "Persist final checkpoint"
    W->>Q: "Store job result (TTL 3600s)"
    C->>API: "GET /v1/jobs/{job_id}"
    API-->>C: "200 OK (status=finished, result)"
```

### 1.3 Cyclic LangGraph Workflow & Loop Guard

```mermaid
stateDiagram-v2
    [*] --> Triage
    Triage --> RetrieveContext: "Classified intent & priority"
    RetrieveContext --> ReasonAndCallMCPTools: "Qdrant + Factual/Episodic + Graph Paths"
    ReasonAndCallMCPTools --> QualityCritic: "Draft answer + MCP tool observations"
    QualityCritic --> ReasonAndCallMCPTools: "verdict == RETRY and step_count < max_steps"
    QualityCritic --> Checkpoint: "verdict == PASS or loop_guard_triggered"
    Checkpoint --> [*]: "Persist thread_id + Reconcile Episodic Memory"
```

### 1.4 Multi-Provider LLM Router & Circuit Breaker FSM

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: "failure_count >= circuit_failure_threshold"
    OPEN --> HALF_OPEN: "elapsed >= circuit_recovery_seconds"
    HALF_OPEN --> CLOSED: "Probe request succeeds"
    HALF_OPEN --> OPEN: "Probe request fails"
```

### 1.5 Docker Compose & AWS ECS Fargate Network Architecture

```mermaid
flowchart LR
    Internet["Internet / Client"] -->|"HTTPS 443"| ALB["AWS ALB / Host Port 8000"]

    subgraph FrontendNet["Public / Frontend Network"]
        ALB --> API["api Container (Non-Root appuser, Uvicorn)"]
    end

    subgraph BackendNet["Isolated Internal Backend Network"]
        API --> Valkey["Valkey 8 (AOF Volume)"]
        API --> Qdrant["Qdrant v1.13 (Storage Volume)"]
        API --> Mongo["MongoDB 8.0 (DB Volume)"]
        Valkey --> Worker["worker Container (Python RQ)"]
        Worker --> Qdrant
        Worker --> Mongo
    end
```

---

## 2. How Modules 01–16 Map into This Capstone

Every module in the curriculum contributes concrete engineering mechanics to this codebase:

| Module | Topic | Capstone Integration (`File` / `Symbol`) | Progression (Beginner → Production Internals) |
|---|---|---|---|
| **01** | LLM Foundations & Embeddings | `app/rag_and_memory.py` (`deterministic_embed`, `cosine_similarity`) | Intuitive text-to-vector geometry → L2-normalized dense embeddings & inner-product cosine similarity |
| **02** | OpenAI & Gemini APIs | `app/llm_router.py` (`LLMRouter.OPENAI_URL`, `GEMINI_OPENAI_URL`) | API key auth → Unified OpenAI-compatible payload schema across OpenAI & Gemini endpoints |
| **03** | Prompting & Serialization | `app/graph.py` (`_node_triage`, `_node_quality_critic`) | Deterministic `temperature=0.0`, `response_format={"type": "json_object"}`, structured role prompts |
| **04** | Local LLMs (Ollama) | `app/llm_router.py`, `docker-compose.yml` (`OLLAMA_BASE_URL`) | Local model execution → `host.docker.internal:11434` OpenAI-compat fallback provider |
| **05** | Hugging Face & Open Weights | `app/config.py`, `app/llm_router.py` | Open-weight model IDs (`llama3.2`, Gemma-ready Ollama/HF routing) & timeout budgeting |
| **06** | Agentic AI Fundamentals | `app/graph.py`, `app/mcp_tools.py` | Observe-Think-Act loop → Tool schema binding, structured tool observation feedback, loop limits |
| **07** | RAG & Vector Search | `app/rag_and_memory.py` (`VectorKnowledgeStore`) | Chunking & retrieval → Hybrid semantic cosine + lexical overlap scoring + Qdrant collection auto-init |
| **08** | Async Queues & Multimodal | `app/tasks.py`, `app/worker.py`, `app/api.py` | Sync vs HTTP 202 async → `AsyncChatJobPayload` multimodal validation, Valkey + RQ worker, polling |
| **09** | LangGraph & Checkpointing | `app/graph.py` (`CyclicStateGraph`, `get_checkpointer`) | Nodes & conditional edges → Cyclic critic feedback loop, `max_steps` loop guard, MongoDB thread resumption |
| **10** | Agent Memory Layer | `app/rag_and_memory.py` (`MemoryLayer.reconcile_and_store`) | Short vs long-term memory → Mem0-style `ADD` / `UPDATE` / `NOOP` similarity + key reconciliation |
| **11** | Graph Memory (Neo4j / Kuzu) | `app/rag_and_memory.py` (`GraphMemoryStore`) | Entity triples `(S)-[R]->(O)` → Multi-hop BFS traversal + Neo4j `MERGE` Cypher driver hook |
| **12** | Conversational & Voice Agents | `app/graph.py` (`history`, `turn_count`) | Multi-turn conversational state persistence keyed by `thread_id` ready for STT/TTS frontends |
| **13** | Model Context Protocol (MCP) | `app/mcp_tools.py` (`MCPToolRegistry`), `/v1/mcp/rpc` | Standardized tool discovery → JSON-RPC 2.0 `initialize`, `tools/list`, `tools/call` + traversal guards |
| **14** | OpenAI Agents SDK | `app/mcp_tools.py` (`to_openai_tools`) | Function tool contracts → Portable JSON Schema tool descriptors bridging MCP and OpenAI `tools` |
| **15** | Git & GitHub Mastery | `deploy_ecs.sh` (`git rev-parse --short HEAD`) | Immutable commit-SHA Docker image tagging (`IMAGE_TAG`) & `.dockerignore` hygiene |
| **16** | Docker, Compose & AWS ECS | `Dockerfile`, `docker-compose.yml`, `ecs-task-definition.json`, `deploy_ecs.sh` | Multi-stage non-root `python:3.12-slim` image, internal Docker networks, Fargate + Secrets Manager |

---

## 3. Production Internals & Design Trade-offs

1. **Circuit Breaker + Exponential Backoff (`app/llm_router.py`)**:
   - Protects upstream LLM budgets and latency SLAs. After `CIRCUIT_FAILURE_THRESHOLD` consecutive failures, the circuit transitions `CLOSED -> OPEN` and immediately fails over to the next provider (`gemini` → `ollama` → `mock`) without wasting timeout windows. After `CIRCUIT_RECOVERY_SECONDS`, it enters `HALF_OPEN` to probe recovery.
2. **Loop Guard & Bounded Cycles (`app/graph.py`)**:
   - Cyclic critic loops dramatically improve groundedness, but unbounded cycles cause runaway token spend. `CyclicStateGraph` enforces both a critic retry cap (`critic_retries <= 2`) and a hard `max_steps` (`MAX_GRAPH_STEPS=8`) ceiling that forces transition to `Checkpoint`.
3. **Path Traversal Hardening in MCP (`app/mcp_tools.py`)**:
   - `read_workspace_doc` resolves canonical paths via `Path.resolve()` and rejects any path escaping `workspace_root`, preventing `../../etc/passwd` or symlink escapes.
4. **Network Segmentation (`docker-compose.yml`)**:
   - `valkey`, `qdrant`, and `mongodb` live exclusively on `backend` (`internal: true`), completely unreachable from outside Docker. Only `api` bridges `frontend` and `backend`.

> [!IMPORTANT]
> Never bake API keys or MongoDB/Neo4j passwords into `Dockerfile` layers or `ecs-task-definition.json` plain `environment` blocks. Always inject sensitive values at runtime via `.env` locally and AWS Secrets Manager (`secrets` ARN references) in ECS Fargate.

---

## 4. Quick Start: Local Zero-Dependency `--mock` Mode

Run the complete test suite and CLI demos with **zero external installations or API keys**:

```bash
cd projects/capstone_enterprise_agentic_platform

# 1. Run all unit & integration tests (LLM Router, Hybrid RAG+Graph, MCP, Cyclic Graph, Async Jobs)
python3 tests/test_capstone.py

# 2. Run the cyclic LangGraph workflow from CLI in deterministic mock mode
python3 -m app.graph --mock --thread-id demo-1 --query "Calculate our 99.95% SLA downtime budget for 30 days"

# 3. Verify FastAPI Gateway service self-test & RQ worker dry-run
python3 -m app.api --mock
python3 -m app.worker --mock --dry-run
```

---

## 5. Running the Full Production Stack (Docker Compose)

> [!TIP]
> You can test the full containerized architecture (FastAPI + RQ Worker + Valkey + Qdrant + MongoDB) locally even without paid OpenAI/Gemini keys by keeping `MOCK_MODE=true` in `.env`, or switch `MOCK_MODE=false` with real keys / local Ollama.

```bash
cd projects/capstone_enterprise_agentic_platform

# 1. Configure environment variables
cp .env.example .env
# Edit .env with your OPENAI_API_KEY / GEMINI_API_KEY (or keep MOCK_MODE=true)

# 2. Build multi-stage images and boot all 5 services
docker compose up --build -d

# 3. Verify healthcheck and backends
curl -s http://localhost:8000/health | python3 -m json.tool
```

### Example API Calls

```bash
# Synchronous Cyclic LangGraph Chat (with thread resumption)
curl -s -X POST http://localhost:8000/v1/chat/sync \
  -H "Content-Type: application/json" \
  -d '{"query": "How does LangGraph checkpointing work?", "thread_id": "arch-session-1", "user_id": "alice"}' \
  | python3 -m json.tool

# Asynchronous Heavy RAG / Multimodal Job (HTTP 202 Accepted)
curl -i -X POST http://localhost:8000/v1/chat/enqueue \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Analyze this architecture diagram and summarize bottlenecks",
    "user_id": "alice",
    "attachments": [{"kind": "image_url", "source": "https://example.com/arch.png", "mime_type": "image/png"}]
  }'

# Poll Async Job Status
curl -s http://localhost:8000/v1/jobs/<JOB_ID> | python3 -m json.tool

# Invoke MCP Tool Registry via JSON-RPC 2.0
curl -s -X POST http://localhost:8000/v1/mcp/rpc \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}' \
  | python3 -m json.tool
```

---

## 6. Deploying to AWS ECS Fargate

> [!WARNING]
> Before running `deploy_ecs.sh`, ensure your AWS Secrets Manager secrets (`agentic/openai_api_key`, `agentic/redis_url`, `agentic/qdrant_url`, `agentic/mongo_uri`, etc.), IAM roles (`ecsTaskExecutionRole`, `enterpriseAgenticTaskRole`), CloudWatch Log Group (`/ecs/enterprise-agentic-platform`), and ECS Cluster/Service exist in your target AWS region.

```bash
cd projects/capstone_enterprise_agentic_platform

# 1. Validate JSON task definition and shell script syntax
python3 -m json.tool ecs-task-definition.json > /dev/null
bash -n deploy_ecs.sh

# 2. Export target AWS environment and deploy
export AWS_REGION="us-east-1"
export AWS_ACCOUNT_ID="123456789012"
export ECR_REPOSITORY="enterprise-agentic-platform"
export ECS_CLUSTER="agentic-prod-cluster"
export ECS_SERVICE="enterprise-agentic-service"

./deploy_ecs.sh
```

### Post-Deployment Verification Checklist
- Confirm `aws ecs wait services-stable` exited with status `0`.
- Check CloudWatch logs under `/ecs/enterprise-agentic-platform` (`api/*` and `worker/*` streams).
- Hit `https://<your-alb-domain>/health` and confirm HTTP `200 OK` with `"status": "ok"`.
