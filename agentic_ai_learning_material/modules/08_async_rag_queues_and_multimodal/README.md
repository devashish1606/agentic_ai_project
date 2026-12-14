# Module 08: Async RAG, Distributed Queues (Python RQ & Valkey) & Multimodal Agents

> **Why this module exists:** Naive synchronous RAG endpoints (`POST /chat` blocking for 15–90 seconds while running embeddings, vector search, reranking, and multi-step LLM/vision inference) fail under real production traffic. HTTP gateways time out, Uvicorn worker threads starve, and tail latency explodes. This module teaches you how to decouple heavy AI inference behind **distributed task queues (Python RQ + Valkey/Redis)** and extend your async pipeline to **Multimodal Vision & Document Agents**.

---

## 🗺️ Module Architecture & Learning Map

```mermaid
flowchart LR
    Client["Client (Web / Mobile / CLI)"] -->|"1. POST /chat/enqueue (HTTP 202)"| API["FastAPI Gateway"]
    Client -->|"1b. POST /vision/enqueue (Image + Prompt)"| API
    API -->|"2. HSET + RPUSH (Job Payload)"| Valkey["Valkey / Redis Broker (noeviction + AOF)"]
    API -->|"3. Return job_id + status_url"| Client
    Valkey -->|"4. BLPOP (Blocking Dequeue)"| W1["RQ Worker 1"]
    Valkey -->|"4. BLPOP (Blocking Dequeue)"| W2["RQ Worker N"]
    W1 -->|"5. RAG / Multimodal LLM Call"| LLM["OpenAI / Gemini / Vector DB"]
    W1 -->|"6. HSET result + TTL"| Valkey
    Client -->|"7. GET /jobs/{job_id} (Poll / SSE)"| API
    API -->|"8. HGETALL rq:job:{id}"| Valkey
```

---

## 📚 Lesson Index

| File | Topics Covered | Depth |
|---|---|---|
| [`01_async_rag_and_distributed_queues.md`](01_async_rag_and_distributed_queues.md) | Sync vs Async RAG, Queue System Design (DLQ, Idempotency, Backpressure), Python RQ Internals, Redis vs Valkey (`noeviction`, RDB/AOF), Worker Orchestration (`fork()` CoW, `SIGTERM`), FastAPI Lifespan + `202 Accepted` Enqueue & Polling/PubSub, Horizontal Scaling & Poison-Pill Protection | Beginner → Production Internals |
| [`02_multimodal_agents.md`](02_multimodal_agents.md) | Multimodal Agent Architectures (Early Fusion, Cross-Attention, ViT Patch Adapters), Vision/Audio/Document Tool Agents, Multimodal RAG & ColPali Page-Screenshot Embeddings, Sending Images to LLMs (Base64 vs Pre-Signed URLs, OpenAI 512x512 Tile Math, Gemini `inline_data` & Files API, Structured JSON Extraction) | Beginner → Production Internals |
| [`project_async_multimodal_rag/`](project_async_multimodal_rag/README.md) | **Real Project:** Complete Dockerized FastAPI + Valkey + Scalable Python RQ Worker system supporting async RAG Q&A and multimodal image analysis with OpenAI/Gemini vision payload builders & token cost estimator | Full Production Blueprint |

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:
1. **Diagnose synchronous RAG bottlenecks** using Little's Law ($L = \lambda W$), worker thread-pool saturation math, and HTTP gateway timeout boundaries.
2. **Design reliable distributed queues** with at-least-once delivery semantics, idempotency keys, Dead Letter Queues (DLQs), and backpressure controls.
3. **Configure Valkey / Redis safely for queues** using `appendonly yes` and `maxmemory-policy noeviction` so queued jobs are never silently dropped.
4. **Build and scale FastAPI + Python RQ services** using HTTP `202 Accepted`, lifespan-managed connection pools, multi-queue priority workers, and graceful `SIGTERM` warm shutdowns.
5. **Engineer Multimodal Agents & Vision Pipelines**, calculating exact OpenAI `512x512` tile token costs, choosing between Base64 data URIs and pre-signed URLs / Gemini Files API, and extracting validated JSON from invoices, UI screenshots, and architecture diagrams.

---

## ⚡ Quick Start to the Real Project

```bash
cd modules/08_async_rag_queues_and_multimodal/project_async_multimodal_rag
cp .env.example .env
# Add your OPENAI_API_KEY or GEMINI_API_KEY (or run in built-in mock mode if no key is set)
docker compose up --build --scale worker=3
```

> [!TIP]
> Read [`01_async_rag_and_distributed_queues.md`](01_async_rag_and_distributed_queues.md) first to master the queue mechanics, then [`02_multimodal_agents.md`](02_multimodal_agents.md) for vision/multimodal architectures, and finally trace every line of [`project_async_multimodal_rag/`](project_async_multimodal_rag/README.md).
