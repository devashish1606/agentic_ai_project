# Real Project: Distributed Async Multimodal RAG & Vision Queue API

A production-structured **FastAPI + Valkey (`valkey/valkey:8-alpine`) + Scalable Python RQ** service supporting:
1. **Asynchronous RAG Q&A (`POST /chat/enqueue`)** with priority queues (`critical`, `high`, `default`, `low`), idempotency keys, exponential retry backoff, and queue-depth backpressure.
2. **Asynchronous Multimodal Vision Analysis (`POST /vision/enqueue`)** supporting local image uploads (via shared Docker volume—never bloating Valkey RAM with Base64 blobs) or HTTPS URLs, EXIF normalization, OpenAI `512×512` tile cost estimation, and dual-provider OpenAI / Gemini payload builders (plus automatic offline Mock Mode when no API key is set).
3. **Horizontal Worker Scaling (`--scale worker=4`)** with `SIGTERM` warm shutdown and `noeviction` + AOF Valkey persistence.

---

## 📁 Project Files

| File | Purpose |
|---|---|
| [`docker-compose.yml`](docker-compose.yml) | Orchestrates Valkey (`noeviction` + `appendonly yes`), FastAPI `api`, and scalable RQ `worker` replicas |
| [`Dockerfile`](Dockerfile) | Non-root Python 3.11-slim image using exec-form `CMD` for proper `SIGTERM` delivery |
| [`api.py`](api.py) | FastAPI endpoints (`/health`, `POST /chat/enqueue`, `POST /vision/enqueue`, `GET /jobs/{job_id}`) with shared `ConnectionPool` lifespan |
| [`worker.py`](worker.py) | Custom RQ worker entrypoint with DLQ exception logging, preloaded modules for `fork()` CoW, and Darwin `SimpleWorker` safety |
| [`tasks.py`](tasks.py) | RQ tasks (`run_rag_chat`, `run_multimodal_vision`) with live `job.meta` progress updates and OpenAI/Gemini/Mock execution |
| [`multimodal_vision.py`](multimodal_vision.py) | EXIF-safe Base64 Data URI encoder, OpenAI/Gemini vision token cost estimator, and payload builders |
| [`requirements.txt`](requirements.txt) | Pinned dependencies (`fastapi`, `rq`, `redis`, `openai`, `google-genai`, `pillow`) |
| [`.env.example`](.env.example) | Environment configuration template (copy to `.env`) |

---

## 🚀 Setup & Running with Docker Compose

```bash
cd modules/08_async_rag_queues_and_multimodal/project_async_multimodal_rag

# 1. Create your local .env file (works immediately in Mock Mode even without API keys!)
cp .env.example .env

# 2. Build and start Valkey + FastAPI + 3 parallel RQ Workers
docker compose up --build --scale worker=3
```

### Scaling Workers Dynamically

```bash
# Scale up to 6 background workers while API stays online with zero downtime
docker compose up -d --scale worker=6

# Watch live worker logs across all replicas
docker compose logs -f worker

# Inspect Valkey persistence & eviction policy inside the running container
docker exec -it m08_valkey valkey-cli CONFIG GET maxmemory-policy
docker exec -it m08_valkey valkey-cli INFO keyspace
```

---

## 🧪 Complete `curl` Test Suite

### 1. Health Check & Queue Depths
```bash
curl -s http://localhost:8000/health | jq .
```

### 2. Enqueue an Async RAG Chat Job (`HTTP 202 Accepted`)
```bash
RESPONSE=$(curl -s -X POST http://localhost:8000/chat/enqueue \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Why must Valkey use noeviction for RQ queues?",
    "collection": "company_docs",
    "priority": "high",
    "idempotency_key": "demo-req-001"
  }')

echo "$RESPONSE" | jq .
JOB_ID=$(echo "$RESPONSE" | jq -r '.job_id')
```

### 3. Verify Idempotent Deduplication (Same `idempotency_key` Returns Same `job_id`)
```bash
curl -s -X POST http://localhost:8000/chat/enqueue \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Why must Valkey use noeviction for RQ queues?",
    "collection": "company_docs",
    "priority": "high",
    "idempotency_key": "demo-req-001"
  }' | jq .
```

### 4. Poll Job Status & Result
```bash
curl -s "http://localhost:8000/jobs/${JOB_ID}" | jq .
```

### 5. Enqueue a Multimodal Vision Job (Generate a Test PNG & Upload)
```bash
# Generate a quick 1024x1024 sample PNG locally using Python Pillow
python3 -c 'from PIL import Image; Image.new("RGB", (1024, 1024), color=(30, 120, 210)).save("sample_test.png")'

VISION_RES=$(curl -s -X POST http://localhost:8000/vision/enqueue \
  -F "prompt=Describe the dimensions, color, and dominant visual features of this image." \
  -F "detail=high" \
  -F "priority=high" \
  -F "file=@sample_test.png")

echo "$VISION_RES" | jq .
VISION_JOB_ID=$(echo "$VISION_RES" | jq -r '.job_id')

# Poll for vision result + OpenAI 512x512 tile token cost estimate
sleep 1
curl -s "http://localhost:8000/jobs/${VISION_JOB_ID}" | jq .
```

### 6. Test the Vision Token Cost Estimator Directly in Python
```bash
python3 -c '
from multimodal_vision import estimate_vision_tokens
for w, h, d in [(1024, 1024, "high"), (2048, 4096, "high"), (1024, 1024, "low")]:
    print(estimate_vision_tokens(w, h, d))
'
```
