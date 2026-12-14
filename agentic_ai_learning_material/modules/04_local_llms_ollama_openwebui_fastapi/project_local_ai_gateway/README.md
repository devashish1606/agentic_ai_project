# Private Local AI Gateway (Ollama + OpenWebUI + FastAPI)

A production-structured Docker Compose stack exposing:
1. **Ollama** (`:11434`) — Local `llama.cpp` inference server with Flash Attention & quantized KV cache (`q8_0`)
2. **OpenWebUI** (`:3000`) — ChatGPT-style web frontend connected to Ollama over a custom Docker bridge network
3. **FastAPI Gateway** (`:8000`) — Hardened async Python API with pooled `httpx.AsyncClient` connections, exponential-backoff retries, Pydantic v2 validation, and cancellation-aware SSE streaming

---

## Architecture

```mermaid
flowchart LR
    Browser["Browser (:3000)"] --> OpenWebUI["OpenWebUI Container"]
    APIClient["App / curl (:8000)"] --> FastAPI["FastAPI Gateway Container"]
    subgraph Net["Custom Bridge Network: ai_gateway_net"]
        OpenWebUI -->|"http://ollama:11434"| Ollama["Ollama Container (:11434)"]
        FastAPI -->|"http://ollama:11434\n(Pooled httpx.AsyncClient)"| Ollama
    end
    Ollama --> Vol[("local_ai_ollama_data\n/root/.ollama")]
    OpenWebUI --> WebVol[("local_ai_openwebui_data\n/app/backend/data")]
```

---

## 1. Quick Start (Docker Compose)

### Option A: Standard Full-Container Stack (Linux GPU / CPU)
*(On Linux with an NVIDIA GPU, first uncomment the `deploy.resources.reservations.devices` block in `docker-compose.yml`.)*

```bash
cd modules/04_local_llms_ollama_openwebui_fastapi/project_local_ai_gateway

# Build FastAPI Gateway and start Ollama + OpenWebUI + Gateway
docker compose up -d --build

# Watch startup logs and wait for healthchecks
docker compose ps
```

Pull a lightweight model into the persistent `local_ai_ollama_data` volume:
```bash
docker exec -it local-ai-ollama ollama pull llama3.2:3b
```

### Option B: macOS Apple Silicon (Metal GPU Hybrid Mode)
Because Docker Desktop on macOS runs inside a Linux VM without Metal GPU passthrough, run **Ollama natively on macOS** for full Metal speed and point OpenWebUI + FastAPI at `host.docker.internal`:

```bash
# Terminal 1: Start native Ollama with Metal acceleration
ollama serve
ollama pull llama3.2:3b

# Terminal 2: Start OpenWebUI + FastAPI pointing to host Ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434 docker compose up -d --build openwebui fastapi-gateway
```

---

## 2. Accessing OpenWebUI & FastAPI Docs

- **OpenWebUI:** [http://localhost:3000](http://localhost:3000)
- **FastAPI Interactive Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 3. Testing the FastAPI Gateway Endpoints

### Health Check (`/health`)
```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```

### Non-Streaming Chat (`/v1/chat`)
```bash
curl -s -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:3b",
    "messages": [
      {"role": "system", "content": "Answer concisely in 2 sentences."},
      {"role": "user", "content": "Explain why GGUF quantization saves GPU VRAM."}
    ],
    "temperature": 0.2,
    "num_ctx": 4096
  }' | python3 -m json.tool
```

### Server-Sent Events Streaming (`/v1/chat/stream`)
Use `-N` (`--no-buffer`) with `curl` to observe tokens arriving live:
```bash
curl -N -X POST http://localhost:8000/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:3b",
    "messages": [
      {"role": "user", "content": "Write a haiku about local inference."}
    ],
    "temperature": 0.7
  }'
```

---

## 4. Running the FastAPI Gateway Locally (Without Docker)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

OLLAMA_BASE_URL=http://localhost:11434 uvicorn app.main:app --reload --port 8000
```

## 5. Teardown

```bash
# Stop containers while preserving pulled models & OpenWebUI chat history
docker compose down

# Full wipe including persistent volumes
docker compose down -v
```
