# Module 04: Local LLMs with Ollama, OpenWebUI & FastAPI

> **Phase 1 — Local Inference & Private AI Engineering**
> Build, containerize, and scale private LLM infrastructure on your own hardware using `llama.cpp` via **Ollama**, a full-featured **OpenWebUI** frontend, and a production-grade **FastAPI** asynchronous streaming gateway.

---

## Table of Contents

1. [Ollama Overview: Local LLM Runtime Engine](#1-ollama-overview-local-llm-runtime-engine)
2. [Dockerized Environment Setup for LLMs](#2-dockerized-environment-setup-for-llms)
3. [Running Ollama Models with Docker Runner](#3-running-ollama-models-with-docker-runner)
4. [Configuring OpenWebUI with Ollama Backend](#4-configuring-openwebui-with-ollama-backend)
5. [FastAPI Environment Setup & Dependencies](#5-fastapi-environment-setup--dependencies)
6. [Integrating Ollama with FastAPI & Python APIs](#6-integrating-ollama-with-fastapi--python-apis)
7. [Hands-On Project: Private Local AI Gateway](#7-hands-on-project-private-local-ai-gateway)

---

## 1. Ollama Overview: Local LLM Runtime Engine

### Beginner Intuition

Cloud APIs (OpenAI, Anthropic, Gemini) charge per token, send data over the public internet, and can deprecate or silently alter models. **Ollama** solves this by acting like **"Docker for LLMs"**: it packages a model's neural network weights, tokenizer rules, chat prompt template, and runtime parameters into a single local bundle you can pull and run with one command (`ollama run llama3.2`).

Under the hood, Ollama is a Go-based HTTP server, model manager, and process supervisor wrapping **`llama.cpp`** — a highly optimized C/C++ inference engine capable of running large language models on consumer NVIDIA GPUs, AMD ROCm GPUs, Apple Silicon Metal unified memory, or plain CPUs.

Why run LLMs locally?
- **Data Privacy & Compliance:** Patient records, proprietary source code, and financial data never leave your VPC or laptop.
- **Zero Marginal Token Cost:** Once hardware is provisioned, running 100M tokens of batch extraction costs electricity only.
- **Deterministic Model Pinning:** Weights are content-addressed by SHA-256 digest; your prompt behavior will not drift overnight.

### Intermediate Mechanics

#### The `llama.cpp` Engine & GGUF Format
Early `llama.cpp` models used GGML, which required passing CLI flags for vocabulary size, RoPE scaling, and tensor layouts. **GGUF (GPT-Generated Unified Format)** replaced GGML as a single self-describing binary file containing everything needed to load and execute a model.

```text
+-----------------------------------------------------------------------+
|                         GGUF Binary File Layout                       |
+-------------------+-----------------------+---------------------------+
| Header            | Metadata Key-Value    | Tensor Info & Aligned     |
| Magic: "GGUF"     | Pairs (n_kv)          | Weight Data (32B-aligned) |
| Version: 3        | - general.architecture| - token_embd.weight       |
| tensor_count      | - llama.context_length| - blk.0.attn_q.weight     |
| metadata_kv_count | - tokenizer.ggml.*    | - blk.0.ffn_gate.weight   |
|                   | - tokenizer.chat_tmpl | - ...                     |
+-------------------+-----------------------+---------------------------+
```

Because tensor offsets are byte-aligned (typically 32 bytes) inside the file, `llama.cpp` can **`mmap()` (memory-map)** the GGUF file directly into virtual address space rather than copying gigabytes through user-space buffers.

#### Quantization Levels (`Q4_0`, `Q4_K_M`, `Q5_K_M`, `Q8_0`)
Standard training stores weights in 16-bit (`FP16` or `BF16`, 2 bytes per parameter). A 70B parameter model in FP16 needs $70 \times 10^9 \times 2\text{ bytes} = 140\text{ GB}$ of VRAM — far beyond a single consumer GPU. **Quantization** compresses weights into 4-bit, 5-bit, or 8-bit integers while retaining nearly all reasoning quality.

| Quantization | Bits / Weight (avg) | Strategy | Quality vs FP16 | Best Use Case |
|---|---|---|---|---|
| `Q4_0` | ~4.50 | Legacy symmetric block-32 uniform | Noticeable perplexity drop on small models | Ultra-low RAM, legacy hardware |
| `Q4_K_M` | ~4.85 | **K-quant Medium**: mixed precision (Q6_K on critical attention `wv`/`wo` and FFN `w2`, Q4_K elsewhere) | Sweet spot: minimal quality loss (~1% perplexity increase) | **Default production & laptop choice** |
| `Q5_K_M` | ~5.67 | K-quant Medium with 5-bit base + 6-bit critical tensors | Nearly indistinguishable from FP16 | High-accuracy coding / reasoning when VRAM allows |
| `Q8_0` | ~8.50 | 8-bit block-32 linear quantization | Essentially lossless vs FP16 | Evaluation baselines, embeddings, abundant VRAM |

#### VRAM & RAM Sizing Math
Total memory required for inference is **not** just the model file size on disk:

$$\text{Memory}_{\text{total}} = \text{Memory}_{\text{weights}} + \text{Memory}_{\text{KV Cache}} + \text{Memory}_{\text{activations/scratch}} + \text{Overhead}_{\text{CUDA/OS}}$$

For a 8B model in `Q4_K_M` (~4.9 GB weights) with an 8,192-token context window, ~1.0 GB KV cache (FP16), and ~0.8 GB compute buffer + CUDA context:
- **Minimum GPU VRAM** to stay 100% on GPU: $4.9 + 1.0 + 0.8 \approx 6.7\text{ GB}$ (fits comfortably on an 8 GB RTX 4060 or 16 GB Apple Silicon Mac).

#### `Modelfile` Directives
Like a `Dockerfile` builds a container image, an Ollama **`Modelfile`** builds a custom model variant:

```dockerfile
# Base model from Ollama registry or local GGUF path
FROM llama3.2:3b

# Inference runtime parameters
PARAMETER temperature 0.2
PARAMETER num_ctx 8192
PARAMETER num_gpu 99
PARAMETER repeat_penalty 1.1

# Baked system persona
SYSTEM """
You are a strict JSON API extraction assistant. Never invent fields not present in the input.
"""

# Optional: override ChatML/Llama3 template or attach LoRA adapter
# ADAPTER ./lora-adapter.gguf
```

Create and run it with:
```bash
ollama create strict-extractor -f Modelfile
ollama run strict-extractor
```

### Very Advanced / Production Internals

#### Quantization Math & K-Quant Super-Blocks
In basic block-wise symmetric quantization (`Q8_0` / `Q4_0`), weights are partitioned into blocks of $B = 32$ values. A single FP16 scale factor $s$ maps integers $q_i$ back to floating point:

$$w_i \approx s \cdot q_i, \quad s = \frac{\max(|w_{0..B-1}|)}{q_{\max}}$$

**K-quants (`Q4_K_M`)** improve accuracy without exploding bit-width by introducing **double quantization** with **super-blocks of 256 weights** (8 sub-blocks of 32 weights). Each sub-block has its own 6-bit scale $s_j$ and 6-bit minimum $m_j$ (asymmetric affine mapping $w \approx s_j q - m_j$), and those sub-block scales are themselves quantized against a single FP16 super-block scale! Furthermore, the `_M` (Medium) suffix selectively promotes sensitive layers (`attention.wv`, `attention.wo`, `feed_forward.w2`, and `token_embd`) to `Q6_K`.

#### KV Cache Memory Math & Quantized KV Cache
During autoregressive generation, storing Key ($K$) and Value ($V$) tensors avoids recomputing past tokens ($O(N)$ per step instead of $O(N^2)$). For a model using Grouped-Query Attention (GQA):

$$\text{VRAM}_{\text{KV}} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{seq\_len} \times N_{\text{parallel}} \times \text{bytes\_per\_elem}$$

**Concrete Example — Llama-3.1-8B** ($n_{\text{layers}}=32$, $n_{\text{kv\_heads}}=8$, $d_{\text{head}}=128$, FP16 = 2 bytes, single slot $N_{\text{parallel}}=1$):

$$\text{Per token} = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ bytes} = 128\text{ KB/token}$$

At $\text{seq\_len} = 32{,}768$ tokens and $N_{\text{parallel}} = 4$ concurrent slots:

$$128\text{ KB} \times 32{,}768 \times 4 = 16\text{ GiB just for the KV cache!}$$

Two critical Ollama environment variables cut this dramatically in production:
- `OLLAMA_FLASH_ATTENTION=1`: Enables FlashAttention kernels, reducing attention scratch memory from $O(N^2)$ to $O(N)$ and unlocking KV cache quantization.
- `OLLAMA_KV_CACHE_TYPE=q8_0` (or `q4_0`): Quantizes KV cache tensors in half or a quarter of the VRAM (`q8_0` cuts KV cache by ~50% with negligible accuracy loss).

#### GPU Offloading, `mmap()`, and Memory-Bandwidth Bottlenecks
- **Layer Offloading (`num_gpu`):** If a 32-layer model needs 14 GB VRAM but you have an 8 GB GPU, Ollama offloads ~18 transformer layers to VRAM and keeps 14 layers in system RAM. Token latency drops sharply because every token must stream activations over the PCIe bus (32–64 GB/s) and run matrix multiplications on CPU DDR5 (~80 GB/s) rather than GPU HBM/GDDR6 (500–3,000 GB/s).
- **Roofline Model:**
  - **Prefill phase** (processing the prompt): High arithmetic intensity (matrix-matrix multiplication, BLAS GEMM) — **compute-bound** (FLOPS).
  - **Decode phase** (generating 1 token at a time): Arithmetic intensity $\approx 1\text{ FLOP/byte}$ (matrix-vector multiplication, GEMV) — **memory-bandwidth bound**. Reading a 5 GB `Q4_K_M` model per token on a 500 GB/s GPU caps raw speed at $\le 100\text{ tok/s}$ regardless of Tensor Core FLOPS.

```mermaid
flowchart LR
    subgraph Client["Caller / API"]
        Req["HTTP Request (Prompt + Options)"]
    end

    subgraph OllamaServer["Ollama Go Daemon (:11434)"]
        Scheduler["Slot Scheduler (OLLAMA_NUM_PARALLEL)"]
        Modelfile["Modelfile Manifest + Chat Template"]
    end

    subgraph LlamaCPP["llama.cpp Runner Process"]
        MMAP["mmap() GGUF Weights"]
        GPU["GPU VRAM: Offloaded Layers + KV Cache"]
        CPU["Host RAM + CPU AVX2/NEON: Spillover Layers"]
    end

    Req --> Scheduler
    Modelfile --> Scheduler
    Scheduler --> MMAP
    MMAP -->|"num_gpu layers"| GPU
    MMAP -->|"Remaining layers"| CPU
    GPU <-->|"PCIe Activation Transfer (if partial offload)"| CPU
```

> [!TIP]
> **Production Rule of Thumb:** Always size your model quantization so **100% of layers + full KV cache** fit inside GPU VRAM (or Apple Silicon unified memory). Partial CPU offloading cuts generation speed by 5x–15x.

---

## 2. Dockerized Environment Setup for LLMs

### Beginner Intuition

Running LLM engines directly on a host OS pollutes system Python, CUDA toolkits, and shared libraries. **Docker** packages the runtime (`ollama/ollama`, FastAPI, OpenWebUI) into isolated, repeatable containers so that "works on my laptop" translates cleanly to a cloud GPU VM.

### Intermediate Mechanics

#### NVIDIA GPU Containers (Linux)
Docker containers share the host Linux kernel, meaning they do not automatically see GPU devices. You must install the **NVIDIA Container Toolkit** (`nvidia-ctk`) on the host and pass GPU reservations to Docker:

```bash
# Verify NVIDIA Container Toolkit works
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

In `docker-compose.yml`, modern Compose uses the `deploy.resources.reservations.devices` block:
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

#### The Apple Silicon (Metal Mac) Caveat
> [!WARNING]
> **Critical Mac Architecture Caveat:** Docker Desktop on macOS runs containers inside a **Linux VM** (via Apple `Virtualization.framework`). Linux containers **cannot** access macOS **Metal (MPS)** GPU drivers! If you run `ollama/ollama` inside Docker on a Mac, it falls back to **CPU-only x86/ARM emulation inside the VM**, running 10x–30x slower and consuming massive RAM.

**How to handle macOS vs Linux cleanly:**
1. **macOS (Apple Silicon) Dev Pattern:** Install Ollama natively on macOS (`brew install ollama && ollama serve`) so it uses Metal unified memory at full speed, while running OpenWebUI and FastAPI in Docker pointing to `http://host.docker.internal:11434`.
2. **Linux / Cloud GPU (or CPU CI) Pattern:** Run Ollama itself as a Docker container with `--gpus all` (or CPU fallback) on a shared Docker bridge network where containers talk to `http://ollama:11434`.

#### Persistent Volumes & Memory Limits
Never store pulled models inside a container's ephemeral writable layer—deleting the container wipes multi-gigabyte weights! Mount `/root/.ollama` to a **named Docker volume**:
- `ollama_data:/root/.ollama`
- Set `mem_limit` / `deploy.resources.limits.memory` carefully, and increase `shm_size` (e.g., `2g`) for multi-process inference frameworks (vLLM/TGI/PyTorch DataLoader).

### Very Advanced / Production Internals

#### How `nvidia-container-runtime` Works Under the Hood
When Docker creates a GPU-enabled container, the OCI runtime calls the `nvidia-container-runtime` prestart hook before the entrypoint executes:
1. It reads `NVIDIA_VISIBLE_DEVICES` and `NVIDIA_DRIVER_CAPABILITIES` (`compute,utility`).
2. It bind-mounts host character device nodes (`/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`) into the container's `/dev` namespace.
3. It bind-mounts host user-space driver shared objects (`libcuda.so`, `libnvidia-ml.so`) directly into the container's `/usr/lib/x86_64-linux-gnu/` and runs `ldconfig`.

This is why **only the NVIDIA kernel driver** needs to match the host; the container brings its own CUDA toolkit user-space libraries (`libcudart`, `cublas`).

#### Cgroups v2 Page Cache & OOM Killer Traps
Inside a Linux container with `memory.max = 16G`, the Linux kernel counts **anonymous heap + file-backed page cache (`mmap`ed GGUF pages)** against the container's cgroup memory budget!
- If an 11 GB GGUF is `mmap()`ed with `OLLAMA_MAX_LOADED_MODELS=2` inside a 16 GB cgroup limit, loading a second model triggers heavy page thrashing or an immediate kernel **OOM Kill (`SIGKILL`, exit code 137)**—even if `free -h` on the host shows spare RAM.
- Mitigation: Set `OLLAMA_NOPRUNE` / `OLLAMA_MAX_LOADED_MODELS=1` on memory-constrained containers, size `mem_limit` to `>= 1.5x` peak model+KV footprint, and configure `ulimits.memlock: -1` if using `mlock`.

```mermaid
flowchart TB
    subgraph MacHost["macOS Apple Silicon Host"]
        direction TB
        MacNative["Native Ollama Process (Metal GPU Unified Memory)"]
        subgraph MacVM["Docker Desktop Linux VM (No Metal Passthrough)"]
            MacWebUI["OpenWebUI Container"]
            MacAPI["FastAPI Container"]
        end
        MacWebUI -->|"host.docker.internal:11434"| MacNative
        MacAPI -->|"host.docker.internal:11434"| MacNative
    end

    subgraph LinuxHost["Linux Production Host + NVIDIA GPU"]
        direction TB
        NVIDIADriver["Host Kernel nvidia.ko + /dev/nvidia0"]
        subgraph BridgeNet["Custom Docker Bridge Network"]
            LinOllama["Ollama Container (--gpus all)"]
            LinWebUI["OpenWebUI Container"]
            LinAPI["FastAPI Container"]
        end
        NVIDIADriver -.->|"OCI prestart hook bind-mount"| LinOllama
        LinWebUI -->|"http://ollama:11434"| LinOllama
        LinAPI -->|"http://ollama:11434"| LinOllama
    end
```

---

## 3. Running Ollama Models with Docker Runner

### Beginner Intuition

Once Docker is ready, running Ollama in a container takes two steps: start the Ollama background server container, then tell it to pull and run a model.

### Intermediate Mechanics

#### CPU vs NVIDIA GPU `docker run`
```bash
# CPU-only container (works on any OS; slower inference)
docker run -d \
  --name ollama \
  -p 11434:11434 \
  -v ollama_data:/root/.ollama \
  ollama/ollama:latest

# NVIDIA GPU-accelerated container (Linux with nvidia-container-toolkit)
docker run -d \
  --gpus all \
  --name ollama \
  -p 11434:11434 \
  -v ollama_data:/root/.ollama \
  -e OLLAMA_KEEP_ALIVE=10m \
  -e OLLAMA_FLASH_ATTENTION=1 \
  ollama/ollama:latest
```

#### Pulling, Listing, and Running Models
```bash
# Pull weights without starting an interactive session
docker exec ollama ollama pull llama3.2:3b

# List locally cached models and sizes
docker exec ollama ollama list

# Interactive chat inside the container
docker exec -it ollama ollama run llama3.2:3b
```

#### Docker Desktop Model Runner vs Ollama Container
Docker Desktop (v4.40+ on Apple Silicon / Windows) introduced **Docker Model Runner (`docker model`)**:
- **Docker Model Runner:** Runs `llama.cpp` directly on the **host OS** (gaining native Apple Metal GPU acceleration on macOS!) while exposing an OpenAI-compatible API to containers at `http://model-runner.docker.internal/engines/llama.cpp/v1` and pulling OCI-packaged models from Docker Hub (`ai/llama3.2`).
- **Ollama Container (`ollama/ollama`):** Portable across Linux, Kubernetes, ECS, and Compose with Ollama's rich `/api/*` + `/v1/*` endpoints, `Modelfile` builds, and widespread ecosystem SDK support.

#### Container Healthchecks
> [!IMPORTANT]
> Official `ollama/ollama` images are minimal and **do not ship `curl` or `wget`** by default! Using `curl -f http://localhost:11434` in a Docker `HEALTHCHECK` will fail silently and mark the container `unhealthy`, blocking dependent `service_healthy` services forever.

Use the built-in `ollama` CLI binary itself as the healthcheck probe:
```yaml
healthcheck:
  test: ["CMD-SHELL", "ollama list >/dev/null 2>&1 || exit 1"]
  interval: 10s
  timeout: 5s
  retries: 5
  start_period: 15s
```

### Very Advanced / Production Internals

#### Model Lifecycle: `OLLAMA_KEEP_ALIVE` & LRU Eviction
By default, Ollama keeps a loaded model pinned in VRAM/RAM for **`5m` (`OLLAMA_KEEP_ALIVE=5m`)** after the last request completes, then unloads it to reclaim memory.
- **Cold start:** Reading a 5 GB GGUF from NVMe SSD into page cache and transferring tensors to GPU VRAM adds **1.5s–8s** to Time-To-First-Token (TTFT).
- **Pinning:** In latency-sensitive production gateways serving one primary model, set `OLLAMA_KEEP_ALIVE=-1` (keep loaded indefinitely) or pass `"keep_alive": -1` per API call.
- **Multi-model eviction:** When `OLLAMA_MAX_LOADED_MODELS` (default: `3 * num_gpus` or `3`) is exceeded or VRAM is insufficient for a newly requested model, Ollama evicts the Least Recently Used (LRU) loaded model runner subprocess.

#### Content-Addressable Blob Storage
Inside `/root/.ollama/models/`, Ollama mirrors OCI registry architecture:
- `manifests/registry.ollama.ai/library/<model>/<tag>`: JSON manifest listing layer media types (`application/vnd.ollama.image.model`, `.template`, `.system`, `.params`) and SHA-256 digests.
- `blobs/sha256-<digest>`: Immutable deduplicated binary blobs. Creating 10 custom `Modelfile` personas from `FROM llama3.2:3b` duplicates **0 bytes** of model weights.

```mermaid
sequenceDiagram
    autonumber
    participant Compose as Docker Compose
    participant Ollama as Ollama Container (:11434)
    participant Disk as Volume (/root/.ollama)
    participant VRAM as GPU VRAM

    Compose->>Ollama: Start container (ollama serve)
    loop Every 10s
        Compose->>Ollama: Healthcheck (ollama list)
        Ollama-->>Compose: Exit 0 (Healthy)
    end
    Compose->>Ollama: Start FastAPI & OpenWebUI (depends_on: service_healthy)
    Note over Ollama,Disk: First request triggers model load
    Ollama->>Disk: Read manifest + mmap() sha256-* GGUF blob
    Disk-->>VRAM: Offload layers + allocate KV cache
    Ollama-->>Compose: Warm inference (TTFT < 150ms)
    Note over Ollama,VRAM: Idle > OLLAMA_KEEP_ALIVE (e.g. 5m)
    Ollama->>VRAM: Terminate runner subprocess & free VRAM
```

---

## 4. Configuring OpenWebUI with Ollama Backend

### Beginner Intuition

CLI chats (`ollama run`) are great for testing, but non-technical users and prompt engineers need a rich browser UI with conversation history, markdown/code rendering, file uploads, and model switching. **OpenWebUI** provides a polished ChatGPT-style web application that connects directly to your local Ollama server.

### Intermediate Mechanics

#### OpenWebUI Architecture
OpenWebUI (`ghcr.io/open-webui/open-webui:main`) runs as a self-contained web service combining:
- **Frontend:** SvelteKit SPA served with WebSocket / SSE streaming support.
- **Backend:** Python FastAPI server managing authentication, prompt presets, tools, and LLM proxying.
- **Persistence & Built-in RAG:** SQLite (default at `/app/backend/data/webui.db`, or PostgreSQL via `DATABASE_URL`) plus an embedded vector store (ChromaDB) for document uploads.

#### `OLLAMA_BASE_URL`: `host.docker.internal` vs Shared Bridge Network
Choosing the right `OLLAMA_BASE_URL` depends entirely on *where* Ollama is running:

| Deployment Topology | Where Ollama Runs | `OLLAMA_BASE_URL` inside OpenWebUI Container |
|---|---|---|
| **Full Compose Stack (Linux / CPU)** | Docker service named `ollama` on same custom bridge network | `http://ollama:11434` |
| **Hybrid Mac (Apple Silicon)** | Native macOS process (`ollama serve`) using Metal GPU | `http://host.docker.internal:11434` |
| **Linux Host Native + Container UI** | Native `systemd` Ollama on Linux host | `http://host.docker.internal:11434` (requires `extra_hosts: ["host.docker.internal:host-gateway"]`) |

#### Essential Environment Variables (Auth, Volumes, RAG)
```yaml
environment:
  - OLLAMA_BASE_URL=http://ollama:11434
  - WEBUI_AUTH=true                    # Require login; false disables auth for local single-user dev
  - WEBUI_SECRET_KEY=${WEBUI_SECRET_KEY:-change-me-in-prod}
  - ENABLE_SIGNUP=false                # Lock registration after creating initial admin account
  - RAG_EMBEDDING_ENGINE=ollama        # Use local Ollama embeddings (e.g., nomic-embed-text)
  - RAG_EMBEDDING_MODEL=nomic-embed-text
  - CHUNK_SIZE=1000
  - CHUNK_OVERLAP=150
volumes:
  - openwebui_data:/app/backend/data
```

### Very Advanced / Production Internals

#### Docker Bridge DNS vs Default `bridge` Network
Containers launched without an explicit network attach to Docker's legacy `bridge` (`docker0`), which **does NOT provide automatic DNS resolution by service name**—containers can only reach each other by IP or deprecated `--link`. Creating a **user-defined bridge network** in Compose activates Docker's embedded DNS server at `127.0.0.11` inside every container's `/etc/resolv.conf`, enabling `http://ollama:11434` to resolve dynamically even if container IPs rotate on restart.

#### Reverse Proxy Streaming & Database Scaling Pitfalls
1. **SSE/WebSocket Buffering:** Placing Nginx or AWS ALB in front of OpenWebUI with default proxy buffering causes streamed tokens to stall until a 4 KB–8 KB buffer fills. Always set `proxy_buffering off;` and `X-Accel-Buffering: no`.
2. **SQLite Lock Contention:** Under concurrent multi-user teams (>10 active users), SQLite WAL writes (`webui.db`) hit `database is locked` errors. Point `DATABASE_URL=postgresql://...` and `VECTOR_DB=qdrant` to external services, and pin `WEBUI_SECRET_KEY` identically across replicas so JWT sessions remain valid.

```mermaid
flowchart LR
    User["User Browser (:3000)"] -->|"HTTP + SSE/WebSocket"| OpenWebUI["OpenWebUI Container"]
    subgraph CustomBridge["Custom Docker Bridge Network (DNS: 127.0.0.11)"]
        OpenWebUI -->|"1. Auth & Chat History"| DataVol[("openwebui_data\n/app/backend/data")]
        OpenWebUI -->|"2. Custom Bridge DNS\nhttp://ollama:11434"| OllamaSvc["Ollama Container (:11434)"]
    end
    OpenWebUI -.->|"OR Hybrid Mac Metal Mode\nhost.docker.internal:11434"| MacOllama["Native Host Ollama (Metal)"]
```

---

## 5. FastAPI Environment Setup & Dependencies

### Beginner Intuition

OpenWebUI is for human chat, not for your software applications. When your SaaS backend, Slack bot, or agentic workflow needs to call a local LLM, you build an **API Gateway** with **FastAPI**. A dedicated FastAPI layer sits in front of Ollama to enforce API keys, validate JSON schemas with Pydantic, inject system prompts, mask PII, and retry transient errors.

### Intermediate Mechanics

#### ASGI vs WSGI
- **WSGI (Flask, Django sync):** One request occupies an OS thread or worker process until the response finishes. If an LLM takes 15 seconds to stream 500 tokens, 4 Gunicorn sync workers can only serve **4 concurrent streaming users**—the 5th user blocks in a TCP accept queue.
- **ASGI (FastAPI + Uvicorn):** Runs on Python's `asyncio` event loop. While waiting on network I/O from Ollama (`await client.post(...)` or `async for chunk`), the event loop switches freely to thousands of other in-flight requests on a single thread.

#### Uvicorn, Pydantic v2, and `lifespan` Hooks
Modern FastAPI uses the **`lifespan` async context manager** (replacing deprecated `@app.on_event("startup")`) to initialize shared resources **once** at startup and close them gracefully at shutdown—specifically a single shared **`httpx.AsyncClient`** connection pool.

```python
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize ONE pooled AsyncClient for the entire worker process
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=100)
    timeout = httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)
    app.state.http_client = httpx.AsyncClient(
        base_url="http://ollama:11434",
        limits=limits,
        timeout=timeout,
    )
    yield
    # Shutdown: drain and close TCP connections cleanly
    await app.state.http_client.aclose()

app = FastAPI(title="Local AI Gateway", lifespan=lifespan)
```

### Very Advanced / Production Internals

#### Why Per-Request `httpx.AsyncClient()` Breaks at Scale
Instantiating `async with httpx.AsyncClient() as client:` inside every route handler:
1. Performs a fresh TCP 3-way handshake (+ TLS handshake if proxied) on every LLM call.
2. Leaves closed sockets in kernel `TIME_WAIT` for 60s, risking ephemeral port exhaustion under load.
3. Disables HTTP/1.1 persistent keep-alive pooling.

#### `httpx.Timeout` Semantics for Streaming LLMs
Notice how `httpx.Timeout(connect=5.0, read=120.0, ...)` behaves during streaming:
- `connect=5.0`: Fail fast if Ollama is unreachable.
- `read=120.0`: Maximum silence **between consecutive bytes/chunks** from Ollama—**NOT** the total stream duration! A cold model load or long prompt prefill might take 30s before the first token arrives (TTFT), while a 2,000-token stream might take 90s total. Setting `read` too low (e.g. `10.0`) prematurely kills valid cold-start requests; setting `read=None` risks hung zombie coroutines if Ollama crashes mid-generation.

#### Worker Sizing (`uvicorn` + `uvloop`)
Run Uvicorn with `uvloop` (Cython wrapper around `libuv`, 2x–4x faster than stdlib `asyncio`) and `httptools`:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2 --loop uvloop --http httptools
```
Because FastAPI here is purely an I/O-bound proxy (Ollama does the heavy compute), **1–2 Uvicorn workers** easily handle hundreds of concurrent SSE streams, whereas spawning 16 workers wastes RAM duplicating Python interpreters and breaks in-memory rate limiters unless backed by Redis.

```mermaid
flowchart TB
    Clients["100+ Concurrent Clients"] -->|"HTTP / SSE"| Uvicorn["Uvicorn ASGI Server (uvloop Event Loop)"]
    subgraph FastAPIProcess["FastAPI Worker Process"]
        Lifespan["lifespan() Startup/Shutdown"]
        Pydantic["Pydantic v2 Schema Validation"]
        Pool["Shared httpx.AsyncClient Connection Pool\n(max_connections=100, keepalive=20)"]
    end
    Uvicorn --> Pydantic --> Pool
    Lifespan -.->|"Creates & closes once"| Pool
    Pool -->|"Reused Keep-Alive TCP Sockets"| Ollama["Ollama (:11434)"]
```

---

## 6. Integrating Ollama with FastAPI & Python APIs

### Beginner Intuition

Ollama exposes HTTP endpoints you can call directly from Python. Instead of dumping a huge 10-second pause while waiting for an entire paragraph to finish, streaming sends each word/token to the user the millisecond it is generated—using **Server-Sent Events (SSE)**.

### Intermediate Mechanics

#### Native Ollama Endpoints vs OpenAI-Compatible Endpoint
Ollama gives you two API styles on the same port (`11434`):

1. **Native `/api/chat` (Recommended for Ollama-specific features):**
   - Accepts `messages` (`system`, `user`, `assistant`, `tool`), `options` (`temperature`, `num_ctx`, `num_predict`), `keep_alive`, and `format` (`"json"` or a full JSON Schema object!).
   - Streams **NDJSON** (Newline-Delimited JSON), where each line is a complete JSON object ending with `{"done": true, "eval_count": ..., "eval_duration": ...}`.
2. **Native `/api/generate`:**
   - Raw single-prompt completion without chat template wrapping (useful with `raw: true` or Fill-In-the-Middle code completion).
3. **OpenAI-Compatible `/v1/chat/completions`:**
   - Drop-in replacement so the official `openai` Python SDK works against local Ollama by setting `base_url="http://localhost:11434/v1"` and `api_key="ollama"`.

#### SSE Streaming in FastAPI (`StreamingResponse`)
Standard browser `EventSource` and frontend AI SDKs expect **Server-Sent Events (`text/event-stream`)**, formatted as `data: <payload>\n\n`, terminating with `data: [DONE]\n\n`. Our FastAPI gateway reads Ollama's NDJSON stream line by line (`response.aiter_lines()`) and yields formatted SSE frames via `StreamingResponse`.

#### Concurrency Tuning (`OLLAMA_NUM_PARALLEL` & `OLLAMA_MAX_QUEUE`)
- `OLLAMA_NUM_PARALLEL` (default: `1` or auto-sized `1`/`4` depending on VRAM): Maximum concurrent requests a single loaded model executes simultaneously via continuous batching.
- `OLLAMA_MAX_QUEUE` (default: `512`): Maximum queued requests waiting for a slot before Ollama immediately returns HTTP `503 Server Busy`.

### Very Advanced / Production Internals

#### Backpressure & Client-Disconnect Cancellation
What happens if a user closes their browser tab 2 seconds into a 4,000-token response?
- If your FastAPI generator keeps reading Ollama without checking client state, Ollama continues burning GPU cycles for minutes on a dead connection!
- In `StreamingResponse`, when the client closes the TCP socket, Starlette/Uvicorn stops pulling from the async generator and triggers **`GeneratorExit` / `asyncio.CancelledError`** inside the generator—provided you wrap your `async with client.stream(...)` **inside** the async generator function itself (using `try ... finally:`) and pass `request.is_disconnected()` checks if needed. Closing the `httpx` stream sends a TCP `FIN/RST` to Ollama, causing `llama.cpp` to **abort decoding on the very next token** and immediately free the parallel slot!

#### Slot Memory Multiplication & Structured Output GBNF
- **Memory Impact of `OLLAMA_NUM_PARALLEL`:** Setting `OLLAMA_NUM_PARALLEL=4` pre-allocates KV cache for 4 independent contexts simultaneously ($4\times$ KV VRAM). If `num_ctx=8192` and `OLLAMA_NUM_PARALLEL=4`, `llama.cpp` allocates a unified 32,768-token KV buffer on model load!
- **Grammar-Constrained Decoding (`format`):** When passing a JSON Schema to Ollama's `format` parameter, `llama.cpp` compiles it into a **GBNF (GGML BNF) pushdown automaton**. Before sampling each token, invalid vocabulary logits are masked to $-\infty$, mathematically guaranteeing 100% schema-valid JSON without post-hoc retry loops.

#### Latency Budgeting (TTFT vs ITL)
Track Ollama's built-in nanosecond telemetry returned in the final NDJSON chunk:
- **Prefill Throughput (tok/s):** $\frac{\text{prompt\_eval\_count}}{\text{prompt\_eval\_duration} / 10^9}$
- **Decode Throughput (tok/s):** $\frac{\text{eval\_count}}{\text{eval\_duration} / 10^9}$
- **Inter-Token Latency (ITL):** $\approx 1 / \text{Decode Throughput}$ (human reading speed is ~5 tok/s; great UX targets $>25\text{ tok/s}$).

```mermaid
sequenceDiagram
    autonumber
    participant Client as Browser / App Client
    participant FastAPI as FastAPI Gateway (/v1/chat/stream)
    participant Pool as httpx.AsyncClient
    participant Ollama as Ollama Slot Scheduler (NUM_PARALLEL=2)

    Client->>FastAPI: POST /v1/chat/stream (Prompt + Model)
    FastAPI->>FastAPI: Validate with Pydantic v2
    FastAPI->>Pool: stream("POST", "/api/chat", json=...)
    Pool->>Ollama: Acquire Parallel Slot #1
    loop Token Generation (NDJSON -> SSE)
        Ollama-->>Pool: {"message":{"content":"Hello"},"done":false}\n
        Pool-->>FastAPI: aiter_lines() yields token
        FastAPI-->>Client: data: {"delta":"Hello","done":false}\n\n
    end
    alt Normal Completion
        Ollama-->>Pool: {"done":true,"eval_count":42,"eval_duration":...}
        FastAPI-->>Client: data: {"done":true,"usage":{...}}\n\n
        FastAPI-->>Client: data: [DONE]\n\n
    else Client Disconnects Early
        Client--xFastAPI: TCP FIN (Tab Closed)
        FastAPI--xPool: GeneratorExit closes httpx stream
        Pool--xOllama: Upstream socket closed -> abort decode & release Slot #1
    end
```

---

## 7. Hands-On Project: Private Local AI Gateway

Put every concept from this module into practice in [`project_local_ai_gateway/`](project_local_ai_gateway/):
- **Custom Docker Bridge Network** (`ai_gateway_net`) with service-name DNS
- **Ollama** with persistent `ollama_data` volume, Flash Attention, and CLI healthcheck
- **OpenWebUI** pre-wired to Ollama with persistent `openwebui_data` volume
- **FastAPI Gateway** featuring `lifespan` connection pooling, exponential-backoff retries on transient `502`/`503`/`ConnectError`, non-streaming `/v1/chat`, and cancellation-safe SSE `/v1/chat/stream`.

👉 Proceed to [`project_local_ai_gateway/README.md`](project_local_ai_gateway/README.md) to boot the full stack!
