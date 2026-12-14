# 01. Async RAG & Distributed Queues (Python RQ, Valkey/Redis & FastAPI)

> **Module 08 — Part 1:** Turning slow, timeout-prone synchronous RAG pipelines into resilient, horizontally scalable asynchronous systems backed by Valkey/Redis and Python RQ.

---

## Table of Contents
1. [Sync vs Async in RAG Architectures](#1-sync-vs-async-in-rag-architectures)
2. [Introduction to Queues System Design for Async Setup](#2-introduction-to-queues-system-design-for-async-setup)
3. [Python RQ Setup & Distributed Queues Internals](#3-python-rq-setup--distributed-queues-internals)
4. [Setting up Redis and Valkey with Docker](#4-setting-up-redis-and-valkey-with-docker)
5. [Worker Orchestration with Python RQ](#5-worker-orchestration-with-python-rq)
6. [FastAPI Endpoints Setup for Chat Queue](#6-fastapi-endpoints-setup-for-chat-queue)
7. [Asynchronous Message Enqueueing with FastAPI](#7-asynchronous-message-enqueueing-with-fastapi)
8. [FastAPI Polling & Dequeuing Messages from Async Queues](#8-fastapi-polling--dequeuing-messages-from-async-queues)
9. [Running & Scaling Worker Nodes for Background Processing](#9-running--scaling-worker-nodes-for-background-processing)

---

## 1. Sync vs Async in RAG Architectures

### Beginner Intuition
Imagine walking into a busy coffee shop where there is only **one** barista and **no ticket system**. You order a complex pour-over coffee that takes 4 minutes to brew. In a **synchronous** coffee shop, you stand directly at the cash register for the entire 4 minutes while the cashier brews your coffee. Nobody behind you can even place an order, and people at the back of the line get frustrated and walk out after 60 seconds.

Now imagine an **asynchronous** coffee shop:
1. You pay at the register (**FastAPI HTTP endpoint**) and immediately get a **numbered receipt** (`job_id`, e.g., `#42`) in 20 milliseconds.
2. The cashier puts your order slip on a rail (**Valkey / Redis Queue**).
3. Three baristas (**RQ Workers**) pick slips off the rail in parallel and brew drinks in the back.
4. You check the pickup screen (**Polling `GET /jobs/42`** or listening via **SSE/WebSocket**) and grab your coffee when it is ready.

A single RAG + Agentic request is just like that 4-minute pour-over:
- Query rewriting / HyDE LLM call: `1–3 s`
- Embedding generation + Vector DB search + Cross-Encoder reranking: `0.5–4 s`
- Multi-step agent tool calls + Vision/PDF parsing + Final LLM synthesis: `5–45 s`

### Intermediate Mechanics: Why Synchronous RAG Breaks in Production

```mermaid
sequenceDiagram
    autonumber
    participant C as Client Browser
    participant LB as Load Balancer / ALB (60s Timeout)
    participant API as FastAPI / Uvicorn (4 Workers)
    participant RAG as Vector DB + LLM Provider

    rect rgb(255, 235, 235)
    Note over C,RAG: Synchronous Failure Mode
    C->>LB: POST /chat (Query)
    LB->>API: Forward Request (Holds TCP Socket)
    API->>RAG: Embed + Retrieve + Rerank + LLM (65s)
    Note over LB: At t=60s ALB hits idle_timeout!
    LB-->>C: 504 Gateway Timeout
    Note over API: Uvicorn worker STILL blocked for 5 more seconds, wasting tokens!
    RAG-->>API: LLM finishes at t=65s (Client already gone)
    end
```

Three concrete failure modes hit synchronous RAG services under load:
1. **HTTP Gateway & Reverse Proxy Timeouts:**
   - AWS Application Load Balancer (ALB) defaults to `60s` idle timeout.
   - Cloudflare proxies enforce a hard `100s` HTTP response timeout (non-enterprise).
   - API Gateway (AWS REST API) has a hard **`29s`** integration timeout!
   - Even if your RAG pipeline averages `8s`, a cold LLM provider spike or 3-step agent loop easily exceeds `30s`, causing `504 Gateway Timeout` errors while your backend still pays for the LLM tokens.
2. **Thread / Event-Loop Starvation:**
   - If you run blocking Python calls (`requests.post`, `pypdf`, `sentence_transformers`) inside `async def` routes, you freeze the **entire asyncio event loop** of that Uvicorn process—even `/health` probes time out, causing Kubernetes/ECS to kill and restart the container!
   - Even with `def` routes (which FastAPI offloads to AnyIO's 40-thread pool), 40 concurrent slow RAG requests saturate the thread pool, and incoming requests stall in the OS `listen()` backlog.
3. **P99 Tail Latency Explosion:**
   - LLM provider latency is heavily right-skewed (log-normal / Pareto tail). While P50 might be `3.2s`, P99 is often `28s–60s` due to rate-limit retries (`429`) or long reasoning outputs.

### Very Advanced / Production Internals: Little's Law & Async Queues vs SSE Streaming

By **Little's Law** from queueing theory:

$$L = \lambda \times W$$

Where:
- $L$ = average number of concurrent in-flight requests occupying your API server
- $\lambda$ = arrival rate (requests per second, RPS)
- $W$ = average processing time per request (seconds)

Suppose your FastAPI container has 4 Uvicorn workers with 40 threads each ($C_{\max} = 160$ concurrent sync slots), and average RAG + Vision latency is $W = 16\text{ s}$:
- At just $\lambda = 10\text{ RPS}$, $L = 10 \times 16 = 160$ — **100% saturated**.
- At $\lambda = 12\text{ RPS}$, queue wait time grows unboundedly ($\rho = \lambda / \mu > 1$, where $\mu = C_{\max}/W$), causing cascading `503`/`504` failures.

By switching to **Async Enqueueing** ($W_{\text{api}} \approx 0.015\text{ s}$ to validate Pydantic and `RPUSH` to Valkey):
- At $\lambda = 1000\text{ RPS}$, $L_{\text{api}} = 1000 \times 0.015 = 15$ concurrent sockets — **less than 10% capacity**.

#### Decision Matrix: Async Queue (`202 Accepted`) vs SSE Streaming (`text/event-stream`)

| Dimension | SSE Streaming (`text/event-stream`) | Distributed Async Queue (`202 Accepted` + Worker) |
|---|---|---|
| **Best Use Case** | Interactive 1-turn chat where Time-To-First-Token (TTFT) < 2s matters | Multi-step RAG, PDF/Image ingestion, batch jobs, deep research agents (>15s), webhook callbacks |
| **Connection Lifetime** | Long-lived open TCP socket per user (consumes file descriptors & LB connections) | Short-lived 15ms HTTP POST + lightweight polling or PubSub push |
| **Client Disconnect Survival** | Often aborts mid-generation; hard to resume after mobile network drop | Job completes reliably in background; client can reconnect & fetch `job_id` anytime |
| **Retries & Backpressure** | No built-in retry if worker crashes mid-stream | Native broker retries, exponential backoff, DLQ, and worker auto-scaling |
| **Hybrid Pattern** | **Best of Both Worlds:** Enqueue job via RQ, worker streams tokens to a Redis Pub/Sub channel (`stream:{job_id}`), FastAPI exposes `GET /stream/{job_id}` SSE endpoint! |

> [!TIP]
> **Rule of Thumb:** If `P95 latency > 10s`, or if the work involves external webhooks, retries, PDF/vision parsing, or must survive a browser refresh, **use an Async Queue**. If you need live token-by-token typing, pair an Async Queue with **Redis Pub/Sub → SSE**.

---

## 2. Introduction to Queues System Design for Async Setup

### Beginner Intuition
A distributed queue system has three distinct actors:
1. **Producer (FastAPI API):** Takes user requests, validates them, drops a structured "job ticket" into the queue, and replies immediately.
2. **Broker (Valkey / Redis):** A fast, in-memory mailbox that stores pending tickets, tracks which worker owns which ticket, and stores the final result.
3. **Consumer / Worker (Python RQ Worker):** Independent background processes (often on separate machines or containers) that watch the mailbox, run the slow RAG/LLM code, and write the answer back to the broker.

### Intermediate Mechanics: Topology & Job Lifecycle States

```mermaid
stateDiagram-v2
    [*] --> queued: "Producer calls queue.enqueue()"
    queued --> started: "Worker pops job via BLPOP"
    started --> finished: "Task returns result (stored for result_ttl)"
    started --> scheduled: "Exception + Retry configured (backoff)"
    scheduled --> queued: "Retry timer expires"
    started --> failed: "Retries exhausted or timeout"
    failed --> DLQ: "FailedJobRegistry / Dead Letter Queue"
    finished --> [*]: "TTL expires"
    DLQ --> queued: "Manual operator requeue after bugfix"
```

#### Delivery Semantics: At-Least-Once vs At-Most-Once vs Exactly-Once
- **At-Most-Once:** Worker pops a job and never retries on crash. Fast, no duplicates, **loses jobs** if a container gets OOM-killed or spot-terminated.
- **At-Least-Once (Standard for RQ/Celery/SQS):** If a worker crashes before acknowledging completion, the job is retried or reclaimed. **Crucial consequence:** Your task *might execute twice*!
- **Exactly-Once (Effectively Once):** True distributed exactly-once delivery across network partitions is impossible without distributed transactions (FLP impossibility). Instead, production systems achieve **effectively-once processing** via **At-Least-Once Delivery + Idempotent Workers**.

#### Idempotency Keys
An **idempotency key** (e.g., `hash(user_id + conversation_id + client_request_id)`) ensures that submitting or retrying the same job never causes duplicate side effects (e.g., double-billing an OpenAI call or inserting duplicate chunks into Qdrant):
- **Producer-side deduplication:** Pass `job_id=idempotency_key` when enqueueing, or check `SET nx ex` in Redis before enqueueing.
- **Worker-side deduplication:** Before performing irreversible side effects (like charging credits or writing to a database), check if `completed:{idempotency_key}` already exists in Redis.

### Very Advanced / Production Internals: Dead Letter Queues (DLQ), Backpressure & Rate Limiting

1. **Dead Letter Queues (DLQ):**
   - When a job fails repeatedly (e.g., a malformed PDF causes a C-extension segfault or a prompt triggers a permanent `400 Bad Request`), retrying it forever wastes 100% of worker CPU (**poison pill**).
   - After `max_retries`, the job moves to a **DLQ** (`FailedJobRegistry` in RQ, or an explicit `dead_letter` Redis list).
   - **Alerting:** Monitor `len(FailedJobRegistry)` via Prometheus. A sudden spike indicates an upstream LLM outage, expired API key, or bad deployment.

2. **Backpressure (Preventing Queue Meltdown):**
   - If workers can process `20 jobs/min` and traffic spikes to `500 jobs/min`, an unbounded queue grows until Valkey runs out of RAM and crashes, or queued jobs sit for 4 hours (stale UX).
   - **Admission Control Pattern:** Check `queue.count` (queue depth) before enqueueing:
     - If `queue.count > MAX_QUEUE_DEPTH` (e.g., `1000`), reject new requests with **HTTP `429 Too Many Requests`** or **`503 Service Unavailable`** with a `Retry-After: 30` header.
   - **Queue-Wait SLA Shedding:** Attach `enqueued_at` timestamp to every job. If a worker picks up a job and `now - enqueued_at > MAX_WAIT_SLA` (e.g., `300s`), fail fast rather than burning LLM tokens for a user who left hours ago.

3. **LLM API Rate-Limit Smoothing (Token Bucket in Workers):**
   - Scaling to 20 RQ workers can instantly hit OpenAI/Gemini RPM (Requests Per Minute) or TPM (Tokens Per Minute) quotas.
   - Implement a **distributed Token Bucket** in Redis (via Lua script) inside your workers so all 20 workers coordinate a global ceiling (e.g., max 450 RPM) before calling the LLM API, instead of triggering cascading `429` retry storms.

---

## 3. Python RQ Setup & Distributed Queues Internals

### Beginner Intuition
**RQ (Redis Queue)** is a lightweight Python library for queueing jobs and processing them in the background with workers. Unlike Celery (which requires understanding AMQP exchanges, routing keys,kombu serialization, and complex worker pools), RQ is ~3,000 lines of readable Python built directly on top of Redis/Valkey primitives.

### Intermediate Mechanics: Under the Hood of Redis Keys in RQ

When you run `job = queue.enqueue(run_rag_pipeline, query="What is ColPali?")`, RQ does **not** use magic protocols. It writes standard Redis data structures:

```text
+-----------------------------------------------------------------------------+
|                        VALKEY / REDIS KEYSPACE FOR RQ                       |
+-----------------------------------------------------------------------------+
| 1. Queue List (FIFO):   rq:queue:default   [LIST]                           |
|    RPUSH -> ["a1b2c3d4-...", "e5f6g7h8-..."]  <- BLPOP by Worker            |
|                                                                             |
| 2. Job Hash:            rq:job:a1b2c3d4-... [HASH]                          |
|    {                                                                        |
|      "created_at": "2026-12-05T22:00:00Z",                                  |
|      "data":       <zlib-compressed pickle of (func, args, kwargs)>,        |
|      "status":     "queued" | "started" | "finished" | "failed",            |
|      "origin":     "default",                                               |
|      "timeout":    "180",                                                   |
|      "result_ttl": "3600",                                                  |
|      "started_at": "...",                                                   |
|      "ended_at":   "..."                                                    |
|    }                                                                        |
|                                                                             |
| 3. Result Hash (RQ >=1.12): rq:results:a1b2c3d4-... [STREAM / LIST]         |
|    Stores return value or serialized exception traceback for result_ttl.    |
|                                                                             |
| 4. Registries (Sorted Sets scored by Unix expiration timestamp):            |
|    - rq:wip:default       (StartedJobRegistry  - currently executing)       |
|    - rq:finished:default  (FinishedJobRegistry - completed jobs)            |
|    - rq:failed:default    (FailedJobRegistry   - DLQ / crashed jobs)        |
|    - rq:scheduled:default (ScheduledJobRegistry- delayed / retry jobs)      |
|                                                                             |
| 5. Worker Hash:         rq:worker:<hostname>.<pid> [HASH]                   |
|    Tracks worker state (busy/idle), current_job_id, and last heartbeat.     |
+-----------------------------------------------------------------------------+
```

#### Core Python RQ Primitives
```python
from redis import Redis
from rq import Queue, Retry
from rq.job import Job

redis_conn = Redis.from_url("redis://localhost:6379/0")
high_q = Queue("high", connection=redis_conn, default_timeout=120)

def my_rag_task(question: str) -> dict:
    return {"answer": f"Processed: {question}"}

# Enqueue with explicit TTLs, timeouts, and exponential backoff Retry
job = high_q.enqueue(
    my_rag_task,
    args=("How does RQ store jobs?",),
    job_id="chat-req-9981",          # Optional deterministic idempotency ID
    job_timeout=180,                 # Kill worker child process if > 180s
    ttl=600,                         # Expire if not picked up within 10 mins
    result_ttl=3600,                 # Keep output in Redis for 1 hour
    failure_ttl=86400,               # Keep traceback in DLQ for 24 hours
    retry=Retry(max=3, interval=[5, 15, 45]),  # Backoff: 5s, 15s, 45s
)
```

Let's examine every TTL carefully—misconfiguring TTLs is the #1 cause of Redis OOM crashes in RQ deployments:
- **`ttl` (Job Queue TTL):** Max time a job can wait in `queued` state before expiring. Defaults to `None` (never expires). **Always set this** (e.g., `600s`) for interactive chat so stale requests don't pile up forever.
- **`job_timeout`:** Max execution time once started. Exceeding this raises `JobTimeoutException` via `SIGALRM` in the worker child process.
- **`result_ttl`:** How long the return value stays in Redis after completion (default `500s`). Set `result_ttl=0` if results are saved to Postgres/S3 and you don't poll RQ for results; set `3600s` if FastAPI polls RQ.
- **`failure_ttl`:** How long failed job metadata stays in `FailedJobRegistry` (default 1 year!). Set to `86400` (1 day) or `604800` (7 days) to prevent unbounded memory growth.

#### Custom Exception Handlers (DLQ Routing & Alerting)
RQ supports custom exception handlers registered on the worker (`worker.push_exc_handler(my_handler)`). Whenever a job fails:
- RQ invokes handlers in LIFO order.
- If a handler returns `True`, RQ continues to the next handler; if it returns `False`, RQ stops propagating (suppressing default movement to `FailedJobRegistry`).
- Use this to send Slack/PagerDuty alerts, log structured tracebacks with `job.id`, or push sanitized error payloads into a separate `dlq` audit list.

### Very Advanced / Production Internals: RQ vs Celery Trade-offs & Serialization Security

| Feature | Python RQ | Celery |
|---|---|---|
| **Broker Support** | Redis / Valkey **only** | RabbitMQ, Redis, Amazon SQS |
| **Throughput Ceiling** | ~5,000–15,000 jobs/sec (single Valkey instance) | ~50,000+ tasks/sec (with RabbitMQ cluster) |
| **Serialization Default** | `pickle` (zlib-compressed) — **fast, supports any Python object** | `json` (safe, language-agnostic) or `pickle` |
| **Asyncio Native?** | Sync execution inside forked worker (call `asyncio.run()` inside task if needed) | Sync by default (needs gevent/eventlet/custom pool) |
| **Operational Complexity** | Minimal (1 library, zero daemon brokers beyond Redis/Valkey) | High (Broker + Result Backend + Beat + Flower + Prefork tuning) |
| **Best Fit for AI/RAG** | **Ideal** (AI tasks take 1–60s; broker overhead of 0.5ms vs 5ms is irrelevant!) | Huge high-frequency microservice ecosystems (10k+ tiny tasks/sec) |

> [!WARNING]
> **Security Note on RQ's Default `PickleSerializer`:** Because RQ uses Python `pickle` by default, **never expose Redis/Valkey to the public internet** and never enqueue untrusted serialized bytes. If an attacker gains write access to `rq:job:*`, `pickle.loads()` gives them Remote Code Execution (RCE) on your workers! For stricter isolation, pass `serializer=rq.serializers.JSONSerializer` (requires all task args and return values to be JSON-serializable).

---

## 4. Setting up Redis and Valkey with Docker

### Beginner Intuition
Where does the queue live so that both your FastAPI server and your Worker containers can see it? It lives in **Valkey** (or **Redis**), an ultra-fast in-memory key-value data store running as its own Docker container.

### Intermediate Mechanics: Redis vs Valkey (The Linux Foundation Fork)
In March 2024, Redis Ltd. changed Redis's license from BSD-3-Clause to dual source-available licenses (RSALv2 / SSPLv1), which are not OSI-approved open-source licenses. In response, the **Linux Foundation** (backed by AWS, Google Cloud, Oracle, Ericsson, and Snap) forked Redis `7.2.4` under the original BSD-3-Clause license and named it **Valkey** (`valkey/valkey:8-alpine`).

- **100% Wire-Protocol Compatible:** Valkey speaks the exact same RESP2/RESP3 protocol. The Python `redis` library (`redis-py`) and `rq` work with Valkey **with zero code changes** (`redis://valkey:6379/0`).
- **Performance Improvements in Valkey 8:** Valkey 8 introduced **multi-threaded I/O optimizations** and memory efficiency improvements (saving ~20 bytes per key via embedded hashtable pointers), handling >1M RPS on multi-core nodes.

#### Persistence: RDB Snapshots vs AOF (Append-Only File)
If your Valkey container restarts during a host reboot, what happens to the 400 RAG jobs sitting in `rq:queue:default`?
- **No persistence:** All 400 jobs vanish instantly.
- **RDB (Redis Database) Snapshots:** Periodically forks and writes a point-in-time binary snapshot (`dump.rdb`) to disk (e.g., every 60s if 1000 keys changed). **Danger:** You can lose up to 60 seconds of newly enqueued jobs on a power loss!
- **AOF (Append-Only File):** Logs every write operation (`RPUSH`, `HSET`) sequentially to `appendonly.aof`.
  - `appendfsync always`: `fsync()` on every write (zero data loss, slowest).
  - **`appendfsync everysec` (Production Sweet Spot):** `fsync()` once per second in a background thread — max **1 second** of potential loss with near-RAM speed.

#### CRITICAL Setting: `maxmemory-policy noeviction`

> [!CAUTION]
> **NEVER run a queue broker with `allkeys-lru` or `volatile-lru`!**
> Cache instances evict old keys when memory fills up. If your Valkey instance acts as an RQ queue and uses `allkeys-lru`, Valkey will **silently delete `rq:queue:default` or `rq:job:*` hashes** when memory gets tight, corrupting your queue and losing customer jobs without raising an error!
> Always set `--maxmemory-policy noeviction` so Valkey returns an explicit `OOM command not allowed` error to the producer instead of silently destroying queued jobs.

### Very Advanced / Production Internals: Hardened Valkey Docker Configuration

```yaml
# Production-grade Valkey service in docker-compose.yml
services:
  valkey:
    image: valkey/valkey:8-alpine
    command: >
      valkey-server
      --appendonly yes
      --appendfsync everysec
      --save 60 1000
      --maxmemory 512mb
      --maxmemory-policy noeviction
      --tcp-keepalive 60
      --maxclients 10000
    ports:
      - "6379:6379"
    volumes:
      - valkey_data:/data
    sysctls:
      # Prevents TCP SYN backlog drops under bursty worker reconnects
      net.core.somaxconn: "1024"
    healthcheck:
      test: ["CMD", "valkey-cli", "ping"]
      interval: 5s
      timeout: 3s
      retries: 5
```

- **Linux `vm.overcommit_memory = 1`:** When Valkey performs a background AOF rewrite (`BGREWRITEAOF`) or RDB save (`BGSAVE`), it calls `fork()`. Linux Copy-on-Write checks virtual memory commit limits; without `vm.overcommit_memory = 1` on the host VM, `BGSAVE` can fail even when plenty of physical RAM is free!
- **Separate Cache vs Queue Instances:** Never share one Valkey instance between ephemeral LLM response caching (`allkeys-lru`) and RQ queues (`noeviction`). Run two separate containers/clusters.

---

## 5. Worker Orchestration with Python RQ

### Beginner Intuition
Running `rq worker high default low` starts a Python process that connects to Valkey and waits for jobs. When a job arrives, the worker executes your Python function, saves the result, and goes back to waiting.

### Intermediate Mechanics: Multi-Queue Priority Ordering & `fork()` CoW

#### Strict Priority Ordering
When you pass multiple queue names to a worker:
```bash
rq worker --url redis://valkey:6379/0 critical high default low
```
RQ translates this into a blocking Redis command:
```text
BLPOP rq:queue:critical rq:queue:high rq:queue:default rq:queue:low 0
```
Redis evaluates the list keys **strictly from left to right**:
- Any job in `critical` (e.g., interactive user chat) is **always** popped before `high` (e.g., vision analysis), which is always popped before `low` (e.g., nightly PDF re-indexing).
- **Starvation Warning:** If `critical` receives continuous traffic faster than workers can drain it, `low` will never run! Solution: dedicate at least one worker fleet exclusively to `[low, default]` (`rq worker low default`) and another fleet to `[critical, high, default]`.

#### The `fork()` Work-Horse Architecture (Copy-on-Write Memory)

```mermaid
flowchart TB
    Parent["Parent RQ Worker Process (PID 100) - Preloads PyTorch / OpenAI SDK / Embeddings"]
    Parent -->|"1. BLPOP pops Job A"| Fork1["os.fork() -> Work-Horse Child (PID 101)"]
    Fork1 -->|"2. Shares Read-Only RAM Pages (CoW)"| Parent
    Fork1 -->|"3. Runs Job A, writes result to Redis, calls os._exit(0)"| Cleanup["4. OS reclaims 100% of Child RAM! Zero memory leaks!"]
```

Why does standard RQ `Worker` call `os.fork()` for **every single job**?
1. **Zero Memory Leaks:** Python ML libraries (`pypdf`, `PIL`, `numpy`, C++ vector extensions) often fragment or leak memory over hundreds of calls. When the forked child exits (`os._exit(0)`), the Linux kernel immediately reclaims 100% of the child's dirty memory pages.
2. **Copy-on-Write (CoW) Speed:** If you import heavy libraries (e.g., `tiktoken`, `pydantic`, `openai`) **before** starting the worker loop, the parent holds those pages in RAM and every forked child shares them at zero copy cost until modified.
3. **Timeout Enforcement:** The parent monitors the child and can send `SIGKILL` if a C-extension hangs past `job_timeout`.

#### `Worker` vs `SimpleWorker` vs `SpawnWorker`
- **`Worker` (Default on Linux/Docker):** Forks a child per job. Best for production Linux containers.
- **`SimpleWorker`:** Executes jobs **in-process** (no `fork()`). Use on Windows (no `fork()`), or on macOS when libraries like CoreFoundation / PyTorch MPS / Objective-C crash inside forked processes (`objc[...]: +[...] initialize may have been in progress in another thread when fork() was called`).
- **`SpawnWorker`:** Uses `multiprocessing.spawn` (clean fresh interpreter, slower startup, safe on macOS).

### Very Advanced / Production Internals: Graceful `SIGTERM` / `SIGINT` Warm Shutdown

When Kubernetes, AWS ECS, or `docker compose down` stops a worker container, Docker sends **`SIGTERM`**, waits a grace period (default `10s`, configurable via `stop_grace_period: 60s`), and then sends **`SIGKILL`** (un-catchable instant death).

What happens inside RQ on `SIGTERM`?
1. **First `SIGTERM` (Warm Shutdown):**
   - The parent worker sets `self._stop_requested = True`.
   - It **stops popping new jobs** from Valkey.
   - It **waits** for the currently running forked work-horse child to finish the active RAG/LLM call cleanly and write the result to Valkey!
   - Once the child exits, the parent unregisters itself from `rq:workers` and exits with code `0`.
2. **Second `SIGTERM` (Cold Shutdown):**
   - Immediately sends `SIGKILL` to the child process, marks the job as failed/abandoned, and exits.

> [!IMPORTANT]
> **Docker Compose / ECS Trap:** In Dockerfiles, always use **exec form** `CMD ["python", "worker.py"]` instead of shell form `CMD python worker.py`. Shell form spawns `/bin/sh -c` as PID 1, which often **swallows `SIGTERM`** and never forwards it to Python—causing your active LLM jobs to be abruptly `SIGKILL`ed on every deploy!

---

## 6. FastAPI Endpoints Setup for Chat Queue

### Beginner Intuition
Instead of creating a new Redis TCP connection on every single HTTP request (which wastes ~5ms per TCP handshake and exhausts file descriptors), FastAPI creates **one shared connection pool** when the server boots up (`lifespan`) and cleans it up when the server shuts down.

### Intermediate Mechanics: `lifespan`, Dependency Injection, Pydantic & HTTP `202 Accepted`

The **HTTP `202 Accepted`** status code semantically means: *"Your request is valid and has been accepted for asynchronous processing, but processing is not complete."* Always pair `202 Accepted` with:
- `job_id`: Unique tracking identifier
- `status_url`: Relative or absolute URL to poll (e.g., `/api/v1/chat/status/{job_id}`)
- `Location` response header pointing to `status_url` (REST standard)

```python
from contextlib import asynccontextmanager
import os
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field
from redis import Redis
from redis.connection import ConnectionPool
from rq import Queue

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize thread-safe Redis ConnectionPool once
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    pool = ConnectionPool.from_url(
        redis_url,
        max_connections=50,
        socket_timeout=5.0,
        socket_connect_timeout=5.0,
        retry_on_timeout=True,
    )
    app.state.redis_pool = pool
    yield
    # Shutdown: close all pooled sockets cleanly
    pool.disconnect()

app = FastAPI(title="Async RAG Queue API", lifespan=lifespan)

def get_redis(request: Request) -> Redis:
    return Redis(connection_pool=request.app.state.redis_pool)

def get_chat_queue(redis_conn: Annotated[Redis, Depends(get_redis)]) -> Queue:
    return Queue("high", connection=redis_conn, default_timeout=180)
```

### Very Advanced / Production Internals: Async Redis (`redis.asyncio`) vs Sync `redis-py` in FastAPI
Note a subtle architectural detail:
- Python `rq` (`Queue.enqueue()`, `Job.fetch()`) uses synchronous `redis-py` under the hood (~0.3–1.0ms per Redis command over a local Docker bridge).
- In FastAPI, if you declare your route as `def enqueue_chat(...)` (synchronous function), FastAPI **automatically runs it in the AnyIO worker threadpool** so it never blocks the `asyncio` event loop!
- Conversely, if you declare `async def enqueue_chat(...)` and call blocking `rq.Queue.enqueue()` directly inside it, you block the event loop thread for that 1ms (or 5s if Redis stalls!).
- **Best Practice:** Either use `def` routes for RQ operations (offloaded to AnyIO threadpool) or wrap `queue.enqueue` with `await anyio.to_thread.run_sync(...)` inside `async def` routes.

---

## 7. Asynchronous Message Enqueueing with FastAPI

### Beginner Intuition
When a user sends `POST /api/v1/chat`, FastAPI validates their JSON payload, checks if the queue isn't overloaded, pushes the job onto the Valkey queue with a unique ID, and returns `202 Accepted` in milliseconds.

### Intermediate Mechanics: Deterministic vs UUID Job IDs & Queue Routing

There are two ways to assign `job_id`:
1. **Random UUIDv4 (`str(uuid.uuid4())`):** Every request creates a brand-new independent job. Best for conversational chat where asking the same question twice should generate a fresh response.
2. **Deterministic Idempotency Key (`sha256(f"{user_id}:{client_nonce}")`):** If a mobile client retries `POST /api/v1/chat` because its Wi-Fi blipped before receiving the `202` response, FastAPI checks `Job.exists(job_id, connection=redis)` and returns the **existing** `job_id` instead of enqueueing a duplicate expensive LLM call!

```python
import hashlib
from fastapi import HTTPException, Response, status

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    collection: str = Field(default="company_docs")
    priority: str = Field(default="normal", pattern="^(high|normal|low)$")
    idempotency_key: str | None = Field(default=None, max_length=128)

class EnqueueResponse(BaseModel):
    job_id: str
    status: str
    queue: str
    status_url: str

@app.post("/api/v1/chat", status_code=status.HTTP_202_ACCEPTED, response_model=EnqueueResponse)
def enqueue_chat(
    payload: ChatRequest,
    response: Response,
    redis_conn: Annotated[Redis, Depends(get_redis)],
):
    queue_name = {"high": "critical", "normal": "default", "low": "low"}[payload.priority]
    q = Queue(queue_name, connection=redis_conn)

    # Backpressure guard: reject if queue backlog exceeds safe threshold
    if q.count >= 1000:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Queue saturated; please retry shortly.",
            headers={"Retry-After": "15"},
        )

    # Optional deterministic idempotency
    job_id = None
    if payload.idempotency_key:
        digest = hashlib.sha256(payload.idempotency_key.encode()).hexdigest()[:24]
        job_id = f"chat-{digest}"
        if Job.exists(job_id, connection=redis_conn):
            existing = Job.fetch(job_id, connection=redis_conn)
            status_url = f"/api/v1/chat/status/{existing.id}"
            response.headers["Location"] = status_url
            return EnqueueResponse(
                job_id=existing.id,
                status=existing.get_status(refresh=False),
                queue=existing.origin,
                status_url=status_url,
            )

    job = q.enqueue(
        "tasks.run_rag_chat",
        kwargs={"query": payload.query, "collection": payload.collection},
        job_id=job_id,
        job_timeout=180,
        ttl=600,
        result_ttl=3600,
        failure_ttl=86400,
    )
    status_url = f"/api/v1/chat/status/{job.id}"
    response.headers["Location"] = status_url
    return EnqueueResponse(
        job_id=job.id,
        status=job.get_status(refresh=False),
        queue=queue_name,
        status_url=status_url,
    )
```

### Very Advanced / Production Internals: Enqueueing by String Path
Notice `"tasks.run_rag_chat"` above instead of importing `from tasks import run_rag_chat`.
- **Why?** Your FastAPI API container stays **lean and isolated**—it does not even need heavy RAG/PyTorch/PDF/Vision dependencies installed! Only the `worker` container needs `tasks.py` and the heavy ML dependencies.
- FastAPI simply serializes the dotted Python import string `"tasks.run_rag_chat"` into the Valkey job hash, and the Worker imports and executes it.

---

## 8. FastAPI Polling & Dequeuing Messages from Async Queues

### Beginner Intuition
After receiving `job_id`, how does the client get the final RAG answer? It asks `GET /api/v1/chat/status/{job_id}` until the status transitions from `queued` → `started` → `finished` (or `failed`).

### Intermediate Mechanics: Job Status Mapping & Security

| RQ `JobStatus` | Meaning | HTTP Response Recommendation |
|---|---|---|
| `queued` / `deferred` / `scheduled` | Waiting in queue or waiting for retry backoff | `200 OK` with `{"status": "queued", "result": null}` |
| `started` | A worker currently holds the job | `200 OK` with `{"status": "started", "progress": ...}` |
| `finished` | Completed successfully; result available | `200 OK` with `{"status": "finished", "result": {...}}` |
| `failed` / `stopped` / `canceled` | Exhausted retries or timed out | `200 OK` with `{"status": "failed", "error": "Sanitized message"}` (or `500` depending on API contract) |
| `NoSuchJobError` | Expired (`result_ttl` elapsed) or invalid ID | `404 Not Found` |

> [!WARNING]
> **Never return raw `job.exc_info` stack traces to end users!** Stack traces leak internal file paths, library versions, and potentially environment details. Log `job.exc_info` internally on the worker/server, and return only a safe error code or sanitized message to the client.

```python
from rq.exceptions import NoSuchJobError

@app.get("/api/v1/chat/status/{job_id}")
def get_chat_status(job_id: str, redis_conn: Annotated[Redis, Depends(get_redis)]):
    try:
        job = Job.fetch(job_id, connection=redis_conn)
    except NoSuchJobError:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found or expired.")

    job_status = job.get_status(refresh=False)
    payload = {
        "job_id": job.id,
        "status": job_status,
        "enqueued_at": job.enqueued_at.isoformat() if job.enqueued_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "ended_at": job.ended_at.isoformat() if job.ended_at else None,
        "meta": job.meta,       # Custom progress updates via job.meta['step'] = 'reranking'
        "result": None,
        "error": None,
    }

    if job_status == "finished":
        # job.latest_result() is preferred in modern RQ >= 1.12
        latest = job.latest_result()
        payload["result"] = latest.return_value if latest else job.result
    elif job_status == "failed":
        payload["error"] = "Background task failed. Please retry or contact support."

    return payload
```

### Very Advanced / Production Internals: Adaptive Polling vs Redis Pub/Sub SSE Push

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as FastAPI SSE Endpoint
    participant R as Valkey Pub/Sub
    participant W as RQ Worker

    C->>API: POST /chat/enqueue
    API-->>C: 202 Accepted {job_id}
    C->>API: GET /jobs/{job_id}/stream (Accept: text/event-stream)
    API->>R: SUBSCRIBE job_events:{job_id}
    W->>R: PUBLISH job_events:{job_id} {"step": "retrieving"}
    R-->>API: Message pushed
    API-->>C: data: {"step": "retrieving"}
    W->>R: PUBLISH job_events:{job_id} {"status": "finished", "result": ...}
    R-->>API: Final message
    API-->>C: data: {"status": "finished", ...}
    API->>R: UNSUBSCRIBE
```

Compare the two notification strategies:
1. **Adaptive Exponential Backoff Polling (Simplest & Stateless):**
   - Client polls at `250ms`, then `500ms`, `1000ms`, capped at `3000ms` (with +/-15% jitter to prevent thundering herds).
   - Zero open long-lived connections on FastAPI; trivial to cache or route through any CDN/API Gateway.
2. **Redis Pub/Sub + SSE (`EventSource`):**
   - Worker calls `redis_conn.publish(f"job_events:{job.id}", json.dumps(...))` at each milestone (`embedding`, `reranking`, `synthesizing`, `finished`).
   - **Race Condition Watchout:** What if the worker finishes in `50ms` *before* the client opens the SSE stream? Always perform a `Job.fetch()` state check **immediately after** calling `pubsub.subscribe(...)` so you never miss a completion event!

---

## 9. Running & Scaling Worker Nodes for Background Processing

### Beginner Intuition
If 1 worker can process 4 RAG queries per minute and you expect 16 queries per minute, you don't rewrite your code—you simply start **4 worker containers** (`docker compose up --scale worker=4`) pointing to the same Valkey server!

### Intermediate Mechanics: Horizontal Scaling & CPU vs I/O Sizing

```bash
# Scale workers dynamically with zero downtime
docker compose up -d --scale worker=4
```

How many workers should you run per host? It depends on whether your task is **I/O-bound** or **CPU-bound**:

| Task Profile | Example | Bottleneck | Recommended Sizing |
|---|---|---|---|
| **I/O-Bound** | Calling OpenAI / Gemini / Qdrant HTTP APIs | Network wait (`95%` idle waiting on socket) | **4–12 worker containers per vCPU** (watch RAM & API rate limits) |
| **CPU-Bound** | Local BGE embeddings, OCR (`tesseract`), `pypdf` parsing, local cross-encoder | CPU cores (`100%` compute) | **1 worker per physical vCPU core** (e.g., 4 vCPUs = 4 workers) |
| **GPU-Bound** | Local vLLM / Ollama / ColPali inference | GPU VRAM & compute streams | **1–2 workers per GPU** (share one model server via HTTP instead of loading model in every forked worker!) |

### Very Advanced / Production Internals: `maxclients`, Connection Pools & Poison-Pill Protection

1. **Valkey `maxclients` & Connection Math:**
   - Every RQ worker opens **1–2 persistent connections** (command + Pub/Sub) plus transient connections per forked child.
   - If you scale to 200 worker containers + 20 FastAPI instances (`max_connections=50`), peak connections = $200 \times 2 + 20 \times 50 = 1,400$.
   - Set Valkey `--maxclients 10000` and configure `ulimit -n 65536` in the container.
   - **Crucial:** Enable `health_check_interval=30` and `socket_keepalive=True` in `redis-py` so silent NAT/VPC idle connection drops (common after 350s in AWS NAT Gateways) are detected immediately.

2. **Poison-Pill Protection (OOM & Crash Loops):**
   - Suppose a malicious or corrupted 500MB PDF causes a worker child to exceed container RAM and get **OOM-killed (`SIGKILL`)** by the Linux kernel.
   - With naive "requeue on crash", the next worker picks up the exact same PDF and dies too—wiping out your entire fleet!
   - **Defenses:**
     1. Set strict input size limits at the API gateway (`MAX_IMAGE_BYTES`, `MAX_PDF_PAGES`).
     2. Track an **attempt counter** in Redis (`INCR attempts:{job_id}`) *before* running the risky parser; if `attempts > 2`, immediately quarantine the job into a DLQ without parsing it again.
     3. Use Linux cgroups (`mem_limit: 1g` per worker container) so one worker's OOM never crashes Valkey or neighbor services on the same host.

---

> [!TIP]
> **Production Readiness Checklist for Module 08 Async Queues:**
> - [ ] Valkey configured with `appendonly yes`, `appendfsync everysec`, and `maxmemory-policy noeviction`
> - [ ] Every enqueued job has explicit `job_timeout`, `ttl`, `result_ttl`, and `failure_ttl`
> - [ ] API enforces queue-depth backpressure (`503` + `Retry-After`)
> - [ ] Dockerfile uses exec-form `CMD ["python", "worker.py"]` for clean `SIGTERM` warm shutdown
> - [ ] Failed jobs route to DLQ with sanitized client error messages and internal structured traceback logging
