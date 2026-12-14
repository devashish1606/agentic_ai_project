# 02. Checkpointing & MongoDB Persistence in LangGraph

Stateless agents forget everything when a container restarts, crash mid-workflow without recovery, and cannot pause for a human manager to approve a $5,000 refund three hours later. **Checkpointing** solves all three problems by turning every Pregel superstep into an immutable, persisted database snapshot.

---

## Table of Contents

1. [What is Checkpointing? Enabling Persistence in AI Agent Workflows](#1-what-is-checkpointing-enabling-persistence-in-ai-agent-workflows)
2. [Setting Up MongoDB with Docker for LangGraph Checkpoint Storage](#2-setting-up-mongodb-with-docker-for-langgraph-checkpoint-storage)
3. [Implementing MongoDB Checkpointer in LangGraph Workflow Graphs](#3-implementing-mongodb-checkpointer-in-langgraph-workflow-graphs)

---

## 1. What is Checkpointing? Enabling Persistence in AI Agent Workflows

### Beginner Intuition: Video Game Save Slots + Git Branches

Imagine playing a difficult boss fight in a video game that autosaves after **every single room you clear**:
- If your power flickers in Room 4, you do **not** start over at Room 1; you reload the autosave at the entrance of Room 4 (**Crash Recovery**).
- If the game asks *"Do you want to pull this lever? (Yes/No)"*, you can save, close the game, go to dinner, come back 3 hours later, type *"Yes"*, and continue seamlessly (**Human-in-the-Loop `interrupt()`**).
- If you want to see what would have happened if you chose the blue door back in Room 2 instead of the red door, you load Room 2's save slot, edit your choice, and create a brand-new timeline without deleting your original run (**Time-Travel & State Forking**).

### Intermediate Mechanics: `thread_id`, `checkpoint_id`, Crash Recovery, HITL `interrupt()`, and Time-Travel

#### 1. Core Identifiers
Every persisted checkpoint is uniquely addressed by three keys in `RunnableConfig["configurable"]`:

| Key | Purpose | Analogy |
|---|---|---|
| `thread_id` | Identifies a single conversation, support ticket, or workflow execution | Git **repository / timeline** |
| `checkpoint_id` | Monotonic UUIDv6 identifying one exact superstep snapshot | Git **commit SHA** |
| `checkpoint_ns` | Namespace string (`""` for root graph, `"subgraph:uuid"` for nested subgraphs) | Git **submodule path** |

#### 2. Superstep Snapshots & Crash Recovery
Whenever a superstep completes its synchronization barrier, LangGraph saves a **`Checkpoint` snapshot** containing:
- `v`: Checkpoint format version
- `id`: UUIDv6 `checkpoint_id` (chronologically sortable!)
- `ts`: ISO-8601 timestamp
- `channel_values`: The complete state dictionary at that superstep
- `channel_versions`: Monotonically increasing version counters per channel
- `versions_seen`: Which channel versions each node has already consumed (used to know which nodes still need to run!)
- `pending_sends`: Any queued `Send` packets

```mermaid
sequenceDiagram
    autonumber
    participant Client as Caller / API
    participant Engine as LangGraph Pregel Engine
    participant Nodes as Parallel Nodes (A & B)
    participant DB as Checkpointer (MongoDB)

    Client->>Engine: invoke(input, config={thread_id: "ticket-42"})
    Engine->>DB: Load latest checkpoint for thread_id="ticket-42"
    DB-->>Engine: None (new thread)
    Engine->>DB: Save Superstep 0 (START input, ckpt_0)

    Note over Engine,Nodes: Superstep 1: Node A & Node B run in parallel
    Engine->>Nodes: Run Node A (succeeds) & Node B (crashes!)
    Nodes-->>DB: Node A writes delta to checkpoint_writes (pending write!)
    Nodes--xEngine: Node B raises ConnectionError after retries

    Note over Client,DB: Process restarts or client retries same thread_id!
    Client->>Engine: invoke(None, config={thread_id: "ticket-42"})
    Engine->>DB: Load ckpt_0 + pending checkpoint_writes
    DB-->>Engine: Restores Node A's committed write!
    Engine->>Nodes: Re-runs ONLY Node B (Node A is NOT re-executed!)
    Nodes-->>Engine: Node B succeeds
    Engine->>DB: Commit Superstep 1 snapshot (ckpt_1)
    Engine-->>Client: Final Output
```

> [!IMPORTANT]
> **Why `checkpoint_writes` Exists:** If `Node A` succeeded in Superstep 1 and `Node B` crashed in the *same* superstep, LangGraph wrote `Node A`'s result to `checkpoint_writes` immediately. When you recover by invoking `graph.invoke(None, config)`, LangGraph replays **only `Node B`** without wasting tokens or duplicating `Node A`'s work!

#### 3. Human-in-the-Loop (HITL) with `interrupt()` and `Command(resume=...)`
LangGraph provides dynamic in-node interrupts via `langgraph.types.interrupt(payload)`:
- **Static interrupts** (`compile(interrupt_before=["human_escalation"])`): Always pause right before entering a node.
- **Dynamic interrupts** (`interrupt({...})` inside a node): Pause *only* when runtime conditions require human judgment (e.g., refund > $100 or `severity == "critical"`).

```mermaid
sequenceDiagram
    autonumber
    participant User as Support Agent / UI
    participant Graph as Compiled StateGraph
    participant EscNode as human_escalation Node
    participant DB as Checkpointer

    User->>Graph: invoke(ticket, config={thread_id: "t-99"})
    Graph->>EscNode: Enter human_escalation
    EscNode->>EscNode: Calls interrupt({"ticket": "t-99", "draft": "..."})
    EscNode-->>Graph: Raises GraphInterrupt (internal signal)
    Graph->>DB: Persist checkpoint + pending interrupt payload
    Graph-->>User: Returns state containing __interrupt__ payload

    Note over User,DB: Minutes, hours, or days pass (server can restart!)

    User->>Graph: invoke(Command(resume={"action": "approve", "reviewer": "alice"}), config={thread_id: "t-99"})
    Graph->>DB: Load checkpoint for thread_id="t-99"
    DB-->>Graph: Restores state + resume value
    Graph->>EscNode: Re-enters human_escalation from top; interrupt() returns {"action": "approve", ...}!
    EscNode-->>Graph: Returns Command/dict update -> routes to finalize
    Graph->>DB: Save final checkpoint
    Graph-->>User: Completed response
```

#### 4. Time-Travel Replay & `update_state()` State Forking
Because every checkpoint is **immutable** (append-only history, never overwritten in place), you can inspect past supersteps and fork execution cleanly:

```python
config = {"configurable": {"thread_id": "ticket-42"}}

# 1. Inspect the full immutable history (newest -> oldest)
history = list(graph.get_state_history(config))
for snap in history:
    print(
        f"ckpt={snap.config['configurable']['checkpoint_id']} "
        f"next={snap.next} step={snap.metadata.get('step')}"
    )

# 2. Pick an earlier checkpoint (e.g., right before draft_response ran)
target_snap = history[2]

# 3. Fork state: creates a BRAND NEW checkpoint_id branched from target_snap!
forked_config = graph.update_state(
    target_snap.config,
    values={"critic_feedback": "Include exact SLA 24-hour refund timeline."},
    as_node="quality_critic",  # Pretend quality_critic emitted this update so edge routing fires cleanly
)

# 4. Resume from the forked branch without erasing the original timeline
forked_result = graph.invoke(None, forked_config)
```

```mermaid
flowchart LR
    C0["ckpt_0 (START)"] --> C1["ckpt_1 (triage)"] --> C2["ckpt_2 (kb_lookup)"]
    C2 --> C3["ckpt_3 (draft v1)"] --> C4["ckpt_4 (END - Original)"]
    C2 -.->|"update_state(..., as_node='kb_lookup')"| C3F["ckpt_3_fork (Edited Instructions)"]
    C3F --> C4F["ckpt_4_fork (END - New Timeline)"]
```

### Very Advanced Internals: The `interrupt()` Re-Execution Rule & State Forking Mechanics

1. **The Golden Rule of `interrupt()`:**
   When `Command(resume=val)` arrives, LangGraph **does NOT resume from the exact Python bytecode line after `interrupt()`** (Python generators/frames cannot be pickled across processes or server restarts). Instead, LangGraph **re-executes the interrupted node from line 1**, and the `interrupt(...)` call sees the resume value attached to the thread's scratchpad and immediately returns `val` instead of raising `GraphInterrupt`.
   - **Consequence:** Never put non-idempotent side effects (sending emails, charging cards, incrementing external counters) *above* `interrupt()` in the same node! Put them in a downstream node *after* human approval, or check an idempotency flag first.
   - **Multiple interrupts in one node:** If a node calls `interrupt()` twice in sequence, LangGraph matches resume values by **0-based call index** within that node's execution — so the node's control flow up to each `interrupt()` must be deterministic!
2. **`as_node` Semantics in `update_state()`:**
   If you call `graph.update_state(cfg, {"severity": "low"})` *without* `as_node`, LangGraph treats it as an external `__input__` update or assigns it to the last executed node, which changes which node runs `next`! Passing `as_node="triage"` explicitly tells the Pregel planner: *"Apply these channel writes as if `triage` just finished, and schedule whatever edges leave `triage`."*

---

## 2. Setting Up MongoDB with Docker for LangGraph Checkpoint Storage

### Beginner Intuition: Upgrading from a Scratchpad (`InMemorySaver`) to a Vault (`MongoDB`)

`InMemorySaver` keeps checkpoints inside a Python dictionary in RAM. The moment you press `Ctrl+C`, deploy a new Docker container, or scale to 2 FastAPI workers, every conversation vanishes and Worker 2 cannot see Worker 1's threads. Running **MongoDB** in Docker gives all workers a shared, persistent, indexed document vault on disk.

### Intermediate Mechanics: Docker Compose (MongoDB 7/8), Auth, Persistent Volumes & Collections

Save the following `docker-compose.yml` (we also ship an even more complete version inside `project_langgraph_support_agent/docker-compose.yml`):

```yaml
services:
  mongodb:
    image: mongo:7.0
    container_name: langgraph_mongodb
    restart: unless-stopped
    ports:
      - "27017:27017"
    environment:
      MONGO_INITDB_ROOT_USERNAME: ${MONGO_INITDB_ROOT_USERNAME:-admin}
      MONGO_INITDB_ROOT_PASSWORD: ${MONGO_INITDB_ROOT_PASSWORD:-password}
      MONGO_INITDB_DATABASE: ${MONGO_DB_NAME:-langgraph_checkpoints}
    volumes:
      - mongo_checkpoints_data:/data/db
      - mongo_checkpoints_config:/data/configdb
    healthcheck:
      test:
        [
          "CMD",
          "mongosh",
          "--quiet",
          "-u",
          "${MONGO_INITDB_ROOT_USERNAME:-admin}",
          "-p",
          "${MONGO_INITDB_ROOT_PASSWORD:-password}",
          "--authenticationDatabase",
          "admin",
          "--eval",
          "db.adminCommand('ping').ok",
        ]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 15s

volumes:
  mongo_checkpoints_data:
  mongo_checkpoints_config:
```

Note the `?authSource=admin` parameter in your connection URI (`mongodb://admin:password@localhost:27017/?authSource=admin`): root credentials created by `MONGO_INITDB_ROOT_USERNAME` live in the `admin` authentication database, even when your checkpoint collections live in `langgraph_checkpoints`!

#### Inside MongoDB: `checkpoints` & `checkpoint_writes` Collections

`MongoDBSaver` creates and manages two collections inside your configured `db_name`:

1. **`checkpoints` Collection** — stores one document per committed superstep snapshot:
   ```json
   {
     "_id": ObjectId("..."),
     "thread_id": "ticket-42",
     "checkpoint_ns": "",
     "checkpoint_id": "1ef9c8b4-7a12-6d30-8002-9a1b2c3d4e5f",
     "parent_checkpoint_id": "1ef9c8b4-6f01-6a10-8001-9a1b2c3d4e5f",
     "type": "msgpack",
     "checkpoint": BinData(0, "..."),
     "metadata": BinData(0, "..."),
     "created_at": ISODate("2026-12-05T22:00:00Z")
   }
   ```
2. **`checkpoint_writes` Collection** — stores granular per-task pending writes *before* (or during) superstep completion, plus `__interrupt__` and error payloads:
   ```json
   {
     "_id": ObjectId("..."),
     "thread_id": "ticket-42",
     "checkpoint_ns": "",
     "checkpoint_id": "1ef9c8b4-7a12-6d30-8002-9a1b2c3d4e5f",
     "task_id": "8c12a0f1-...",
     "idx": 0,
     "channel": "kb_articles",
     "type": "msgpack",
     "value": BinData(0, "...")
   }
   ```

### Very Advanced Internals: Indexes, Serialization, WiredTiger & 16 MB BSON Limits

1. **Compound Index Design (Why Reads Stay $O(\log N)$):**
   Fetching the latest checkpoint for a thread runs a query equivalent to:
   `db.checkpoints.find({thread_id, checkpoint_ns}).sort({checkpoint_id: -1}).limit(1)`.
   `MongoDBSaver` automatically builds compound indexes so both `checkpoints` and `checkpoint_writes` avoid full collection scans:
   - `checkpoints`: unique compound index on `(thread_id: 1, checkpoint_ns: 1, checkpoint_id: -1)` (ESR rule: Equality on `thread_id`, `checkpoint_ns`, Sort descending on `checkpoint_id`).
   - `checkpoint_writes`: unique compound index on `(thread_id: 1, checkpoint_ns: 1, checkpoint_id: 1, task_id: 1, idx: 1)`.
2. **Msgpack + `JsonPlusSerializer` Binary Encoding:**
   `checkpoint` and `metadata` are serialized via LangGraph's `JsonPlusSerializer` (typically `msgpack` inside `BinData`), preserving LangChain `AIMessage`, `HumanMessage`, `ToolMessage`, `UUID`, and Pydantic objects across Python process boundaries without losing types.
3. **The 16 MB BSON Document Hard Limit:**
   MongoDB strictly rejects any single document exceeding **16 MiB** (`DocumentTooLarge`). Because `checkpoint` stores *every* message and state channel at superstep $t$, an agent that pastes 10 MB PDFs or base64 screenshots directly into `messages` will crash at the checkpointer barrier!
   - **Production Rule:** Never store raw files, large tool JSON dumps (> 50 KB), or images directly in LangGraph `State`. Upload payloads to S3/GridFS/Qdrant and store only lightweight reference IDs/URLs in `State`.
4. **Write Concern & Durability:**
   For mission-critical financial/support workflows, configure `w="majority"` and journaling (`j=True`) on your `MongoClient` URI (`?authSource=admin&w=majority`) so a committed superstep survives primary replica failover.

---

## 3. Implementing MongoDB Checkpointer in LangGraph Workflow Graphs

### Beginner Intuition: Plugging the Memory Cartridge into Your Graph

Once MongoDB is running, enabling database persistence takes **two lines of code**: instantiate `MongoDBSaver` and pass it into `builder.compile(checkpointer=checkpointer)`. From that point on, every `invoke()` or `stream()` with a `thread_id` automatically saves and loads from MongoDB!

### Intermediate Mechanics: `MongoDBSaver` Lifecycle, Cross-Restart Resume & TTL

#### Option A: Context Manager Lifecycle (CLI Scripts & Batch Jobs)
`MongoDBSaver.from_conn_string(...)` opens a `MongoClient`, creates the required indexes, and closes the connection cleanly when the `with` block exits:

```python
import os
from dotenv import load_dotenv
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph import StateGraph, START, END

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://admin:password@localhost:27017/?authSource=admin")
DB_NAME = os.getenv("MONGO_DB_NAME", "langgraph_checkpoints")
TTL_7_DAYS = 7 * 24 * 60 * 60  # 604,800 seconds

builder = StateGraph(dict)
builder.add_node("step_one", lambda s: {"count": s.get("count", 0) + 1})
builder.add_edge(START, "step_one")
builder.add_edge("step_one", END)

with MongoDBSaver.from_conn_string(
    conn_string=MONGO_URI,
    db_name=DB_NAME,
    ttl=TTL_7_DAYS,
) as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "demo-thread-1"}}
    out = graph.invoke({"count": 10}, config=config)
    print("Run 1:", out)
```

#### Option B: Shared `MongoClient` Pool (FastAPI / Long-Lived Microservices)
Do **not** call `from_conn_string` inside every HTTP request handler — creating and tearing down TCP + SCRAM-SHA-256 auth handshakes per request adds 30–100 ms of latency and exhausts sockets! Instead, create a single `MongoClient` once at FastAPI `lifespan` startup and share it:

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pymongo import MongoClient
from langgraph.checkpoint.mongodb import MongoDBSaver


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = MongoClient(
        os.getenv("MONGO_URI", "mongodb://admin:password@localhost:27017/?authSource=admin"),
        maxPoolSize=50,
        minPoolSize=5,
        serverSelectionTimeoutMS=5000,
    )
    # Note: Verify connectivity at boot before serving traffic
    client.admin.command("ping")
    app.state.mongo_client = client
    app.state.checkpointer = MongoDBSaver(
        client=client,
        db_name="langgraph_checkpoints",
        ttl=7 * 24 * 60 * 60,
    )
    yield
    client.close()
```

#### Inspecting Persisted State Across Process Restarts
Because state lives in MongoDB rather than Python RAM, **Process A** can run until an `interrupt()` and exit completely; **Process B** (hours later, on a different container) can inspect the thread and resume it:

```python
# --- Process B (separate Python process!) ---
from langgraph.types import Command

with MongoDBSaver.from_conn_string(MONGO_URI, db_name=DB_NAME) as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": "ticket-99"}}

    # 1. Inspect where the paused graph stopped
    snapshot = graph.get_state(cfg)
    print("Next node(s) waiting:", snapshot.next)
    print("Pending interrupt tasks:", snapshot.tasks)

    # 2. Resume execution from the MongoDB checkpoint
    final_state = graph.invoke(Command(resume={"action": "approve"}), cfg)
    print("Resumed and completed:", final_state)
```

### Very Advanced Internals: TTL Sweep Behavior, Async `AsyncMongoDBSaver`, and GDPR Deletion

1. **How MongoDB TTL Indexes Actually Expire Checkpoints:**
   Passing `ttl=604800` tells `MongoDBSaver` to create a MongoDB TTL index (`expireAfterSeconds=604800`) on the timestamp field of `checkpoints` and `checkpoint_writes`.
   - MongoDB's background TTL monitor thread runs roughly **every 60 seconds**, so expiration is *eventually consistent* (not exact to the millisecond).
   - **Watch out for partial-history expiration!** If a long-running HITL thread sits idle for 6 days, gets resumed on Day 6.5, and its *oldest* checkpoints expire at Day 7 while newer checkpoints expire at Day 13.5, `get_state_history()` will only show the surviving window. Size `ttl` comfortably above your maximum HITL SLA (e.g., 30 days for enterprise support workflows).
2. **Sync vs. Async Checkpointer (`MongoDBSaver` vs. `AsyncMongoDBSaver`):**
   `MongoDBSaver` uses synchronous `pymongo` socket calls. If you call `await graph.ainvoke(...)` in a high-concurrency `asyncio` FastAPI server, synchronous `MongoDBSaver` checkpoints can block the event loop during DB round-trips unless `AsyncMongoDBSaver` (when available in your `langgraph-checkpoint-mongodb` version, backed by `motor` / PyMongo Async API) is used or sync invocations are offloaded appropriately. Always benchmark `ainvoke` latency under load!
3. **Explicit GDPR / Right-to-Erasure Cleanup:**
   TTL indexes clean up by age, not by user request. When a user requests account deletion, explicitly purge all checkpoints and writes for their threads:
   ```python
   def delete_thread_checkpoints(client: MongoClient, db_name: str, thread_id: str) -> tuple[int, int]:
       db = client[db_name]
       c_res = db["checkpoints"].delete_many({"thread_id": thread_id})
       w_res = db["checkpoint_writes"].delete_many({"thread_id": thread_id})
       return c_res.deleted_count, w_res.deleted_count
   ```
   Because both collections have `thread_id` as the **leading key** of their compound indexes, `delete_many({"thread_id": ...})` executes as an efficient index scan rather than a collection scan.

> [!TIP]
> **Production Checkpointer Checklist:**
> - Always pass `{"configurable": {"thread_id": "..."}}` when a checkpointer is compiled into your graph.
> - Use `MongoDBSaver.from_conn_string(...)` in scripts/CLIs and a singleton `MongoClient` pool in web servers.
> - Keep state payloads lean (< 1 MB) via reference IDs so checkpoints never approach MongoDB's 16 MB BSON limit.
> - Always configure `ttl` (or an archival cron) in production so `checkpoints` and `checkpoint_writes` do not grow unboundedly.
