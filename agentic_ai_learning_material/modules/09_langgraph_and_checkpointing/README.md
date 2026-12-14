# Module 09: LangGraph & MongoDB Checkpointing

Welcome to **Module 09** — where you graduate from linear prompt chains to **cyclic, stateful, fault-tolerant, human-in-the-loop multi-agent state machines** backed by persistent database checkpointing.

In Module 07 and Module 08, you built RAG pipelines using LangChain Expression Language (LCEL), which models workflows as **Directed Acyclic Graphs (DAGs)**. Real autonomous agents are **not acyclic**: they think, call tools, observe failures, reflect on quality, retry with refined queries, pause for human sign-off, and resume days later after a server restart. **LangGraph** models this cleanly using Google's **Pregel / Bulk-Synchronous Parallel (BSP)** state machine model, and **MongoDB Checkpointing** makes every superstep durable, inspectable, and replayable.

---

## 🗺️ Module Mindmap

```mermaid
flowchart TB
    M09["Module 09: LangGraph and MongoDB Checkpointing"]

    M09 --> L1["01. LangGraph Core and Workflows"]
    M09 --> L2["02. Checkpointing and MongoDB Persistence"]
    M09 --> PROJ["project_langgraph_support_agent/"]

    L1 --> L1A["Why LangGraph (DAG vs Cyclic FSM, Pregel BSP)"]
    L1 --> L1B["Core Concepts (StateGraph, Supersteps, Channels, Reducers, Command)"]
    L1 --> L1C["Setup (langgraph, langchain-openai, LangSmith Env Vars)"]
    L1 --> L1D["State Design (TypedDict, add_messages, Custom Reducers, Pydantic, I/O Schemas)"]
    L1 --> L1E["Nodes (Pure vs Side-Effecting, RunnableConfig, Async, RetryPolicy)"]
    L1 --> L1F["Edges and Topologies (START/END, Cycles, Fan-Out/In, Send Map-Reduce)"]
    L1 --> L1G["Testing and Debugging (Mermaid, stream_mode, Mock LLMs, recursion_limit)"]
    L1 --> L1H["LLM Integration (bind_tools, ToolNode, tools_condition, Structured Output)"]
    L1 --> L1I["Conditional Routing (Routers, Path Maps, Loop-Breaker Guardrails)"]
    L1 --> L1J["Multi-Step Architectures (Researcher-Drafter-Critic, Supervisor Pattern)"]

    L2 --> L2A["Checkpointing (Snapshots, thread_id, checkpoint_id, Crash Recovery, HITL interrupt, Time-Travel)"]
    L2 --> L2B["MongoDB Docker Setup (Mongo 7/8, Auth, Volumes, checkpoints & checkpoint_writes, Indexes)"]
    L2 --> L2C["MongoDBSaver Integration (Lifecycle, Cross-Restart Resume, TTL & Cleanup)"]

    PROJ --> P1["docker-compose.yml (MongoDB 7 + Auth + Healthcheck)"]
    PROJ --> P2["state.py and nodes.py (Triage, KB Lookup, Draft, Critic, Escalation)"]
    PROJ --> P3["checkpointer.py and graph.py (MongoDBSaver + Fallback + Loop Guard)"]
    PROJ --> P4["test_graph.py (Routing, Cycles, HITL Resume, Time-Travel Tests)"]
```

---

## 📚 Lesson Navigation & Complete Topic Map

| File | Topics Covered (100% Coverage) | Depth Progression |
|---|---|---|
| **[01_langgraph_core_and_workflows.md](01_langgraph_core_and_workflows.md)** | • Section Intro – Why LangGraph is a Game-Changer for AI Agents (LCEL DAGs vs cyclic FSMs, Pregel BSP)<br>• Deep Dive into LangGraph – Core Concepts, Nodes & Edges (`StateGraph`, supersteps, channels, reducers, `Command`)<br>• Setting Up LangGraph – Installation & Environment Configuration (`langgraph`, `langchain-openai`, LangSmith)<br>• Defining State in LangGraph (`TypedDict`, `add_messages`, custom reducers, Pydantic `BaseModel`, input/output schemas)<br>• Defining Nodes & Functions (pure vs side-effecting, partial updates, `RunnableConfig`, async `ainvoke`, `RetryPolicy`)<br>• Connecting Nodes with Edges (`START`, `END`, cycles, parallel fan-out/fan-in, `Send` map-reduce)<br>• Testing & Debugging Workflows (Mermaid export, `stream_mode`, fake/mock LLM tests, `recursion_limit`)<br>• Integrating AI LLMs (`bind_tools`, `ToolNode`, `tools_condition`, structured output extraction)<br>• Conditional Edges & Smart Routing (router functions, path maps, loop-breaker guardrails)<br>• Design a Multi-Step AI Agent Workflow (Researcher → Drafter → Critic reflection loop, Supervisor multi-agent pattern) | Intuitive mental models → Channel & message schemas → Pregel BSP barrier internals, idempotency, concurrency determinism & token-cost engineering |
| **[02_checkpointing_and_mongodb_persistence.md](02_checkpointing_and_mongodb_persistence.md)** | • What is Checkpointing? Enabling Persistence (superstep snapshots, `thread_id`, `checkpoint_id`, crash recovery, HITL `interrupt()` / `Command(resume=...)`, time-travel replay & `update_state` forking)<br>• Setting Up MongoDB with Docker for LangGraph Checkpoint Storage (MongoDB 7/8 Compose, auth, volumes, `checkpoints` & `checkpoint_writes`, compound indexing)<br>• Implementing MongoDB Checkpointer in LangGraph (`MongoDBSaver`, context managers & shared `MongoClient` pools, cross-restart inspection, TTL & BSON 16 MB limits) | Notebook analogy → Checkpointer & Docker schemas → Write-ahead `checkpoint_writes` atomicity, WiredTiger cache, TTL sweeps & GDPR compliance |
| **[project_langgraph_support_agent/](project_langgraph_support_agent/README.md)** | Complete stateful Customer Support Agent with Triage, KB Lookup, Draft, Quality Critic reflection loop, Loop Guard, Human-in-the-Loop `interrupt()`, MongoDB persistence + `InMemorySaver` fallback, and standalone test suite | Production-patterned reference implementation |

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:

1. **Explain why cyclic state machines outperform DAGs** for autonomous agents and trace LangGraph's **Pregel Bulk-Synchronous Parallel (BSP)** execution step by step (active nodes → parallel compute → channel reducers → superstep barrier → checkpoint).
2. **Design safe, modular graph states** using `TypedDict`, `Annotated` reducers (`add_messages`, custom list/dict reducers), Pydantic validation schemas, and private internal vs public input/output schemas.
3. **Implement resilient nodes and advanced topologies** with `RunnableConfig`, `async def` execution, `RetryPolicy` backoff, static fan-out/fan-in, dynamic `Send` map-reduce, and `Command` combined state+routing updates.
4. **Integrate tool-calling LLMs and guardrails** using `bind_tools`, `ToolNode`, `tools_condition`, structured output schemas, deterministic mock testing, `stream_mode` observability, and strict loop-breaker counters.
5. **Operate production persistence with MongoDB** using `MongoDBSaver`, Dockerized MongoDB 7 with authentication and healthchecks, Human-in-the-Loop `interrupt()` / `Command(resume=...)`, and non-destructive time-travel state forking via `get_state_history()` and `update_state()`.

---

## 🚀 Quickstart: Running the Support Agent Project

```bash
cd modules/09_langgraph_and_checkpointing/project_langgraph_support_agent

# Option A: Standalone deterministic verification (works without API keys or Docker!)
python3 test_graph.py --mock

# Option B: Full stack with MongoDB 7 checkpointing + live OpenAI LLM
cp ../../../.env.example .env
# Edit .env and set OPENAI_API_KEY and MONGO_URI
docker compose up -d
python3 test_graph.py --live
```

> [!TIP]
> **Recommended Study Order:** Start with [01_langgraph_core_and_workflows.md](01_langgraph_core_and_workflows.md) to build deep mastery of Pregel execution, state channels, routing, and multi-agent loops. Continue to [02_checkpointing_and_mongodb_persistence.md](02_checkpointing_and_mongodb_persistence.md) to understand durability, HITL interrupts, and MongoDB internals. Finally, inspect and run [project_langgraph_support_agent/](project_langgraph_support_agent/README.md) to see every pattern working together.
