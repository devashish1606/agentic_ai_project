# Project: Persistent LangGraph Customer Support Agent

A complete, runnable reference implementation demonstrating **cyclic reflection loops**, **conditional routing with loop-breaker guardrails**, **Human-in-the-Loop (`interrupt()` / `Command(resume=...)`)**, **time-travel state forking**, and **MongoDB checkpoint persistence with graceful `InMemorySaver` fallback**.

---

## 🏗️ Graph Architecture

```mermaid
flowchart TD
    START(["START"]) --> TRIAGE["triage_node (Category & Severity)"]

    TRIAGE -->|"severity == critical"| ESC["human_escalation_node (interrupt() HITL)"]
    TRIAGE -->|"standard ticket"| KB["knowledge_lookup_node (Company KB Search)"]

    KB --> DRAFT["draft_response_node (Grounded Draft / Revision)"]
    DRAFT --> CRITIC["quality_critic_node (Score 0-10 + Feedback)"]

    CRITIC -->|"score >= 8"| FIN["finalize_node"]
    CRITIC -->|"revision_count >= max_revisions (Loop Guard)"| ESC
    CRITIC -->|"score < 8 (Reflection Cycle)"| DRAFT

    ESC -->|"Command(resume: approve / reject)"| FIN
    ESC -->|"Command(resume: revise)"| DRAFT
    FIN --> END(["END"])
```

---

## 📂 Project Files

| File | Responsibility |
|---|---|
| [`docker-compose.yml`](docker-compose.yml) | MongoDB 7.0 container with root auth, persistent named volumes, and `mongosh` healthcheck |
| [`state.py`](state.py) | `SupportAgentState(TypedDict)` with `add_messages`, `merge_unique_strings`, `append_audit_trail`, and `step_count` (`operator.add`) |
| [`nodes.py`](nodes.py) | `triage_node`, `knowledge_lookup_node`, `draft_response_node`, `quality_critic_node`, `human_escalation_node` (`interrupt()`), and `finalize_node` (supports `--mock` and live `ChatOpenAI`) |
| [`checkpointer.py`](checkpointer.py) | `create_checkpointer()` factory returning `MongoDBSaver` when MongoDB is reachable and gracefully falling back to `InMemorySaver` otherwise |
| [`graph.py`](graph.py) | Compiles `StateGraph(SupportAgentState)` with conditional routers, priority-ordered loop guard, and Mermaid export |
| [`test_graph.py`](test_graph.py) | End-to-end verification script testing routing, reflection cycles, loop guard, HITL interrupt/resume, time-travel state forking, and streaming |
| [`_compat.py`](_compat.py) | Transparent bridge: uses genuine `langgraph` + `langchain_core` when installed, or provides a standalone pure-Python runtime for `--mock` verification without dependencies |

---

## 🚀 Quickstart

### Mode A: Standalone Verification (`--mock`)
Runs immediately with zero API keys, zero Docker containers, and zero external dependencies:

```bash
cd modules/09_langgraph_and_checkpointing/project_langgraph_support_agent
python3 test_graph.py --mock
```

### Mode B: Full Production Stack (MongoDB 7 + Live OpenAI)

```bash
# 1. Start MongoDB 7 with persistent storage and healthcheck
docker compose up -d

# 2. Configure environment variables
cp ../../../.env.example .env
# Ensure OPENAI_API_KEY and MONGO_URI are set in .env

# 3. Install dependencies (from repository root)
pip install -r ../../../requirements.txt

# 4. Run live verification
python3 test_graph.py --live
```

### Inspecting Persisted Checkpoints in MongoDB

```bash
docker exec -it langgraph_support_mongodb mongosh \
  -u admin -p password --authenticationDatabase admin \
  --eval "
    use langgraph_checkpoints;
    print('Checkpoints count:', db.checkpoints.countDocuments());
    print('Writes count:', db.checkpoint_writes.countDocuments());
    printjson(db.checkpoints.find({}, {thread_id: 1, checkpoint_id: 1, parent_checkpoint_id: 1}).limit(5).toArray());
  "
```
