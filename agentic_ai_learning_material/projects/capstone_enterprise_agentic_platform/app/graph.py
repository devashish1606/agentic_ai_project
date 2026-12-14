"""Cyclic Agentic Workflow & MongoDB Checkpointer Factory.

Implements Module 09 (LangGraph & MongoDB Checkpointing):
`Triage -> RetrieveContext -> ReasonAndCallMCPTools -> QualityCritic -> Checkpoint`
with a cyclic critic retry edge, explicit `max_steps` loop guard, and
thread-based checkpoint persistence/resumption.
"""

from __future__ import annotations

import argparse
import copy
import json
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, TypedDict

from app.config import Settings, get_settings
from app.llm_router import LLMMessage, LLMRouter
from app.mcp_tools import MCPToolRegistry
from app.rag_and_memory import HybridRAGAndMemory

END = "__END__"


class AgentGraphState(TypedDict, total=False):
    """Typed state flowing across cyclic workflow nodes."""

    thread_id: str
    user_id: str
    query: str
    attachments: List[Dict[str, Any]]
    history: List[Dict[str, str]]
    turn_count: int
    intent: str
    priority: str
    retrieved_context: Dict[str, Any]
    tool_observations: List[Dict[str, Any]]
    draft_answer: str
    critic_verdict: str
    critic_score: float
    critic_feedback: str
    critic_retries: int
    step_count: int
    max_steps: int
    loop_guard_triggered: bool
    checkpoint_id: str
    trace: List[str]
    provider_used: str


class BaseCheckpointer:
    """Minimal checkpointer contract compatible with LangGraph thread resumption."""

    def save(self, thread_id: str, state: Dict[str, Any]) -> str:
        raise NotImplementedError

    def load(self, thread_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def list_checkpoints(self, thread_id: str) -> List[Dict[str, Any]]:
        raise NotImplementedError


class InMemoryCheckpointer(BaseCheckpointer):
    """Thread-safe JSON-cloned checkpointer for tests and local `--mock` runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshots: Dict[str, List[Dict[str, Any]]] = {}

    def save(self, thread_id: str, state: Dict[str, Any]) -> str:
        checkpoint_id = str(uuid.uuid4())
        entry = {
            "checkpoint_id": checkpoint_id,
            "thread_id": thread_id,
            "saved_at": time.time(),
            "state": copy.deepcopy(state),
        }
        with self._lock:
            self._snapshots.setdefault(thread_id, []).append(entry)
        return checkpoint_id

    def load(self, thread_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entries = self._snapshots.get(thread_id)
            if not entries:
                return None
            return copy.deepcopy(entries[-1]["state"])

    def list_checkpoints(self, thread_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._snapshots.get(thread_id, []))


class MongoCheckpointerAdapter(BaseCheckpointer):
    """Production MongoDB checkpointer wrapping pymongo / langgraph-checkpoint-mongodb."""

    def __init__(self, mongo_uri: str, db_name: str) -> None:
        from pymongo import MongoClient  # type: ignore

        self._client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
        self._collection = self._client[db_name]["workflow_checkpoints"]
        self._collection.create_index([("thread_id", 1), ("saved_at", -1)])

    def save(self, thread_id: str, state: Dict[str, Any]) -> str:
        checkpoint_id = str(uuid.uuid4())
        doc = {
            "checkpoint_id": checkpoint_id,
            "thread_id": thread_id,
            "saved_at": time.time(),
            "state": copy.deepcopy(state),
        }
        self._collection.insert_one(doc)
        return checkpoint_id

    def load(self, thread_id: str) -> Optional[Dict[str, Any]]:
        doc = self._collection.find_one(
            {"thread_id": thread_id},
            sort=[("saved_at", -1)],
        )
        if not doc:
            return None
        return doc.get("state")

    def list_checkpoints(self, thread_id: str) -> List[Dict[str, Any]]:
        cursor = self._collection.find(
            {"thread_id": thread_id},
            {"_id": 0},
            sort=[("saved_at", 1)],
        )
        return list(cursor)


def get_checkpointer(settings: Settings) -> BaseCheckpointer:
    """Factory returning MongoDB checkpointer in live mode or InMemoryCheckpointer fallback."""
    if not settings.mock_mode and settings.mongo_uri:
        try:
            adapter = MongoCheckpointerAdapter(settings.mongo_uri, settings.mongo_db_name)
            adapter._client.admin.command("ping")
            return adapter
        except Exception:  # noqa: BLE001
            pass
    return InMemoryCheckpointer()


def get_langgraph_mongodb_saver(settings: Settings) -> Any:
    """Optional real `langgraph-checkpoint-mongodb` MongoDBSaver factory when installed."""
    if settings.mock_mode:
        return None
    try:
        from langgraph.checkpoint.mongodb import MongoDBSaver  # type: ignore
        from pymongo import MongoClient  # type: ignore

        client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=3000)
        return MongoDBSaver(client, db_name=settings.mongo_db_name)
    except Exception:  # noqa: BLE001
        return None


NodeFn = Callable[[AgentGraphState], Dict[str, Any]]
RouterFn = Callable[[AgentGraphState], str]


class CyclicStateGraph:
    """Lightweight LangGraph-compatible StateGraph engine with loop-guard safety."""

    def __init__(self) -> None:
        self._nodes: Dict[str, NodeFn] = {}
        self._edges: Dict[str, str] = {}
        self._conditional_edges: Dict[str, RouterFn] = {}
        self._entry_point: Optional[str] = None

    def add_node(self, name: str, fn: NodeFn) -> None:
        self._nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self._entry_point = name

    def add_edge(self, src: str, dst: str) -> None:
        self._edges[src] = dst

    def add_conditional_edges(self, src: str, router: RouterFn) -> None:
        self._conditional_edges[src] = router

    def invoke(self, initial_state: AgentGraphState) -> AgentGraphState:
        if self._entry_point is None:
            raise RuntimeError("Entry point is not set on CyclicStateGraph.")

        state: AgentGraphState = copy.deepcopy(initial_state)
        state.setdefault("trace", [])
        state.setdefault("step_count", 0)
        state.setdefault("critic_retries", 0)
        state.setdefault("tool_observations", [])
        state.setdefault("loop_guard_triggered", False)

        current: str = self._entry_point
        max_steps = int(state.get("max_steps", 8))

        while current != END:
            if state["step_count"] >= max_steps and current != "Checkpoint":
                state["loop_guard_triggered"] = True
                current = "Checkpoint"

            node_fn = self._nodes[current]
            state["step_count"] += 1
            state["trace"].append(current)
            patch = node_fn(state)
            if patch:
                state.update(patch)

            if current in self._conditional_edges:
                current = self._conditional_edges[current](state)
            elif current in self._edges:
                current = self._edges[current]
            else:
                current = END

        return state


class EnterpriseAgentWorkflow:
    """Orchestrates Triage, Hybrid RAG+Graph Retrieval, MCP Tools, Critic Loop, and Checkpointing."""

    def __init__(
        self,
        settings: Settings,
        llm_router: Optional[LLMRouter] = None,
        rag_memory: Optional[HybridRAGAndMemory] = None,
        mcp_registry: Optional[MCPToolRegistry] = None,
        checkpointer: Optional[BaseCheckpointer] = None,
    ) -> None:
        self.settings = settings
        self.llm_router = llm_router or LLMRouter(settings)
        self.rag_memory = rag_memory or HybridRAGAndMemory(settings)
        self.mcp_registry = mcp_registry or MCPToolRegistry(settings, self.rag_memory)
        self.checkpointer = checkpointer or get_checkpointer(settings)
        self.graph = self._build_graph()

    def _build_graph(self) -> CyclicStateGraph:
        graph = CyclicStateGraph()
        graph.add_node("Triage", self._node_triage)
        graph.add_node("RetrieveContext", self._node_retrieve_context)
        graph.add_node("ReasonAndCallMCPTools", self._node_reason_and_call_tools)
        graph.add_node("QualityCritic", self._node_quality_critic)
        graph.add_node("Checkpoint", self._node_checkpoint)

        graph.set_entry_point("Triage")
        graph.add_edge("Triage", "RetrieveContext")
        graph.add_edge("RetrieveContext", "ReasonAndCallMCPTools")
        graph.add_edge("ReasonAndCallMCPTools", "QualityCritic")
        graph.add_conditional_edges("QualityCritic", self._route_after_critic)
        graph.add_edge("Checkpoint", END)
        return graph

    def _node_triage(self, state: AgentGraphState) -> Dict[str, Any]:
        resp = self.llm_router.complete(
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "You are triage_classifier. Return JSON with keys "
                        "intent, priority, rationale."
                    ),
                ),
                LLMMessage(role="user", content=state["query"]),
            ],
            response_format={"type": "json_object"},
        )
        try:
            parsed = json.loads(resp.content)
        except json.JSONDecodeError:
            parsed = {"intent": "rag_query", "priority": "normal"}
        return {
            "intent": parsed.get("intent", "rag_query"),
            "priority": parsed.get("priority", "normal"),
            "provider_used": resp.provider,
        }

    def _node_retrieve_context(self, state: AgentGraphState) -> Dict[str, Any]:
        ctx = self.rag_memory.retrieve(
            query=state["query"],
            user_id=state.get("user_id", "default-user"),
            top_k_docs=3,
            top_k_memories=3,
        )
        return {"retrieved_context": ctx}

    def _node_reason_and_call_tools(self, state: AgentGraphState) -> Dict[str, Any]:
        observations = list(state.get("tool_observations", []))
        obs_flag = "true" if observations else "false"
        ctx_summary = json.dumps(state.get("retrieved_context", {}), default=str)[:1500]
        feedback = state.get("critic_feedback", "")
        history_snippet = json.dumps(state.get("history", [])[-4:])

        prompt = (
            f"Intent={state.get('intent')} | tool_observations_present={obs_flag}\n"
            f"History={history_snippet}\n"
            f"HybridContext={ctx_summary}\n"
            f"PriorToolObservations={json.dumps(observations)}\n"
            f"CriticFeedback={feedback}\n"
            f"UserQuery={state['query']}"
        )

        tools = self.mcp_registry.to_openai_tools()
        resp = self.llm_router.complete(
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "You are an Enterprise AI Reasoner. Ground answers in HybridContext "
                        "and invoke MCP tools when structured lookup or computation is needed."
                    ),
                ),
                LLMMessage(role="user", content=prompt),
            ],
            tools=tools,
        )

        # Execute requested MCP tools via JSON-RPC 2.0 `tools/call`
        if resp.tool_calls:
            for call in resp.tool_calls:
                rpc_req = {
                    "jsonrpc": "2.0",
                    "id": call.get("id") or str(uuid.uuid4()),
                    "method": "tools/call",
                    "params": {
                        "name": call["name"],
                        "arguments": call.get("arguments", {}),
                    },
                }
                rpc_resp = self.mcp_registry.handle_jsonrpc(rpc_req)
                observations.append(
                    {
                        "tool": call["name"],
                        "arguments": call.get("arguments", {}),
                        "result": rpc_resp.get("result", rpc_resp.get("error")),
                    }
                )

            # Follow-up synthesis call incorporating tool observations
            synth = self.llm_router.complete(
                messages=[
                    LLMMessage(
                        role="system",
                        content="Synthesize the final answer using the MCP tool results and RAG context.",
                    ),
                    LLMMessage(
                        role="user",
                        content=(
                            f"tool_observations_present=true\n"
                            f"ToolResults={json.dumps(observations)}\n"
                            f"UserQuery={state['query']}"
                        ),
                    ),
                ]
            )
            draft_answer = synth.content
            provider_used = synth.provider
        else:
            draft_answer = resp.content
            provider_used = resp.provider

        return {
            "tool_observations": observations,
            "draft_answer": draft_answer,
            "provider_used": provider_used,
        }

    def _node_quality_critic(self, state: AgentGraphState) -> Dict[str, Any]:
        attempt = state.get("critic_retries", 0) + 1
        resp = self.llm_router.complete(
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "You are quality_critic. Evaluate groundedness and completeness. "
                        "Return JSON: {verdict: 'PASS'|'RETRY', score: float, feedback: str}."
                    ),
                ),
                LLMMessage(
                    role="user",
                    content=(
                        f"attempt={attempt}\n"
                        f"query={state['query']}\n"
                        f"draft={state.get('draft_answer', '')}"
                    ),
                ),
            ],
            response_format={"type": "json_object"},
        )
        try:
            parsed = json.loads(resp.content)
        except json.JSONDecodeError:
            parsed = {"verdict": "PASS", "score": 0.9, "feedback": "Accepted"}

        verdict = str(parsed.get("verdict", "PASS")).upper()
        retries = state.get("critic_retries", 0)
        if verdict == "RETRY":
            retries += 1

        return {
            "critic_verdict": verdict,
            "critic_score": float(parsed.get("score", 0.9)),
            "critic_feedback": str(parsed.get("feedback", "")),
            "critic_retries": retries,
        }

    def _route_after_critic(self, state: AgentGraphState) -> str:
        if (
            state.get("critic_verdict") == "RETRY"
            and state.get("critic_retries", 0) <= 2
            and state.get("step_count", 0) < state.get("max_steps", 8) - 1
        ):
            return "ReasonAndCallMCPTools"
        if state.get("critic_verdict") == "RETRY":
            state["loop_guard_triggered"] = True
        return "Checkpoint"

    def _node_checkpoint(self, state: AgentGraphState) -> Dict[str, Any]:
        history = list(state.get("history", []))
        history.append({"role": "user", "content": state["query"]})
        history.append({"role": "assistant", "content": state.get("draft_answer", "")})

        # Reconcile episodic summary into MemoryLayer
        self.rag_memory.memory_layer.reconcile_and_store(
            user_id=state.get("user_id", "default-user"),
            text=f"Asked about '{state['query'][:100]}' (intent={state.get('intent')})",
            memory_type="episodic",
        )

        persisted_state = dict(state)
        persisted_state["history"] = history
        persisted_state["turn_count"] = state.get("turn_count", 0) + 1
        checkpoint_id = self.checkpointer.save(state["thread_id"], persisted_state)
        return {
            "history": history,
            "turn_count": persisted_state["turn_count"],
            "checkpoint_id": checkpoint_id,
        }

    def run(
        self,
        query: str,
        thread_id: Optional[str] = None,
        user_id: str = "default-user",
        attachments: Optional[List[Dict[str, Any]]] = None,
        max_steps: Optional[int] = None,
    ) -> AgentGraphState:
        """Execute (or resume via `thread_id`) the cyclic LangGraph workflow."""
        tid = thread_id or str(uuid.uuid4())
        prior = self.checkpointer.load(tid) or {}

        initial_state: AgentGraphState = {
            "thread_id": tid,
            "user_id": user_id,
            "query": query,
            "attachments": attachments or [],
            "history": list(prior.get("history", [])),
            "turn_count": int(prior.get("turn_count", 0)),
            "tool_observations": [],
            "critic_retries": 0,
            "critic_feedback": "",
            "step_count": 0,
            "max_steps": max_steps or self.settings.max_graph_steps,
            "loop_guard_triggered": False,
            "trace": [],
        }
        return self.graph.invoke(initial_state)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Enterprise Agentic Workflow CLI")
    parser.add_argument("--query", required=True, help="User prompt to execute")
    parser.add_argument("--thread-id", default="cli-thread-1", help="Checkpoint thread ID")
    parser.add_argument("--user-id", default="cli-user", help="Tenant/User ID for memory")
    parser.add_argument("--mock", action="store_true", help="Run in deterministic mock mode")
    args = parser.parse_args()

    settings = get_settings(mock_override=True if args.mock else None)
    workflow = EnterpriseAgentWorkflow(settings)
    result = workflow.run(query=args.query, thread_id=args.thread_id, user_id=args.user_id)
    print(
        json.dumps(
            {
                "thread_id": result["thread_id"],
                "checkpoint_id": result.get("checkpoint_id"),
                "turn_count": result.get("turn_count"),
                "intent": result.get("intent"),
                "trace": result.get("trace"),
                "critic_verdict": result.get("critic_verdict"),
                "loop_guard_triggered": result.get("loop_guard_triggered"),
                "answer": result.get("draft_answer"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _cli()
