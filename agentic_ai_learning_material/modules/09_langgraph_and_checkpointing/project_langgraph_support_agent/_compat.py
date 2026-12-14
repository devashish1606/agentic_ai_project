"""
Compatibility bridge for running the LangGraph Support Agent either:
1. With genuine `langgraph` + `langchain_core` (production / full environment), OR
2. Standalone in pure Python (`--mock` mode) when external packages are not installed.
"""

from __future__ import annotations

import contextvars
import copy
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union, get_args, get_origin, get_type_hints

try:
    from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.errors import GraphRecursionError
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.types import Command, interrupt

    USING_REAL_LANGGRAPH = True

except ImportError:
    USING_REAL_LANGGRAPH = False

    START = "__start__"
    END = "__end__"

    class GraphRecursionError(RuntimeError):
        """Raised when graph execution exceeds config['recursion_limit']."""

    @dataclass
    class BaseMessage:
        content: str
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        name: Optional[str] = None
        type: str = "base"

    @dataclass
    class HumanMessage(BaseMessage):
        type: str = "human"

    @dataclass
    class AIMessage(BaseMessage):
        type: str = "ai"
        tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @dataclass
    class SystemMessage(BaseMessage):
        type: str = "system"

    @dataclass
    class RemoveMessage:
        id: str
        type: str = "remove"

    AnyMessage = Union[HumanMessage, AIMessage, SystemMessage, BaseMessage]

    def _coerce_message(item: Any) -> BaseMessage | RemoveMessage:
        if isinstance(item, (BaseMessage, RemoveMessage)):
            return item
        if isinstance(item, tuple) and len(item) == 2:
            role, content = item
            role_l = str(role).lower()
            if role_l in ("human", "user"):
                return HumanMessage(content=str(content))
            if role_l in ("ai", "assistant"):
                return AIMessage(content=str(content))
            if role_l == "system":
                return SystemMessage(content=str(content))
            return BaseMessage(content=str(content), type=role_l)
        if isinstance(item, dict):
            role = str(item.get("role") or item.get("type") or "human").lower()
            content = str(item.get("content", ""))
            msg_id = item.get("id") or str(uuid.uuid4())
            if role in ("human", "user"):
                return HumanMessage(content=content, id=msg_id)
            if role in ("ai", "assistant"):
                return AIMessage(content=content, id=msg_id)
            if role == "system":
                return SystemMessage(content=content, id=msg_id)
            return BaseMessage(content=content, id=msg_id, type=role)
        raise TypeError(f"Unsupported message format: {type(item)!r}")

    def add_messages(
        left: list[AnyMessage] | None,
        right: list[Any] | Any,
    ) -> list[AnyMessage]:
        """Mirror LangGraph's ID-aware message reducer with RemoveMessage support."""
        merged: list[AnyMessage] = list(left or [])
        incoming = right if isinstance(right, list) else [right]
        id_to_index = {m.id: idx for idx, m in enumerate(merged)}

        for raw in incoming:
            msg = _coerce_message(raw)
            if isinstance(msg, RemoveMessage):
                if msg.id == "__remove_all__":
                    merged.clear()
                    id_to_index.clear()
                elif msg.id in id_to_index:
                    idx = id_to_index[msg.id]
                    merged.pop(idx)
                    id_to_index = {m.id: i for i, m in enumerate(merged)}
            else:
                if msg.id in id_to_index:
                    merged[id_to_index[msg.id]] = msg
                else:
                    id_to_index[msg.id] = len(merged)
                    merged.append(msg)
        return merged

    @dataclass
    class Command:
        update: Optional[dict[str, Any]] = None
        goto: Optional[Union[str, Sequence[str]]] = None
        resume: Any = None

    class _GraphInterrupt(BaseException):
        def __init__(self, value: Any) -> None:
            super().__init__("GraphInterrupt")
            self.value = value

    @dataclass
    class _InterruptObj:
        value: Any

    @dataclass
    class _TaskSnapshot:
        name: str
        interrupts: tuple[_InterruptObj, ...] = ()

    _RESUME_QUEUE_VAR: contextvars.ContextVar[Optional[list[Any]]] = contextvars.ContextVar(
        "_lg_compat_resume_queue", default=None
    )

    def interrupt(value: Any) -> Any:
        """Pause node execution on first run; return resume payload on Command(resume=...)."""
        queue = _RESUME_QUEUE_VAR.get()
        if queue:
            return queue.pop(0)
        raise _GraphInterrupt(value)

    @dataclass
    class StateSnapshot:
        values: dict[str, Any]
        next: tuple[str, ...]
        config: dict[str, Any]
        metadata: dict[str, Any]
        created_at: str
        parent_config: Optional[dict[str, Any]] = None
        tasks: tuple[_TaskSnapshot, ...] = ()

    class InMemorySaver:
        """Minimal faithful in-memory checkpoint store keyed by thread_id & checkpoint_id."""

        def __init__(self) -> None:
            self._threads: dict[str, list[StateSnapshot]] = {}
            self._by_id: dict[tuple[str, str], StateSnapshot] = {}

        def put(self, snapshot: StateSnapshot) -> None:
            thread_id = snapshot.config["configurable"]["thread_id"]
            ckpt_id = snapshot.config["configurable"]["checkpoint_id"]
            self._threads.setdefault(thread_id, []).append(snapshot)
            self._by_id[(thread_id, ckpt_id)] = snapshot

        def get(self, config: dict[str, Any]) -> Optional[StateSnapshot]:
            cfg = config.get("configurable", {})
            thread_id = cfg.get("thread_id")
            if not thread_id:
                return None
            ckpt_id = cfg.get("checkpoint_id")
            if ckpt_id:
                return self._by_id.get((thread_id, ckpt_id))
            snaps = self._threads.get(thread_id, [])
            return snaps[-1] if snaps else None

        def list_history(self, config: dict[str, Any]) -> list[StateSnapshot]:
            thread_id = config.get("configurable", {}).get("thread_id")
            if not thread_id:
                return []
            return list(reversed(self._threads.get(thread_id, [])))

    class _GraphDrawable:
        def __init__(self, nodes: dict[str, Any], edges: list[tuple[str, str]], cond_edges: dict[str, dict[str, str]]) -> None:
            self._nodes = nodes
            self._edges = edges
            self._cond_edges = cond_edges

        def draw_mermaid(self) -> str:
            lines = ["flowchart TD", '    __start__(["START"])', '    __end__(["END"])']
            for name in self._nodes:
                lines.append(f'    {name}["{name}"]')
            for src, dst in self._edges:
                lines.append(f"    {src} --> {dst}")
            for src, path_map in self._cond_edges.items():
                for label, dst in path_map.items():
                    lines.append(f'    {src} -. "{label}" .-> {dst}')
            return "\n".join(lines)

    class CompiledStateGraph:
        def __init__(
            self,
            schema: Any,
            nodes: dict[str, Callable[..., Any]],
            edges: list[tuple[str, str]],
            cond_edges: dict[str, tuple[Callable[..., Any], dict[str, str]]],
            checkpointer: Optional[InMemorySaver] = None,
            interrupt_before: Optional[Sequence[str]] = None,
        ) -> None:
            self._schema = schema
            self._nodes = nodes
            self._edges = edges
            self._cond_edges = cond_edges
            self._checkpointer = checkpointer
            self._interrupt_before = set(interrupt_before or [])
            self._reducers = self._extract_reducers(schema)
            self._adj: dict[str, list[str]] = {}
            for src, dst in edges:
                self._adj.setdefault(src, []).append(dst)

        @staticmethod
        def _extract_reducers(schema: Any) -> dict[str, Callable[[Any, Any], Any]]:
            reducers: dict[str, Callable[[Any, Any], Any]] = {}
            try:
                hints = get_type_hints(schema, include_extras=True)
            except Exception:
                hints = {}
            for field_name, hint in hints.items():
                if get_origin(hint) is Annotated:
                    args = get_args(hint)
                    if len(args) >= 2 and callable(args[1]):
                        reducers[field_name] = args[1]
            return reducers

        def _default_for_field(self, field_name: str) -> Any:
            try:
                hints = get_type_hints(self._schema, include_extras=False)
                hint = hints.get(field_name)
                origin = get_origin(hint) or hint
                if origin is list:
                    return []
                if origin is int:
                    return 0
                if origin is dict:
                    return {}
            except Exception:
                pass
            return None

        def _apply_update(self, state: dict[str, Any], delta: Optional[dict[str, Any]]) -> dict[str, Any]:
            if not delta:
                return copy.deepcopy(state)
            next_state = copy.deepcopy(state)
            for key, val in delta.items():
                if key in self._reducers:
                    current = next_state.get(key, self._default_for_field(key))
                    next_state[key] = self._reducers[key](current, val)
                else:
                    next_state[key] = copy.deepcopy(val)
            return next_state

        def _next_nodes_from(self, node_name: str, state: dict[str, Any]) -> tuple[str, ...]:
            if node_name in self._cond_edges:
                router_fn, path_map = self._cond_edges[node_name]
                route_key = router_fn(state)
                if isinstance(route_key, list):
                    return tuple(path_map.get(k, k) for k in route_key)
                target = path_map.get(route_key, route_key)
                return (target,)
            targets = self._adj.get(node_name, [])
            return tuple(targets) if targets else (END,)

        def _save_snapshot(
            self,
            config: dict[str, Any],
            state: dict[str, Any],
            next_nodes: tuple[str, ...],
            step: int,
            source: str,
            parent_config: Optional[dict[str, Any]],
            tasks: tuple[_TaskSnapshot, ...] = (),
        ) -> dict[str, Any]:
            thread_id = config.get("configurable", {}).get("thread_id")
            ckpt_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}-{uuid.uuid4().hex[:8]}"
            snap_config = {"configurable": {"thread_id": thread_id, "checkpoint_id": ckpt_id}}
            if self._checkpointer is not None and thread_id:
                snap = StateSnapshot(
                    values=copy.deepcopy(state),
                    next=next_nodes,
                    config=snap_config,
                    metadata={"step": step, "source": source},
                    created_at=datetime.now(timezone.utc).isoformat(),
                    parent_config=parent_config,
                    tasks=tasks,
                )
                self._checkpointer.put(snap)
            return snap_config

        def get_graph(self, xray: bool = False) -> _GraphDrawable:
            cond_maps = {src: pm for src, (_, pm) in self._cond_edges.items()}
            return _GraphDrawable(self._nodes, self._edges, cond_maps)

        def get_state(self, config: dict[str, Any]) -> StateSnapshot:
            if self._checkpointer is None:
                raise ValueError("Graph has no checkpointer configured.")
            snap = self._checkpointer.get(config)
            if snap is None:
                return StateSnapshot(values={}, next=(), config=config, metadata={}, created_at="")
            return snap

        def get_state_history(self, config: dict[str, Any]) -> Iterable[StateSnapshot]:
            if self._checkpointer is None:
                return []
            return self._checkpointer.list_history(config)

        def update_state(
            self,
            config: dict[str, Any],
            values: dict[str, Any],
            as_node: Optional[str] = None,
        ) -> dict[str, Any]:
            if self._checkpointer is None:
                raise ValueError("Graph has no checkpointer configured.")
            base = self._checkpointer.get(config)
            if base is None:
                raise ValueError("Cannot update_state: no checkpoint found for config.")
            merged = self._apply_update(base.values, values)
            if as_node:
                next_nodes = self._next_nodes_from(as_node, merged)
            else:
                next_nodes = base.next
            step = int(base.metadata.get("step", 0)) + 1
            return self._save_snapshot(
                config=base.config,
                state=merged,
                next_nodes=next_nodes,
                step=step,
                source=f"update:{as_node or 'external'}",
                parent_config=base.config,
            )

        def stream(
            self,
            input_data: Optional[Union[dict[str, Any], Command]],
            config: Optional[dict[str, Any]] = None,
            stream_mode: str = "updates",
        ) -> Iterable[dict[str, Any]]:
            cfg = copy.deepcopy(config or {})
            recursion_limit = int(cfg.get("recursion_limit", 25))
            has_thread = bool(cfg.get("configurable", {}).get("thread_id"))

            state: dict[str, Any] = {}
            parent_cfg: Optional[dict[str, Any]] = None
            step = 0
            resume_payload: Any = None
            resuming = False

            if isinstance(input_data, Command):
                resuming = True
                resume_payload = input_data.resume

            if self._checkpointer is not None and has_thread:
                existing = self._checkpointer.get(cfg)
                if existing is not None and (input_data is None or resuming):
                    state = copy.deepcopy(existing.values)
                    parent_cfg = existing.config
                    step = int(existing.metadata.get("step", 0))
                    active_nodes = list(existing.next)
                else:
                    if existing is not None:
                        state = copy.deepcopy(existing.values)
                        parent_cfg = existing.config
                        step = int(existing.metadata.get("step", 0))
                    if isinstance(input_data, dict):
                        state = self._apply_update(state, input_data)
                    active_nodes = list(self._next_nodes_from(START, state))
                    parent_cfg = self._save_snapshot(
                        cfg, state, tuple(active_nodes), step, "input", parent_cfg
                    )
            else:
                if isinstance(input_data, dict):
                    state = self._apply_update(state, input_data)
                active_nodes = list(self._next_nodes_from(START, state))

            steps_executed = 0
            while active_nodes:
                active_nodes = [n for n in active_nodes if n != END]
                if not active_nodes:
                    break

                steps_executed += 1
                if steps_executed > recursion_limit:
                    raise GraphRecursionError(
                        f"Recursion limit of {recursion_limit} reached without hitting END."
                    )

                next_wave: list[str] = []
                for node_name in active_nodes:
                    if node_name in self._interrupt_before and not resuming:
                        parent_cfg = self._save_snapshot(
                            cfg, state, tuple(active_nodes), step, "interrupt_before", parent_cfg
                        )
                        if stream_mode == "values":
                            yield copy.deepcopy(state)
                        return

                    fn = self._nodes[node_name]
                    token = None
                    if resuming and resume_payload is not None:
                        token = _RESUME_QUEUE_VAR.set([resume_payload])
                        resuming = False
                        resume_payload = None

                    try:
                        # Pass config only if node accepts 2 arguments
                        import inspect
                        sig = inspect.signature(fn)
                        if len(sig.parameters) >= 2:
                            result = fn(copy.deepcopy(state), cfg)
                        else:
                            result = fn(copy.deepcopy(state))
                    except _GraphInterrupt as intr:
                        step += 1
                        intr_obj = _InterruptObj(value=intr.value)
                        task_snap = _TaskSnapshot(name=node_name, interrupts=(intr_obj,))
                        parent_cfg = self._save_snapshot(
                            cfg,
                            state,
                            (node_name,),
                            step,
                            "interrupt",
                            parent_cfg,
                            tasks=(task_snap,),
                        )
                        yield {"__interrupt__": [intr_obj]}
                        return
                    finally:
                        if token is not None:
                            _RESUME_QUEUE_VAR.reset(token)

                    step += 1
                    if isinstance(result, Command):
                        delta = result.update or {}
                        state = self._apply_update(state, delta)
                        if result.goto is not None:
                            targets = (
                                list(result.goto)
                                if isinstance(result.goto, (list, tuple))
                                else [result.goto]
                            )
                        else:
                            targets = list(self._next_nodes_from(node_name, state))
                    else:
                        delta = result or {}
                        state = self._apply_update(state, delta)
                        targets = list(self._next_nodes_from(node_name, state))

                    parent_cfg = self._save_snapshot(
                        cfg, state, tuple(targets), step, node_name, parent_cfg
                    )
                    if stream_mode == "updates":
                        yield {node_name: delta}
                    elif stream_mode == "values":
                        yield copy.deepcopy(state)
                    elif stream_mode == "debug":
                        yield {"step": step, "node": node_name, "delta": delta, "next": targets}

                    for t in targets:
                        if t not in next_wave:
                            next_wave.append(t)

                active_nodes = next_wave

        def invoke(
            self,
            input_data: Optional[Union[dict[str, Any], Command]],
            config: Optional[dict[str, Any]] = None,
        ) -> dict[str, Any]:
            last_interrupt = None
            for chunk in self.stream(input_data, config=config, stream_mode="updates"):
                if "__interrupt__" in chunk:
                    last_interrupt = chunk["__interrupt__"]

            cfg = config or {}
            thread_id = cfg.get("configurable", {}).get("thread_id")
            if self._checkpointer is not None and thread_id:
                latest_cfg = {"configurable": {"thread_id": thread_id}}
                final_state = copy.deepcopy(self.get_state(latest_cfg).values)
            else:
                # Re-run values mode if no checkpointer
                final_state = {}
                for val in self.stream(input_data, config=config, stream_mode="values"):
                    if "__interrupt__" in val:
                        last_interrupt = val["__interrupt__"]
                    else:
                        final_state = val

            if last_interrupt is not None:
                final_state["__interrupt__"] = last_interrupt
            return final_state

    class StateGraph:
        def __init__(self, state_schema: Any, **kwargs: Any) -> None:
            self._schema = state_schema
            self._nodes: dict[str, Callable[..., Any]] = {}
            self._edges: list[tuple[str, str]] = []
            self._cond_edges: dict[str, tuple[Callable[..., Any], dict[str, str]]] = {}

        def add_node(self, name: str, fn: Callable[..., Any], **kwargs: Any) -> None:
            self._nodes[name] = fn

        def add_edge(self, source: str, target: str) -> None:
            self._edges.append((source, target))

        def add_conditional_edges(
            self,
            source: str,
            path_fn: Callable[..., Any],
            path_map: Optional[dict[str, str]] = None,
        ) -> None:
            resolved_map = path_map or {}
            self._cond_edges[source] = (path_fn, resolved_map)

        def compile(
            self,
            checkpointer: Optional[InMemorySaver] = None,
            interrupt_before: Optional[Sequence[str]] = None,
            **kwargs: Any,
        ) -> CompiledStateGraph:
            return CompiledStateGraph(
                schema=self._schema,
                nodes=self._nodes,
                edges=self._edges,
                cond_edges=self._cond_edges,
                checkpointer=checkpointer,
                interrupt_before=interrupt_before,
            )
