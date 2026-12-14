"""Workspace & Knowledge MCP Tool Definitions and JSON-RPC 2.0 Registry.

Implements Module 13 (Model Context Protocol): standardized tool schemas,
JSON-RPC 2.0 request dispatch (`initialize`, `tools/list`, `tools/call`),
path-traversal-safe workspace reads, and Knowledge/Memory integration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.config import Settings
from app.rag_and_memory import HybridRAGAndMemory

MCP_PROTOCOL_VERSION = "2024-11-05"


@dataclass(frozen=True)
class MCPToolDefinition:
    """Metadata, JSON Schema, and handler for a single MCP tool."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]

    def to_mcp_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }

    def to_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


class MCPToolRegistry:
    """In-process & JSON-RPC 2.0 dispatcher for Enterprise Workspace & Knowledge tools."""

    def __init__(self, settings: Settings, rag_memory: HybridRAGAndMemory) -> None:
        self.settings = settings
        self.rag_memory = rag_memory
        self.workspace_root = Path(settings.workspace_root).resolve()
        self._tools: Dict[str, MCPToolDefinition] = {}
        self._register_builtin_tools()

    def register(self, tool: MCPToolDefinition) -> None:
        """Register an MCP tool definition."""
        self._tools[tool.name] = tool

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return MCP-compliant tool descriptors."""
        return [tool.to_mcp_dict() for tool in self._tools.values()]

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        """Convert registered MCP tools to OpenAI `tools` format."""
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute a registered tool directly with argument validation."""
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Unknown MCP tool '{name}'")
        args = arguments or {}
        required = tool.input_schema.get("required", [])
        for req_field in required:
            if req_field not in args or args[req_field] in (None, ""):
                raise ValueError(f"Missing required argument '{req_field}' for tool '{name}'")
        return tool.handler(args)

    def handle_jsonrpc(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a JSON-RPC 2.0 MCP request (`initialize`, `tools/list`, `tools/call`)."""
        req_id = request.get("id")
        if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            return self._rpc_error(req_id, -32600, "Invalid Request: expected JSON-RPC 2.0 envelope")

        method = request["method"]
        params = request.get("params") or {}
        if not isinstance(params, dict):
            return self._rpc_error(req_id, -32602, "Invalid params: expected JSON object")

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "enterprise-capstone-mcp",
                        "version": "1.0.0",
                    },
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return self._rpc_error(
                    req_id, -32602, "Invalid params: 'name' (str) and 'arguments' (object) required"
                )
            try:
                structured = self.call_tool(tool_name, arguments)
            except KeyError as exc:
                return self._rpc_error(req_id, -32601, str(exc))
            except ValueError as exc:
                return self._rpc_error(req_id, -32602, str(exc))
            except Exception as exc:  # noqa: BLE001
                return self._rpc_error(req_id, -32000, f"Tool execution failed: {exc}")

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(structured, indent=2)}],
                    "structuredContent": structured,
                    "isError": False,
                },
            }

        return self._rpc_error(req_id, -32601, f"Method '{method}' not found")

    @staticmethod
    def _rpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }

    def _register_builtin_tools(self) -> None:
        self.register(
            MCPToolDefinition(
                name="search_knowledge_base",
                description="Search enterprise semantic vector documents for grounded facts.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Semantic search query"},
                        "top_k": {"type": "integer", "default": 3},
                    },
                    "required": ["query"],
                },
                handler=self._tool_search_knowledge,
            )
        )
        self.register(
            MCPToolDefinition(
                name="query_entity_graph",
                description="Traverse Neo4j/property-graph entity relations matching a query.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "entity_query": {"type": "string"},
                        "max_hops": {"type": "integer", "default": 2},
                    },
                    "required": ["entity_query"],
                },
                handler=self._tool_query_graph,
            )
        )
        self.register(
            MCPToolDefinition(
                name="record_memory_fact",
                description="Reconcile and store a factual/episodic memory (ADD/UPDATE/NOOP).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "fact": {"type": "string"},
                        "memory_type": {"type": "string", "default": "factual"},
                        "key": {"type": "string"},
                    },
                    "required": ["user_id", "fact"],
                },
                handler=self._tool_record_memory,
            )
        )
        self.register(
            MCPToolDefinition(
                name="read_workspace_doc",
                description="Safely read a file inside the configured workspace root.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "relative_path": {"type": "string"},
                        "max_chars": {"type": "integer", "default": 2000},
                    },
                    "required": ["relative_path"],
                },
                handler=self._tool_read_workspace_doc,
            )
        )
        self.register(
            MCPToolDefinition(
                name="calculate_sla_budget",
                description="Calculate monthly/window error-budget downtime from availability SLA %.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "availability_percent": {"type": "number"},
                        "window_days": {"type": "integer", "default": 30},
                    },
                    "required": ["availability_percent"],
                },
                handler=self._tool_calculate_sla,
            )
        )

    def _tool_search_knowledge(self, args: Dict[str, Any]) -> Dict[str, Any]:
        top_k = int(args.get("top_k", 3))
        hits = self.rag_memory.vector_store.search(str(args["query"]), top_k=top_k)
        return {"hits": hits, "count": len(hits)}

    def _tool_query_graph(self, args: Dict[str, Any]) -> Dict[str, Any]:
        max_hops = int(args.get("max_hops", 2))
        paths = self.rag_memory.graph_store.lookup_entity_paths(
            str(args["entity_query"]), max_hops=max_hops
        )
        return {"paths": paths, "count": len(paths)}

    def _tool_record_memory(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.rag_memory.memory_layer.reconcile_and_store(
            user_id=str(args["user_id"]),
            text=str(args["fact"]),
            memory_type=str(args.get("memory_type", "factual")),
            key=args.get("key"),
        )

    def _tool_read_workspace_doc(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rel = str(args["relative_path"])
        max_chars = int(args.get("max_chars", 2000))
        candidate = (self.workspace_root / rel).resolve()
        # Prevent path traversal outside workspace_root
        if candidate != self.workspace_root and self.workspace_root not in candidate.parents:
            raise ValueError(f"Access denied: path '{rel}' escapes workspace root")
        if not candidate.is_file():
            raise ValueError(f"File not found in workspace: '{rel}'")
        content = candidate.read_text(encoding="utf-8", errors="replace")[:max_chars]
        return {"path": rel, "content": content, "truncated": len(content) == max_chars}

    @staticmethod
    def _tool_calculate_sla(args: Dict[str, Any]) -> Dict[str, Any]:
        availability = float(args["availability_percent"])
        if not (0.0 < availability <= 100.0):
            raise ValueError("availability_percent must be in (0, 100]")
        window_days = int(args.get("window_days", 30))
        if window_days <= 0:
            raise ValueError("window_days must be > 0")
        total_seconds = window_days * 86400
        allowed_downtime_seconds = round(total_seconds * (1.0 - availability / 100.0), 2)
        return {
            "availability_percent": availability,
            "window_days": window_days,
            "allowed_downtime_seconds": allowed_downtime_seconds,
            "allowed_downtime_minutes": round(allowed_downtime_seconds / 60.0, 2),
        }
