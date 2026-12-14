"""Enterprise Agentic AI Platform — Unified Capstone Package.

Integrates Multi-Provider LLM Routing, Hybrid RAG + Episodic/Factual/Graph
Memory, MCP JSON-RPC Tooling, Cyclic LangGraph Orchestration with MongoDB
Checkpointing, and Async RQ/Valkey Workers behind a FastAPI Gateway.
"""

from app.config import Settings, get_settings

__all__ = ["Settings", "get_settings"]
__version__ = "1.0.0"
