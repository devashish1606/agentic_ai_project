"""FastAPI Enterprise Gateway for Sync Chat, Async RQ Jobs, Health & MCP RPC.

Exposes:
- `GET  /health`           -> Deep readiness & circuit-breaker diagnostics
- `POST /v1/chat/sync`     -> Synchronous cyclic LangGraph execution
- `POST /v1/chat/enqueue`  -> HTTP 202 async RQ/Valkey enqueueing
- `GET  /v1/jobs/{job_id}` -> Poll async job status and output
- `POST /v1/mcp/rpc`       -> JSON-RPC 2.0 MCP tool endpoint
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.graph import EnterpriseAgentWorkflow
from app.llm_router import LLMRouter
from app.mcp_tools import MCPToolRegistry
from app.rag_and_memory import HybridRAGAndMemory
from app.tasks import AsyncChatJobPayload, JobQueueService


class PlatformService:
    """Framework-agnostic gateway service backing FastAPI routes and unit tests."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.llm_router = LLMRouter(self.settings)
        self.rag_memory = HybridRAGAndMemory(self.settings)
        self.mcp_registry = MCPToolRegistry(self.settings, self.rag_memory)
        self.workflow = EnterpriseAgentWorkflow(
            settings=self.settings,
            llm_router=self.llm_router,
            rag_memory=self.rag_memory,
            mcp_registry=self.mcp_registry,
        )
        self.queue_service = JobQueueService(self.settings)

    def health(self) -> Dict[str, Any]:
        """Return readiness status across LLM providers, RAG/Graph, Checkpointer, and Queue."""
        return {
            "status": "ok",
            "environment": self.settings.environment,
            "mock_mode": self.settings.mock_mode,
            "llm_providers": self.llm_router.health_status(),
            "backends": {
                "vector_store": self.rag_memory.vector_store.backend_name,
                "graph_store": self.rag_memory.graph_store.backend_name,
                "queue": self.queue_service.backend_name,
                "checkpointer": type(self.workflow.checkpointer).__name__,
            },
            "config": self.settings.redacted_summary(),
        }

    def chat_sync(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Execute cyclic LangGraph workflow synchronously and return structured output."""
        query = str(body.get("query", "")).strip()
        if not query:
            raise ValueError("'query' must be a non-empty string.")
        thread_id = body.get("thread_id")
        user_id = str(body.get("user_id", "default-user"))
        attachments = body.get("attachments") or []

        state = self.workflow.run(
            query=query,
            thread_id=thread_id,
            user_id=user_id,
            attachments=attachments,
        )
        return {
            "thread_id": state["thread_id"],
            "checkpoint_id": state.get("checkpoint_id"),
            "turn_count": state.get("turn_count"),
            "intent": state.get("intent"),
            "critic_verdict": state.get("critic_verdict"),
            "critic_score": state.get("critic_score"),
            "loop_guard_triggered": state.get("loop_guard_triggered", False),
            "trace": state.get("trace", []),
            "tool_observations": state.get("tool_observations", []),
            "provider_used": state.get("provider_used", self.settings.llm_provider),
            "answer": state.get("draft_answer", ""),
        }

    def chat_enqueue(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and enqueue an async RAG/multimodal job (HTTP 202 semantics)."""
        payload_data = dict(body)
        if self.settings.mock_mode and payload_data.get("mock_mode") is None:
            payload_data["mock_mode"] = True
        payload = AsyncChatJobPayload.from_dict(payload_data)
        enqueued = self.queue_service.enqueue(payload)
        return {
            "job_id": enqueued["job_id"],
            "status": enqueued["status"],
            "backend": enqueued["backend"],
            "thread_id": enqueued["thread_id"],
            "status_url": f"/v1/jobs/{enqueued['job_id']}",
        }

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve status and result for a previously enqueued job."""
        return self.queue_service.get_status(job_id)

    def mcp_rpc(self, rpc_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Forward a JSON-RPC 2.0 request to the MCPToolRegistry."""
        return self.mcp_registry.handle_jsonrpc(rpc_payload)


def create_fastapi_app(settings: Optional[Settings] = None) -> Any:
    """Create the FastAPI application instance when FastAPI is installed."""
    from fastapi import FastAPI, HTTPException, status  # type: ignore
    from pydantic import BaseModel, Field  # type: ignore

    service = PlatformService(settings=settings)
    api = FastAPI(title="Enterprise Agentic AI Platform", version="1.0.0")

    class AttachmentModel(BaseModel):
        kind: str
        source: str
        mime_type: str = "image/png"

    class ChatRequestModel(BaseModel):
        query: str = Field(..., min_length=1, max_length=16000)
        thread_id: Optional[str] = None
        user_id: str = "default-user"
        attachments: List[AttachmentModel] = Field(default_factory=list)

    @api.get("/health")
    def health_endpoint() -> Dict[str, Any]:
        return service.health()

    @api.post("/v1/chat/sync")
    def chat_sync_endpoint(req: ChatRequestModel) -> Dict[str, Any]:
        try:
            return service.chat_sync(req.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @api.post("/v1/chat/enqueue", status_code=status.HTTP_202_ACCEPTED)
    def chat_enqueue_endpoint(req: ChatRequestModel) -> Dict[str, Any]:
        try:
            return service.chat_enqueue(req.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @api.get("/v1/jobs/{job_id}")
    def get_job_endpoint(job_id: str) -> Dict[str, Any]:
        job = service.get_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        return job

    @api.post("/v1/mcp/rpc")
    def mcp_rpc_endpoint(rpc_body: Dict[str, Any]) -> Dict[str, Any]:
        return service.mcp_rpc(rpc_body)

    return api


try:
    app = create_fastapi_app()
except ImportError:
    app = None


def _self_test() -> None:
    service = PlatformService(get_settings(mock_override=True))
    health = service.health()
    sync_res = service.chat_sync({"query": "Explain LangGraph checkpointing", "thread_id": "t-1"})
    enq_res = service.chat_enqueue({"query": "Analyze architecture diagram", "attachments": []})
    job_res = service.get_job(enq_res["job_id"])
    print(
        json.dumps(
            {
                "health_status": health["status"],
                "sync_trace": sync_res["trace"],
                "enqueued_job_id": enq_res["job_id"],
                "job_status": job_res["status"] if job_res else "missing",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enterprise Agentic API Gateway")
    parser.add_argument("--mock", action="store_true", help="Run self-test in mock mode")
    args = parser.parse_args()
    if args.mock:
        _self_test()
    elif app is not None:
        import uvicorn  # type: ignore

        uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=False)
    else:
        raise SystemExit("FastAPI/Uvicorn not installed. Run with --mock for self-test.")
