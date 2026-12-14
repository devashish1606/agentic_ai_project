"""Async RQ Background Jobs & Multimodal Payload Processing.

Implements Module 08 (Async RAG Queues with Python RQ & Valkey/Redis + Multimodal
Attachments): validates async job payloads, enqueues work onto RQ (with an
in-memory queue fallback for `--mock` tests), and executes heavy RAG/graph jobs.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.graph import EnterpriseAgentWorkflow


@dataclass(frozen=True)
class MultimodalAttachment:
    """Normalized image/document attachment for async multimodal inference."""

    kind: str  # "image_url" | "image_base64"
    source: str
    mime_type: str = "image/png"

    def validate(self) -> None:
        if self.kind not in {"image_url", "image_base64"}:
            raise ValueError(f"Unsupported attachment kind '{self.kind}'.")
        if not self.source or not self.source.strip():
            raise ValueError("Attachment source cannot be empty.")
        if self.kind == "image_url" and not (
            self.source.startswith("https://") or self.source.startswith("http://")
        ):
            raise ValueError("image_url attachment must start with http:// or https://")
        if self.kind == "image_base64" and len(self.source) > 5_000_000:
            raise ValueError("image_base64 payload exceeds 5MB limit.")


@dataclass
class AsyncChatJobPayload:
    """Validated schema for async `/v1/chat/enqueue` jobs."""

    query: str
    user_id: str = "default-user"
    thread_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    attachments: List[MultimodalAttachment] = field(default_factory=list)
    mock_mode: Optional[bool] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AsyncChatJobPayload":
        if not isinstance(data, dict):
            raise ValueError("Job payload must be a JSON object.")
        raw_attachments = data.get("attachments") or []
        if not isinstance(raw_attachments, list):
            raise ValueError("'attachments' must be a list.")

        attachments = [
            MultimodalAttachment(
                kind=str(item.get("kind", "")),
                source=str(item.get("source", "")),
                mime_type=str(item.get("mime_type", "image/png")),
            )
            for item in raw_attachments
        ]
        payload = cls(
            query=str(data.get("query", "")).strip(),
            user_id=str(data.get("user_id", "default-user")).strip() or "default-user",
            thread_id=str(data.get("thread_id") or uuid.uuid4()),
            attachments=attachments,
            mock_mode=data.get("mock_mode"),
        )
        payload.validate()
        return payload

    def validate(self) -> None:
        if not self.query:
            raise ValueError("'query' must be a non-empty string.")
        if len(self.query) > 16_000:
            raise ValueError("'query' exceeds maximum length of 16,000 characters.")
        for attachment in self.attachments:
            attachment.validate()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "user_id": self.user_id,
            "thread_id": self.thread_id,
            "attachments": [
                {"kind": a.kind, "source": a.source, "mime_type": a.mime_type}
                for a in self.attachments
            ],
            "mock_mode": self.mock_mode,
        }


def process_async_chat_job(payload_dict: Dict[str, Any]) -> Dict[str, Any]:
    """RQ worker entrypoint executing heavy RAG, multimodal, and LangGraph workflows."""
    payload = AsyncChatJobPayload.from_dict(payload_dict)
    settings = get_settings(mock_override=payload.mock_mode)
    workflow = EnterpriseAgentWorkflow(settings)

    enriched_query = payload.query
    if payload.attachments:
        attachment_desc = ", ".join(
            f"{att.kind}({att.mime_type})" for att in payload.attachments
        )
        enriched_query = f"{payload.query}\n[MultimodalAttachments: {attachment_desc}]"

    result = workflow.run(
        query=enriched_query,
        thread_id=payload.thread_id,
        user_id=payload.user_id,
        attachments=[
            {"kind": a.kind, "source": a.source[:80], "mime_type": a.mime_type}
            for a in payload.attachments
        ],
    )
    return {
        "status": "finished",
        "thread_id": result["thread_id"],
        "checkpoint_id": result.get("checkpoint_id"),
        "intent": result.get("intent"),
        "critic_verdict": result.get("critic_verdict"),
        "trace": result.get("trace", []),
        "attachments_processed": len(payload.attachments),
        "provider_used": result.get("provider_used", settings.llm_provider),
        "answer": result.get("draft_answer", ""),
        "completed_at": time.time(),
    }


class JobQueueService:
    """Abstraction over Python RQ + Valkey/Redis with an in-memory mock queue."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._local_jobs: Dict[str, Dict[str, Any]] = {}
        self._rq_queue: Any = None
        self._redis_conn: Any = None

        if not settings.mock_mode:
            try:
                import redis  # type: ignore
                from rq import Queue  # type: ignore

                conn = redis.from_url(settings.redis_url)
                conn.ping()
                self._redis_conn = conn
                self._rq_queue = Queue(name=settings.rq_queue_name, connection=conn)
            except Exception:  # noqa: BLE001
                self._redis_conn = None
                self._rq_queue = None

    @property
    def backend_name(self) -> str:
        return "rq_valkey" if self._rq_queue is not None else "in_memory_queue"

    def enqueue(self, payload: AsyncChatJobPayload) -> Dict[str, Any]:
        """Enqueue a validated chat job and return job metadata."""
        payload.validate()
        job_data = payload.to_dict()

        if self._rq_queue is not None:
            job = self._rq_queue.enqueue(
                process_async_chat_job,
                job_data,
                job_timeout=300,
                result_ttl=3600,
            )
            return {
                "job_id": job.id,
                "status": "queued",
                "backend": self.backend_name,
                "thread_id": payload.thread_id,
            }

        # Deterministic in-memory mock queue: records job and runs synchronously
        job_id = str(uuid.uuid4())
        with self._lock:
            self._local_jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "backend": self.backend_name,
                "thread_id": payload.thread_id,
                "result": None,
                "error": None,
            }

        try:
            job_data["mock_mode"] = True if self.settings.mock_mode else job_data.get("mock_mode")
            result = process_async_chat_job(job_data)
            with self._lock:
                self._local_jobs[job_id]["status"] = "finished"
                self._local_jobs[job_id]["result"] = result
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._local_jobs[job_id]["status"] = "failed"
                self._local_jobs[job_id]["error"] = str(exc)

        return {
            "job_id": job_id,
            "status": self._local_jobs[job_id]["status"],
            "backend": self.backend_name,
            "thread_id": payload.thread_id,
        }

    def get_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Fetch job execution status and result by `job_id`."""
        if self._redis_conn is not None:
            try:
                from rq.job import Job  # type: ignore

                job = Job.fetch(job_id, connection=self._redis_conn)
                return {
                    "job_id": job.id,
                    "status": job.get_status(),
                    "backend": self.backend_name,
                    "result": job.result if job.is_finished else None,
                    "error": job.exc_info if job.is_failed else None,
                }
            except Exception:  # noqa: BLE001
                return None

        with self._lock:
            entry = self._local_jobs.get(job_id)
            return dict(entry) if entry is not None else None
