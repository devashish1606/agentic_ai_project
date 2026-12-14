"""FastAPI gateway for Async RAG & Multimodal Vision Queues backed by Valkey & Python RQ."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import re
from typing import Annotated, Any, Literal
import uuid

from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field
from redis import Redis
from redis.connection import ConnectionPool
from redis.exceptions import RedisError
from rq import Queue, Retry
from rq.exceptions import NoSuchJobError
from rq.job import Job

load_dotenv()

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/app/uploads"))
MAX_QUEUE_DEPTH = int(os.getenv("MAX_QUEUE_DEPTH", "1000"))
JOB_TIMEOUT_SECONDS = int(os.getenv("JOB_TIMEOUT_SECONDS", "180"))
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", "600"))
RESULT_TTL_SECONDS = int(os.getenv("RESULT_TTL_SECONDS", "3600"))
FAILURE_TTL_SECONDS = int(os.getenv("FAILURE_TTL_SECONDS", "86400"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))  # 15 MB

PRIORITY_TO_QUEUE: dict[str, str] = {
    "critical": "critical",
    "high": "high",
    "normal": "default",
    "low": "low",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize a shared Redis/Valkey ConnectionPool on startup and close on shutdown."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    pool = ConnectionPool.from_url(
        redis_url,
        max_connections=50,
        socket_timeout=5.0,
        socket_connect_timeout=5.0,
        socket_keepalive=True,
        health_check_interval=30,
        retry_on_timeout=True,
    )
    app.state.redis_pool = pool
    yield
    pool.disconnect()


app = FastAPI(
    title="Async Multimodal RAG Queue API",
    version="1.0.0",
    description="Distributed FastAPI + Valkey + Python RQ gateway for RAG and Multimodal Vision.",
    lifespan=lifespan,
)


def get_redis(request: Request) -> Redis:
    """FastAPI dependency returning a Redis client backed by the shared ConnectionPool."""
    return Redis(connection_pool=request.app.state.redis_pool)


class ChatEnqueueRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    collection: str = Field(default="company_docs", min_length=1, max_length=128)
    top_k: int = Field(default=2, ge=1, le=10)
    priority: Literal["critical", "high", "normal", "low"] = "normal"
    idempotency_key: str | None = Field(default=None, max_length=128)


class EnqueueResponse(BaseModel):
    job_id: str
    status: str
    queue: str
    status_url: str
    deduplicated: bool = False


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    queue: str | None = None
    enqueued_at: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None


def _build_deterministic_job_id(prefix: str, idempotency_key: str) -> str:
    digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}-{digest}"


def _enforce_backpressure(queue: Queue) -> None:
    if queue.count >= MAX_QUEUE_DEPTH:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Queue '{queue.name}' is at capacity ({MAX_QUEUE_DEPTH}). Retry shortly.",
            headers={"Retry-After": "15"},
        )


@app.get("/health")
def health_check(redis_conn: Annotated[Redis, Depends(get_redis)]) -> dict[str, Any]:
    """Liveness and Valkey broker connectivity probe."""
    try:
        pong = redis_conn.ping()
        queues = {
            name: Queue(name, connection=redis_conn).count
            for name in ("critical", "high", "default", "low")
        }
        return {"status": "ok", "valkey_ping": bool(pong), "queue_depths": queues}
    except RedisError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Valkey unreachable: {exc}",
        ) from exc


@app.post(
    "/chat/enqueue",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=EnqueueResponse,
)
def enqueue_chat(
    payload: ChatEnqueueRequest,
    response: Response,
    redis_conn: Annotated[Redis, Depends(get_redis)],
) -> EnqueueResponse:
    """Enqueue an asynchronous RAG Q&A job and immediately return HTTP 202 with job_id."""
    queue_name = PRIORITY_TO_QUEUE[payload.priority]
    queue = Queue(queue_name, connection=redis_conn)
    _enforce_backpressure(queue)

    job_id: str | None = None
    if payload.idempotency_key:
        job_id = _build_deterministic_job_id("chat", payload.idempotency_key)
        if Job.exists(job_id, connection=redis_conn):
            existing = Job.fetch(job_id, connection=redis_conn)
            status_url = f"/jobs/{existing.id}"
            response.headers["Location"] = status_url
            return EnqueueResponse(
                job_id=existing.id,
                status=existing.get_status(refresh=False),
                queue=existing.origin or queue_name,
                status_url=status_url,
                deduplicated=True,
            )

    job = queue.enqueue(
        "tasks.run_rag_chat",
        kwargs={
            "query": payload.query,
            "collection": payload.collection,
            "top_k": payload.top_k,
        },
        job_id=job_id,
        job_timeout=JOB_TIMEOUT_SECONDS,
        ttl=JOB_TTL_SECONDS,
        result_ttl=RESULT_TTL_SECONDS,
        failure_ttl=FAILURE_TTL_SECONDS,
        retry=Retry(max=2, interval=[5, 15]),
    )
    status_url = f"/jobs/{job.id}"
    response.headers["Location"] = status_url
    return EnqueueResponse(
        job_id=job.id,
        status=job.get_status(refresh=False),
        queue=queue_name,
        status_url=status_url,
        deduplicated=False,
    )


@app.post(
    "/vision/enqueue",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=EnqueueResponse,
)
def enqueue_vision(
    response: Response,
    redis_conn: Annotated[Redis, Depends(get_redis)],
    prompt: Annotated[str, Form(..., min_length=1, max_length=4000)],
    detail: Annotated[Literal["low", "high", "auto"], Form()] = "high",
    priority: Annotated[Literal["critical", "high", "normal", "low"], Form()] = "high",
    image_url: Annotated[str | None, Form()] = None,
    file: UploadFile | None = File(default=None),
) -> EnqueueResponse:
    """Enqueue a multimodal image analysis job via uploaded image file or HTTPS URL.

    Uploaded files are stored on the shared volume so Valkey never stores raw megabyte blobs.
    """
    if file is None and not image_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either an uploaded 'file' or an 'image_url'.",
        )

    queue_name = PRIORITY_TO_QUEUE[priority]
    queue = Queue(queue_name, connection=redis_conn)
    _enforce_backpressure(queue)

    saved_path: str | None = None
    if file is not None:
        raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image exceeds max upload size of {MAX_UPLOAD_BYTES} bytes.",
            )
        safe_suffix = re.sub(r"[^a-zA-Z0-9.]", "", Path(file.filename or "upload.png").suffix) or ".png"
        target_file = UPLOAD_DIR / f"{uuid.uuid4().hex}{safe_suffix}"
        target_file.write_bytes(raw_bytes)
        saved_path = str(target_file)

    job = queue.enqueue(
        "tasks.run_multimodal_vision",
        kwargs={
            "prompt": prompt,
            "image_path": saved_path,
            "image_url": image_url,
            "detail": detail,
        },
        job_timeout=JOB_TIMEOUT_SECONDS,
        ttl=JOB_TTL_SECONDS,
        result_ttl=RESULT_TTL_SECONDS,
        failure_ttl=FAILURE_TTL_SECONDS,
        retry=Retry(max=2, interval=[5, 15]),
    )
    status_url = f"/jobs/{job.id}"
    response.headers["Location"] = status_url
    return EnqueueResponse(
        job_id=job.id,
        status=job.get_status(refresh=False),
        queue=queue_name,
        status_url=status_url,
    )


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    redis_conn: Annotated[Redis, Depends(get_redis)],
) -> JobStatusResponse:
    """Poll job lifecycle status and retrieve result once finished."""
    try:
        job = Job.fetch(job_id, connection=redis_conn)
    except NoSuchJobError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' was not found or its TTL expired.",
        ) from exc

    job_status = job.get_status(refresh=False)
    result_data: Any = None
    error_message: str | None = None

    if job_status == "finished":
        latest = job.latest_result()
        result_data = latest.return_value if latest is not None else job.result
    elif job_status == "failed":
        # Never expose raw stack traces to external API callers
        error_message = "Job execution failed. Check worker logs for details."

    return JobStatusResponse(
        job_id=job.id,
        status=job_status,
        queue=job.origin,
        enqueued_at=job.enqueued_at.isoformat() if job.enqueued_at else None,
        started_at=job.started_at.isoformat() if job.started_at else None,
        ended_at=job.ended_at.isoformat() if job.ended_at else None,
        meta=dict(job.meta or {}),
        result=result_data,
        error=error_message,
    )
