"""Production FastAPI gateway for local Ollama inference with SSE streaming."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.ollama_client import (
    OllamaAsyncClient,
    OllamaConnectionError,
    OllamaUpstreamError,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class GatewaySettings(BaseSettings):
    """Environment-backed gateway configuration."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ollama_base_url: str = Field(default="http://localhost:11434")
    default_model: str = Field(default="llama3.2:3b")
    ollama_keep_alive: str = Field(default="10m")
    request_timeout_seconds: float = Field(default=120.0, ge=5.0)
    max_connections: int = Field(default=100, ge=1)
    max_keepalive_connections: int = Field(default=20, ge=1)


settings = GatewaySettings()


class ChatMessage(BaseModel):
    """Single message turn in a conversation."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, description="Message text content.")


class ChatRequest(BaseModel):
    """Validated request body for `/v1/chat` and `/v1/chat/stream`."""

    model: str = Field(default=settings.default_model, description="Ollama model tag.")
    messages: list[ChatMessage] = Field(min_length=1, description="Non-empty list of messages.")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    num_ctx: int = Field(default=4096, ge=256, le=131072, description="KV-cache context window.")
    max_tokens: int | None = Field(default=None, ge=1, le=32768)

    def to_ollama_options(self) -> dict[str, Any]:
        """Convert API parameters into Ollama `options` dictionary."""
        opts: dict[str, Any] = {
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
        }
        if self.max_tokens is not None:
            opts["num_predict"] = self.max_tokens
        return opts


class UsageStats(BaseModel):
    """Token and throughput telemetry reported by Ollama."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_duration_ms: float = 0.0
    tokens_per_second: float = 0.0


class ChatResponse(BaseModel):
    """Normalized non-streaming response payload."""

    model: str
    message: ChatMessage
    done_reason: str | None = None
    usage: UsageStats


class HealthResponse(BaseModel):
    """Gateway and upstream Ollama health summary."""

    status: Literal["ok", "degraded"]
    ollama_base_url: str
    ollama_reachable: bool
    available_models: list[str] = Field(default_factory=list)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and gracefully close the pooled `httpx.AsyncClient`."""
    limits = httpx.Limits(
        max_connections=settings.max_connections,
        max_keepalive_connections=settings.max_keepalive_connections,
    )
    timeout = httpx.Timeout(
        connect=5.0,
        read=settings.request_timeout_seconds,
        write=10.0,
        pool=5.0,
    )
    http_client = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        limits=limits,
        timeout=timeout,
    )
    app.state.ollama_client = OllamaAsyncClient(http_client=http_client)
    logger.info("Local AI Gateway started. Upstream Ollama: %s", settings.ollama_base_url)
    try:
        yield
    finally:
        await http_client.aclose()
        logger.info("Local AI Gateway HTTP connection pool closed.")


app = FastAPI(
    title="Local AI Gateway",
    version="1.0.0",
    description="Async FastAPI proxy & SSE streaming gateway for local Ollama LLMs.",
    lifespan=lifespan,
)


def get_ollama_client(request: Request) -> OllamaAsyncClient:
    """FastAPI dependency returning the app-scoped `OllamaAsyncClient`."""
    return request.app.state.ollama_client


def _extract_usage(raw: dict[str, Any]) -> UsageStats:
    """Compute token counts and decode throughput from Ollama's nanosecond timings."""
    prompt_tokens = int(raw.get("prompt_eval_count") or 0)
    completion_tokens = int(raw.get("eval_count") or 0)
    total_ns = int(raw.get("total_duration") or 0)
    eval_ns = int(raw.get("eval_duration") or 0)
    tps = (completion_tokens / (eval_ns / 1e9)) if eval_ns > 0 and completion_tokens > 0 else 0.0
    return UsageStats(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_duration_ms=round(total_ns / 1e6, 2),
        tokens_per_second=round(tps, 2),
    )


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health_check(
    ollama: OllamaAsyncClient = Depends(get_ollama_client),
) -> HealthResponse:
    """Report gateway readiness and upstream Ollama model availability."""
    try:
        info = await ollama.check_health()
        return HealthResponse(
            status="ok",
            ollama_base_url=settings.ollama_base_url,
            ollama_reachable=True,
            available_models=info["models"],
        )
    except (OllamaConnectionError, OllamaUpstreamError) as exc:
        logger.warning("Health check degraded: %s", exc)
        return HealthResponse(
            status="degraded",
            ollama_base_url=settings.ollama_base_url,
            ollama_reachable=False,
            available_models=[],
        )


@app.post("/v1/chat", response_model=ChatResponse, tags=["Inference"])
async def chat_completion(
    payload: ChatRequest,
    ollama: OllamaAsyncClient = Depends(get_ollama_client),
) -> ChatResponse:
    """Execute a synchronous-style (non-streaming) chat completion via Ollama."""
    messages = [msg.model_dump() for msg in payload.messages]
    try:
        raw = await ollama.chat(
            model=payload.model,
            messages=messages,
            options=payload.to_ollama_options(),
            keep_alive=settings.ollama_keep_alive,
        )
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Upstream Ollama unavailable: {exc}",
        ) from exc
    except OllamaUpstreamError as exc:
        http_status = (
            status.HTTP_404_NOT_FOUND
            if exc.status_code == 404
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(status_code=http_status, detail=exc.detail) from exc

    msg_data = raw.get("message") or {}
    return ChatResponse(
        model=raw.get("model", payload.model),
        message=ChatMessage(
            role=msg_data.get("role", "assistant"),
            content=msg_data.get("content", ""),
        ),
        done_reason=raw.get("done_reason"),
        usage=_extract_usage(raw),
    )


@app.post("/v1/chat/stream", tags=["Inference"])
async def chat_completion_stream(
    request: Request,
    payload: ChatRequest,
    ollama: OllamaAsyncClient = Depends(get_ollama_client),
) -> StreamingResponse:
    """Stream tokens as Server-Sent Events (`text/event-stream`) from Ollama.

    Detects client disconnect and closes the upstream iterator so Ollama aborts
    KV-cache decoding immediately.
    """
    messages = [msg.model_dump() for msg in payload.messages]

    async def sse_event_generator() -> AsyncIterator[str]:
        stream_iter = ollama.chat_stream(
            model=payload.model,
            messages=messages,
            options=payload.to_ollama_options(),
            keep_alive=settings.ollama_keep_alive,
        )
        try:
            async for chunk in stream_iter:
                if await request.is_disconnected():
                    logger.info("Client disconnected mid-stream; aborting Ollama stream.")
                    break

                is_done = bool(chunk.get("done", False))
                delta = (chunk.get("message") or {}).get("content", "")
                event_payload: dict[str, Any] = {
                    "model": chunk.get("model", payload.model),
                    "delta": delta,
                    "done": is_done,
                }
                if is_done:
                    event_payload["done_reason"] = chunk.get("done_reason")
                    event_payload["usage"] = _extract_usage(chunk).model_dump()

                yield f"data: {json.dumps(event_payload)}\n\n"

            yield "data: [DONE]\n\n"
        except (OllamaConnectionError, OllamaUpstreamError) as exc:
            error_frame = {"error": str(exc), "done": True}
            yield f"data: {json.dumps(error_frame)}\n\n"
        finally:
            aclose = getattr(stream_iter, "aclose", None)
            if callable(aclose):
                await aclose()

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
