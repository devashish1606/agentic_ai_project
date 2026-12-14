"""Async Ollama HTTP client with connection pooling, retries, and NDJSON streaming."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS_CODES = {502, 503, 504}


class OllamaClientError(Exception):
    """Base exception raised by the Ollama client wrapper."""


class OllamaConnectionError(OllamaClientError):
    """Raised when the Ollama backend cannot be reached or times out."""


class OllamaUpstreamError(OllamaClientError):
    """Raised when Ollama returns a non-2xx HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"Ollama returned HTTP {status_code}: {detail}")


class OllamaAsyncClient:
    """Asynchronous client for Ollama's native `/api/chat` and `/api/tags` endpoints.

    This class expects an externally managed `httpx.AsyncClient` (typically created
    and closed inside FastAPI's `lifespan` context) so TCP connections are pooled across
    all incoming API requests.
    """

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.5,
    ) -> None:
        """Initialize the wrapper around a shared `httpx.AsyncClient`.

        Args:
            http_client: Pooled HTTPX client configured with Ollama's `base_url`.
            max_retries: Total attempts for transient connection/5xx errors.
            base_backoff_seconds: Initial delay for exponential backoff retries.
        """
        self._client = http_client
        self._max_retries = max(1, max_retries)
        self._base_backoff = base_backoff_seconds

    async def check_health(self) -> dict[str, Any]:
        """Query Ollama's `/api/tags` endpoint to verify reachability and cached models.

        Returns:
            Dictionary containing available model names and count.

        Raises:
            OllamaConnectionError: If the Ollama server cannot be reached.
            OllamaUpstreamError: If Ollama responds with an unexpected error status.
        """
        try:
            response = await self._client.get("/api/tags", timeout=5.0)
            response.raise_for_status()
            payload = response.json()
            models = [m.get("name", "unknown") for m in payload.get("models", [])]
            return {"reachable": True, "model_count": len(models), "models": models}
        except httpx.HTTPStatusError as exc:
            raise OllamaUpstreamError(
                status_code=exc.response.status_code,
                detail=exc.response.text,
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(f"Failed to reach Ollama: {exc}") from exc

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        keep_alive: str | int = "10m",
    ) -> dict[str, Any]:
        """Send a non-streaming `/api/chat` request with exponential backoff retries.

        Args:
            model: Target Ollama model tag (e.g., `llama3.2:3b`).
            messages: Conversation history in `[{"role": ..., "content": ...}]` format.
            options: Optional `llama.cpp` runtime parameters (`temperature`, `num_ctx`).
            keep_alive: Duration to keep model weights pinned in VRAM after inference.

        Returns:
            Parsed JSON response payload from Ollama.

        Raises:
            OllamaConnectionError: After exhausting retries on network/timeout errors.
            OllamaUpstreamError: On non-retryable 4xx errors or exhausted 5xx errors.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
        }
        if options:
            payload["options"] = options

        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = await self._client.post("/api/chat", json=payload)
                if response.status_code in _TRANSIENT_STATUS_CODES:
                    raise OllamaUpstreamError(response.status_code, response.text)
                if response.status_code >= 400:
                    raise OllamaUpstreamError(response.status_code, response.text)
                return response.json()
            except OllamaUpstreamError as exc:
                if exc.status_code not in _TRANSIENT_STATUS_CODES or attempt == self._max_retries:
                    raise
                last_exc = exc
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout) as exc:
                last_exc = exc
                if attempt == self._max_retries:
                    raise OllamaConnectionError(
                        f"Ollama request failed after {self._max_retries} attempts: {exc}"
                    ) from exc
            except httpx.RequestError as exc:
                raise OllamaConnectionError(f"Ollama transport error: {exc}") from exc

            delay = self._base_backoff * (2 ** (attempt - 1))
            logger.warning(
                "Transient Ollama error on attempt %d/%d (%s). Retrying in %.2fs...",
                attempt,
                self._max_retries,
                last_exc,
                delay,
            )
            await asyncio.sleep(delay)

        raise OllamaConnectionError(f"Exhausted retries contacting Ollama: {last_exc}")

    async def chat_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        keep_alive: str | int = "10m",
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream parsed NDJSON chunks from Ollama's `/api/chat` endpoint.

        Closing or cancelling the returned async iterator immediately closes the
        underlying HTTP stream, signaling Ollama to abort token generation and free
        its parallel KV-cache slot.

        Args:
            model: Target Ollama model tag.
            messages: Conversation history list.
            options: Optional runtime generation options.
            keep_alive: VRAM retention duration.

        Yields:
            Each parsed JSON chunk emitted by Ollama.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": keep_alive,
        }
        if options:
            payload["options"] = options

        attempt = 0
        while True:
            attempt += 1
            try:
                async with self._client.stream("POST", "/api/chat", json=payload) as response:
                    if response.status_code >= 400:
                        raw_err = (await response.aread()).decode("utf-8", errors="replace")
                        if (
                            response.status_code in _TRANSIENT_STATUS_CODES
                            and attempt < self._max_retries
                        ):
                            delay = self._base_backoff * (2 ** (attempt - 1))
                            logger.warning(
                                "Ollama stream returned %d (attempt %d/%d). Retrying in %.2fs...",
                                response.status_code,
                                attempt,
                                self._max_retries,
                                delay,
                            )
                            await asyncio.sleep(delay)
                            continue
                        raise OllamaUpstreamError(response.status_code, raw_err)

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            logger.warning("Skipping malformed NDJSON line from Ollama: %s", line)
                    return
            except (httpx.ConnectError, httpx.PoolTimeout) as exc:
                if attempt >= self._max_retries:
                    raise OllamaConnectionError(
                        f"Failed to open Ollama stream after {self._max_retries} attempts: {exc}"
                    ) from exc
                delay = self._base_backoff * (2 ** (attempt - 1))
                logger.warning(
                    "Stream connection error (%s), retrying in %.2fs...",
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
            except httpx.RequestError as exc:
                raise OllamaConnectionError(f"Ollama streaming transport error: {exc}") from exc
