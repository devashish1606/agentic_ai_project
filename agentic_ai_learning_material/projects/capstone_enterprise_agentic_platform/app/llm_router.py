"""Unified Multi-Provider LLM Router with Retry & Circuit Breaker.

Connects Module 02 (OpenAI & Gemini OpenAI-Compatible APIs), Module 03
(Deterministic Structured Outputs & CoT), and Module 04 (Local Ollama) into a
single resilient interface with a deterministic `--mock` backend for testing.
"""

from __future__ import annotations

import json
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.config import Settings


class CircuitState(str, Enum):
    """States for the per-provider Circuit Breaker finite state machine."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class LLMRouterError(RuntimeError):
    """Raised when all candidate LLM providers fail or circuits are open."""


@dataclass(frozen=True)
class LLMMessage:
    """Normalized chat message across all providers."""

    role: str
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    """Normalized completion payload returned by any provider."""

    content: str
    provider: str
    model: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


class CircuitBreaker:
    """Thread-safe Circuit Breaker protecting downstream LLM APIs."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_seconds: float = 30.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: Optional[float] = None

    @property
    def state(self) -> CircuitState:
        """Inspect current state, transitioning OPEN -> HALF_OPEN after cooldown."""
        with self._lock:
            if (
                self._state == CircuitState.OPEN
                and self._opened_at is not None
                and (self._time_fn() - self._opened_at) >= self.recovery_seconds
            ):
                self._state = CircuitState.HALF_OPEN
            return self._state

    def allow_request(self) -> bool:
        """Return True if a call is permitted under the current circuit state."""
        current = self.state
        return current in {CircuitState.CLOSED, CircuitState.HALF_OPEN}

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        with self._lock:
            self._failure_count = 0
            self._opened_at = None
            self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Increment failure count and trip to OPEN if threshold is reached."""
        with self._lock:
            self._failure_count += 1
            if (
                self._state == CircuitState.HALF_OPEN
                or self._failure_count >= self.failure_threshold
            ):
                self._state = CircuitState.OPEN
                self._opened_at = self._time_fn()


def _http_post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: float,
) -> Dict[str, Any]:
    """Perform an HTTP POST with httpx when available, else urllib.request."""
    try:
        import httpx  # type: ignore

        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()
    except ImportError:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


class DeterministicMockBackend:
    """Zero-dependency deterministic LLM simulator for tests and `--mock` demos."""

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        system_text = " ".join(m.content for m in messages if m.role == "system").lower()
        user_text = " ".join(m.content for m in messages if m.role == "user")
        user_lower = user_text.lower()

        if "triage_classifier" in system_text:
            intent = "rag_query"
            if any(k in user_lower for k in ("sla", "calculate", "budget", "file", "workspace", "read")):
                intent = "tool_action"
            elif any(k in user_lower for k in ("image", "diagram", "screenshot", "multimodal")):
                intent = "multimodal_analysis"
            payload = {
                "intent": intent,
                "needs_retrieval": True,
                "priority": "high" if "urgent" in user_lower else "normal",
                "rationale": f"Classified query as '{intent}' based on enterprise intent rules.",
            }
            return self._wrap(json.dumps(payload), model="mock-triage-v1")

        if "quality_critic" in system_text:
            if "[force_retry]" in user_lower and "attempt=1" in user_lower:
                payload = {
                    "verdict": "RETRY",
                    "score": 0.42,
                    "feedback": "Cite concrete retrieved evidence and verify tool parameters.",
                }
            else:
                payload = {
                    "verdict": "PASS",
                    "score": 0.94,
                    "feedback": "Response is grounded in retrieved RAG/Graph context and MCP tool results.",
                }
            return self._wrap(json.dumps(payload), model="mock-critic-v1")

        if "memory_reconciler" in system_text:
            payload = {
                "operation": "ADD",
                "reason": "Mock reconciler detected novel enterprise preference or fact.",
            }
            return self._wrap(json.dumps(payload), model="mock-memory-v1")

        # Reasoning & MCP Tool Calling stage
        tool_calls: List[Dict[str, Any]] = []
        if tools and "tool_observations_present=false" in user_lower:
            if any(k in user_lower for k in ("sla", "budget", "uptime")):
                tool_calls.append(
                    {
                        "id": "call_mock_sla_1",
                        "name": "calculate_sla_budget",
                        "arguments": {"availability_percent": 99.95, "window_days": 30},
                    }
                )
            elif any(k in user_lower for k in ("readme", "workspace", "doc", "architecture")):
                tool_calls.append(
                    {
                        "id": "call_mock_doc_1",
                        "name": "search_knowledge_base",
                        "arguments": {"query": user_text[:120], "top_k": 3},
                    }
                )

        if tool_calls:
            answer = json.dumps(
                {
                    "status": "tool_call_requested",
                    "tool_calls": tool_calls,
                    "draft_answer": "Invoking MCP workspace/knowledge tools before finalizing.",
                }
            )
        else:
            snippet = user_text.strip().splitlines()[-1][:180]
            answer = (
                "Enterprise Agentic Synthesis (mock): Grounded response generated using "
                f"Hybrid RAG + Graph Memory + MCP context for query: '{snippet}'."
            )
        return self._wrap(answer, model="mock-reasoner-v1", tool_calls=tool_calls)

    @staticmethod
    def _wrap(
        content: str,
        model: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=content,
            provider="mock",
            model=model,
            tool_calls=tool_calls or [],
            usage={"prompt_tokens": 64, "completion_tokens": 48, "total_tokens": 112},
            raw={"mock": True},
        )


TransportFn = Callable[[str, Dict[str, str], Dict[str, Any], float], Dict[str, Any]]


class LLMRouter:
    """Routes completion calls across OpenAI, Gemini (OpenAI-compat), Ollama, and Mock."""

    GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    OPENAI_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        settings: Settings,
        transport: Optional[TransportFn] = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._transport = transport or _http_post_json
        self._sleep_fn = sleep_fn
        self._mock_backend = DeterministicMockBackend()
        self.circuits: Dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                failure_threshold=settings.circuit_failure_threshold,
                recovery_seconds=settings.circuit_recovery_seconds,
                time_fn=time_fn,
            )
            for name in ("openai", "gemini", "ollama", "mock")
        }

    def _candidate_providers(self, preferred: Optional[str]) -> List[str]:
        if self.settings.mock_mode and preferred is None:
            return ["mock"]
        primary = (preferred or self.settings.llm_provider).lower()
        candidates = [primary] + [
            p.lower() for p in self.settings.llm_fallback_providers if p.lower() != primary
        ]
        # Ensure unique ordering while preserving priority
        seen = set()
        ordered: List[str] = []
        for provider in candidates:
            if provider not in seen:
                seen.add(provider)
                ordered.append(provider)
        return ordered

    def _endpoint_and_headers(self, provider: str) -> tuple[str, Dict[str, str], str]:
        if provider == "openai":
            if not self.settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is not configured.")
            return (
                self.OPENAI_URL,
                {
                    "Authorization": f"Bearer {self.settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                self.settings.openai_model,
            )
        if provider == "gemini":
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            return (
                self.GEMINI_OPENAI_URL,
                {
                    "Authorization": f"Bearer {self.settings.gemini_api_key}",
                    "Content-Type": "application/json",
                },
                self.settings.gemini_model,
            )
        if provider == "ollama":
            return (
                f"{self.settings.ollama_base_url}/v1/chat/completions",
                {"Content-Type": "application/json"},
                self.settings.ollama_model,
            )
        raise ValueError(f"Unknown remote provider: {provider}")

    def _invoke_provider(
        self,
        provider: str,
        messages: Sequence[LLMMessage],
        temperature: float,
        response_format: Optional[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
    ) -> LLMResponse:
        if provider == "mock":
            return self._mock_backend.complete(messages, tools=tools)

        url, headers, model = self._endpoint_and_headers(provider)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = tools

        raw = self._transport(url, headers, payload, self.settings.llm_timeout_seconds)
        choices = raw.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices returned by provider '{provider}'.")

        message = choices[0].get("message", {})
        content = message.get("content") or ""
        raw_tool_calls = message.get("tool_calls") or []
        normalized_tools: List[Dict[str, Any]] = []
        for tc in raw_tool_calls:
            fn = tc.get("function", {})
            args = fn.get("arguments", "{}")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            normalized_tools.append(
                {
                    "id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "arguments": args,
                }
            )

        return LLMResponse(
            content=content,
            provider=provider,
            model=raw.get("model", model),
            tool_calls=normalized_tools,
            usage=raw.get("usage", {}),
            raw=raw,
        )

    def complete(
        self,
        messages: Sequence[LLMMessage],
        provider: Optional[str] = None,
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        """Execute completion with retries, exponential backoff, circuit breaking, and fallback."""
        errors: List[str] = []
        for candidate in self._candidate_providers(provider):
            circuit = self.circuits[candidate]
            if not circuit.allow_request():
                errors.append(f"{candidate}: circuit OPEN")
                continue

            for attempt in range(self.settings.llm_max_retries + 1):
                try:
                    response = self._invoke_provider(
                        candidate,
                        messages=messages,
                        temperature=temperature,
                        response_format=response_format,
                        tools=tools,
                    )
                    circuit.record_success()
                    return response
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{candidate} (attempt {attempt + 1}): {exc}")
                    circuit.record_failure()
                    if attempt < self.settings.llm_max_retries and circuit.allow_request():
                        backoff = min(2.0 ** attempt * 0.25 + random.uniform(0, 0.05), 4.0)
                        self._sleep_fn(backoff)
                    else:
                        break

        raise LLMRouterError("All LLM providers failed: " + " | ".join(errors))

    def health_status(self) -> Dict[str, Any]:
        """Return circuit breaker state for all configured providers."""
        return {
            name: {
                "circuit_state": breaker.state.value,
                "active_default": name == self.settings.llm_provider,
            }
            for name, breaker in self.circuits.items()
        }
