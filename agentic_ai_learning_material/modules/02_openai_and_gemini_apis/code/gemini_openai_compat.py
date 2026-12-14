"""Module 02 Lab: Unified OpenAI + Google Gemini OpenAI-Compatible Client & Router.

Demonstrates:
1. Calling Google Gemini using the official `openai` Python SDK via:
   base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
2. Logical model tier abstraction ("fast", "flagship", "reasoning").
3. Provider compatibility normalization:
   - Translating "developer" role -> "system" for Gemini OpenAI-compat
   - Stripping OpenAI-only flags like tool `strict` when targeting Gemini
   - Handling `reasoning_effort` & `response_format` cleanly
4. Resilient multi-provider router with circuit breaker + automatic failover.
5. Offline `--test` verification suite (no API keys required).

Usage:
    python3 gemini_openai_compat.py --test
    python3 gemini_openai_compat.py --provider gemini --tier fast
    python3 gemini_openai_compat.py --provider openai --fallback gemini --tier reasoning
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Literal

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:  # type: ignore[misc]
        """Fallback no-op when python-dotenv is not installed."""
        return False

try:
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        OpenAI,
        RateLimitError,
        Timeout,
    )
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]
    Timeout = None  # type: ignore[assignment,misc]

    class _FallbackSDKError(Exception):
        """Placeholder exception when openai SDK is not installed."""

    APIConnectionError = _FallbackSDKError  # type: ignore[assignment,misc]
    APIStatusError = _FallbackSDKError  # type: ignore[assignment,misc]
    APITimeoutError = _FallbackSDKError  # type: ignore[assignment,misc]
    RateLimitError = _FallbackSDKError  # type: ignore[assignment,misc]

ProviderName = Literal["openai", "gemini"]
ModelTier = Literal["fast", "flagship", "reasoning"]

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

TIER_MODEL_MAP: dict[ProviderName, dict[ModelTier, str]] = {
    "openai": {
        "fast": "gpt-4o-mini",
        "flagship": "gpt-4.1",
        "reasoning": "o3-mini",
    },
    "gemini": {
        "fast": "gemini-2.5-flash",
        "flagship": "gemini-2.5-pro",
        "reasoning": "gemini-2.5-pro",
    },
}


@dataclass(frozen=True)
class ProviderResult:
    """Normalized completion result returned across providers."""

    provider: ProviderName
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def normalize_messages_for_provider(
    messages: list[dict[str, Any]],
    provider: ProviderName,
) -> list[dict[str, Any]]:
    """Translate canonical chat messages to provider-compatible roles.

    OpenAI reasoning/4.1 models accept "developer" instructions, whereas Gemini's
    OpenAI-compatible layer expects "system".
    """
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        copied = copy.deepcopy(msg)
        if provider == "gemini" and copied.get("role") == "developer":
            copied["role"] = "system"
        normalized.append(copied)
    return normalized


def normalize_tools_for_provider(
    tools: list[dict[str, Any]] | None,
    provider: ProviderName,
) -> list[dict[str, Any]] | None:
    """Remove OpenAI-specific tool keys that may be rejected by compat layers."""
    if not tools:
        return None
    if provider == "openai":
        return copy.deepcopy(tools)

    cleaned: list[dict[str, Any]] = []
    for tool in tools:
        t_copy = copy.deepcopy(tool)
        fn = t_copy.get("function")
        if isinstance(fn, dict):
            fn.pop("strict", None)
        cleaned.append(t_copy)
    return cleaned


def build_chat_payload(
    provider: ProviderName,
    tier: ModelTier,
    messages: list[dict[str, Any]],
    *,
    temperature: float | None = 0.2,
    max_tokens: int = 256,
    reasoning_effort: Literal["low", "medium", "high"] | None = None,
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a provider-safe keyword-argument dict for chat.completions.create."""
    model = TIER_MODEL_MAP[provider][tier]
    payload: dict[str, Any] = {
        "model": model,
        "messages": normalize_messages_for_provider(messages, provider),
        "max_tokens": max_tokens,
    }

    # OpenAI o-series reasoning models reject temperature and use max_completion_tokens
    if provider == "openai" and model.startswith(("o1", "o3", "o4")):
        payload.pop("max_tokens", None)
        payload["max_completion_tokens"] = max_tokens
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
    else:
        if temperature is not None:
            payload["temperature"] = temperature
        if provider == "gemini" and reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort

    cleaned_tools = normalize_tools_for_provider(tools, provider)
    if cleaned_tools is not None:
        payload["tools"] = cleaned_tools

    if response_format is not None:
        payload["response_format"] = response_format

    return payload


class UnifiedLLMClient:
    """Thin multi-provider wrapper backed by the official OpenAI Python SDK."""

    def __init__(
        self,
        provider: ProviderName,
        api_key: str,
        timeout_seconds: float = 25.0,
    ) -> None:
        if OpenAI is None or Timeout is None:
            raise RuntimeError(
                "Live mode requires 'openai'. Install with: pip install openai python-dotenv"
            )
        self.provider = provider
        base_url = GEMINI_OPENAI_BASE_URL if provider == "gemini" else None
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=Timeout(connect=5.0, read=timeout_seconds, write=10.0, pool=5.0),
            max_retries=1,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: ModelTier = "fast",
        temperature: float | None = 0.2,
        max_tokens: int = 256,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ProviderResult:
        """Execute a normalized chat completion against the configured provider."""
        payload = build_chat_payload(
            provider=self.provider,
            tier=tier,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tools=tools,
            response_format=response_format,
        )
        t0 = time.perf_counter()
        response = self._client.chat.completions.create(**payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        content = response.choices[0].message.content or ""
        usage = response.usage
        return ProviderResult(
            provider=self.provider,
            model=payload["model"],
            content=content,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        """Release underlying httpx connection pool."""
        self._client.close()


@dataclass
class CircuitState:
    """Tracks consecutive failures to short-circuit a degraded provider."""

    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    consecutive_failures: int = 0
    opened_at: float | None = None

    def is_open(self, now: float | None = None) -> bool:
        """Return True if circuit is open and cooldown has not elapsed."""
        if self.opened_at is None:
            return False
        current = time.monotonic() if now is None else now
        if current - self.opened_at >= self.cooldown_seconds:
            # Half-open recovery: allow next request to probe primary
            self.opened_at = None
            self.consecutive_failures = 0
            return False
        return True

    def record_success(self) -> None:
        """Reset failure counters on healthy response."""
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self, now: float | None = None) -> None:
        """Increment failure count and trip circuit when threshold reached."""
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.opened_at = time.monotonic() if now is None else now


@dataclass
class ResilientLLMRouter:
    """Routes requests to a primary provider with circuit-breaker failover."""

    clients: dict[ProviderName, Any]
    primary: ProviderName = "openai"
    fallback: ProviderName | None = "gemini"
    circuits: dict[ProviderName, CircuitState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in self.clients:
            self.circuits.setdefault(name, CircuitState())

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: ModelTier = "fast",
        **kwargs: Any,
    ) -> ProviderResult:
        """Try primary (unless circuit is open), failing over to secondary on transient errors."""
        order: list[ProviderName] = []
        if self.primary in self.clients and not self.circuits[self.primary].is_open():
            order.append(self.primary)
        if self.fallback and self.fallback in self.clients and self.fallback != self.primary:
            order.append(self.fallback)

        if not order:
            raise RuntimeError("No available providers configured or all circuits open.")

        last_error: Exception | None = None
        for provider_name in order:
            client = self.clients[provider_name]
            try:
                result = client.complete(messages, tier=tier, **kwargs)
                self.circuits[provider_name].record_success()
                return result
            except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError, RuntimeError) as exc:
                last_error = exc
                self.circuits[provider_name].record_failure()
                print(
                    f"[router] provider={provider_name} failed ({type(exc).__name__}); "
                    "attempting failover if configured...",
                    file=sys.stderr,
                )

        assert last_error is not None
        raise last_error


def run_offline_tests() -> None:
    """Verify compatibility transforms and circuit-breaker failover offline."""
    print("Running offline compatibility & router tests...")

    # 1. Verify developer -> system normalization for Gemini
    msgs = [
        {"role": "developer", "content": "Always output concise bullet points."},
        {"role": "user", "content": "Compare REST vs SSE."},
    ]
    gem_msgs = normalize_messages_for_provider(msgs, "gemini")
    oai_msgs = normalize_messages_for_provider(msgs, "openai")
    assert gem_msgs[0]["role"] == "system"
    assert oai_msgs[0]["role"] == "developer"
    assert msgs[0]["role"] == "developer", "Input list must not be mutated"

    # 2. Verify tool strict flag removal for Gemini
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "strict": True,
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    gem_tools = normalize_tools_for_provider(tools, "gemini")
    assert gem_tools is not None
    assert "strict" not in gem_tools[0]["function"]
    assert "strict" in tools[0]["function"]

    # 3. Verify o3-mini vs Gemini reasoning payload rules
    oai_reasoning = build_chat_payload(
        "openai", "reasoning", msgs, temperature=0.7, max_tokens=500, reasoning_effort="low"
    )
    assert "temperature" not in oai_reasoning
    assert oai_reasoning["max_completion_tokens"] == 500
    assert oai_reasoning["model"] == "o3-mini"

    gem_reasoning = build_chat_payload(
        "gemini", "reasoning", msgs, temperature=0.2, max_tokens=500, reasoning_effort="low"
    )
    assert gem_reasoning["model"] == "gemini-2.5-pro"
    assert gem_reasoning["messages"][0]["role"] == "system"
    assert gem_reasoning["reasoning_effort"] == "low"

    # 4. Verify router failover + circuit breaker tripping
    class _FailingStub:
        def complete(self, *args: Any, **kwargs: Any) -> ProviderResult:
            raise RuntimeError("Simulated 503 upstream outage")

    class _HealthyStub:
        def complete(self, *args: Any, **kwargs: Any) -> ProviderResult:
            return ProviderResult(
                provider="gemini",
                model="gemini-2.5-flash",
                content="Failover response OK",
                prompt_tokens=12,
                completion_tokens=4,
                latency_ms=42.0,
            )

    router = ResilientLLMRouter(
        clients={"openai": _FailingStub(), "gemini": _HealthyStub()},
        primary="openai",
        fallback="gemini",
    )
    router.circuits["openai"] = CircuitState(failure_threshold=2, cooldown_seconds=60.0)

    res1 = router.complete(msgs, tier="fast")
    assert res1.provider == "gemini"
    assert not router.circuits["openai"].is_open()

    res2 = router.complete(msgs, tier="fast")
    assert res2.provider == "gemini"
    assert router.circuits["openai"].is_open(), "Circuit should open after 2 failures"

    print("All offline compatibility & failover tests passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified OpenAI + Gemini Compat Lab")
    parser.add_argument("--provider", choices=["openai", "gemini"], default="gemini")
    parser.add_argument("--fallback", choices=["openai", "gemini", "none"], default="none")
    parser.add_argument("--tier", choices=["fast", "flagship", "reasoning"], default="fast")
    parser.add_argument("--test", action="store_true", help="Run offline test suite")
    args = parser.parse_args()

    load_dotenv()

    if args.test:
        run_offline_tests()
        return

    clients: dict[ProviderName, UnifiedLLMClient] = {}
    oai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gem_key = os.getenv("GEMINI_API_KEY", "").strip()

    if oai_key and not oai_key.startswith("sk-..."):
        clients["openai"] = UnifiedLLMClient("openai", api_key=oai_key)
    if gem_key and not gem_key.startswith("AIza..."):
        clients["gemini"] = UnifiedLLMClient("gemini", api_key=gem_key)

    primary: ProviderName = args.provider
    fallback: ProviderName | None = None if args.fallback == "none" else args.fallback

    if primary not in clients:
        print(
            f"Missing valid API key for primary provider '{primary}'.\n"
            "Set OPENAI_API_KEY / GEMINI_API_KEY in .env, or run with --test.",
            file=sys.stderr,
        )
        sys.exit(1)

    router = ResilientLLMRouter(clients=clients, primary=primary, fallback=fallback)
    try:
        result = router.complete(
            messages=[
                {"role": "developer", "content": "Answer concisely in 2 sentences."},
                {
                    "role": "user",
                    "content": "Why is an OpenAI-compatible Gemini endpoint useful in production?",
                },
            ],
            tier=args.tier,
            max_tokens=160,
        )
        print(f"Provider : {result.provider} ({result.model})")
        print(f"Tokens   : in={result.prompt_tokens}, out={result.completion_tokens}")
        print(f"Latency  : {result.latency_ms:.1f} ms")
        print(f"Response :\n{result.content.strip()}")
    finally:
        for client in clients.values():
            client.close()


if __name__ == "__main__":
    main()
