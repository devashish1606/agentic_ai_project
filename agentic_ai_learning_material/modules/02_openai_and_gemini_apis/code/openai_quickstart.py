"""Module 02 Lab: Production OpenAI Python SDK Quickstart.

Demonstrates:
1. Safe environment loading via python-dotenv (never hardcoding keys).
2. Explicit httpx timeouts and connection lifecycle management.
3. Exponential backoff with full jitter for transient 429/5xx/timeout errors.
4. Synchronous Chat Completions with cached/reasoning token cost accounting.
5. Streaming SSE Chat Completions with TTFT (Time To First Token) & TPOT metrics.
6. Responses API (openai>=1.66+) comparison example.
7. Offline `--dry-run` mode to verify cost math, backoff, and client setup.

Usage:
    python3 openai_quickstart.py --dry-run
    python3 openai_quickstart.py
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

import httpx
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
    Timeout,
)

T = TypeVar("T")

# Approximate reference rates in USD per 1,000,000 tokens (verify current pricing).
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "cached_input": 0.50, "output": 8.00},
    "o3-mini": {"input": 1.10, "cached_input": 0.55, "output": 4.40},
}


@dataclass(frozen=True)
class UsageReport:
    """Structured token and cost breakdown for a single LLM invocation."""

    model: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    ttft_ms: float | None = None

    def format_summary(self) -> str:
        """Render a concise single-line telemetry summary."""
        ttft_part = f" | TTFT={self.ttft_ms:.1f}ms" if self.ttft_ms is not None else ""
        return (
            f"[{self.model}] in={self.prompt_tokens} (cached={self.cached_tokens}) "
            f"| out={self.completion_tokens} (reasoning={self.reasoning_tokens}) "
            f"| cost=${self.estimated_cost_usd:.6f} | latency={self.latency_ms:.1f}ms"
            f"{ttft_part}"
        )


def compute_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Compute request cost in USD separating cached vs uncached input tokens."""
    pricing = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M["gpt-4o-mini"])
    uncached_input = max(prompt_tokens - cached_tokens, 0)
    cost = (
        uncached_input * pricing["input"]
        + cached_tokens * pricing["cached_input"]
        + completion_tokens * pricing["output"]
    ) / 1_000_000.0
    return cost


def extract_usage_report(
    model: str,
    usage: Any,
    latency_ms: float,
    ttft_ms: float | None = None,
) -> UsageReport:
    """Normalize OpenAI ChatCompletion/Stream usage objects into a UsageReport."""
    if usage is None:
        return UsageReport(
            model=model,
            prompt_tokens=0,
            cached_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
        )

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

    prompt_details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = int(getattr(prompt_details, "cached_tokens", 0) or 0)

    completion_details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = int(getattr(completion_details, "reasoning_tokens", 0) or 0)

    cost = compute_cost_usd(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )
    return UsageReport(
        model=model,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        estimated_cost_usd=cost,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
    )


def compute_full_jitter_delay(
    attempt: int,
    base_seconds: float = 0.5,
    max_seconds: float = 16.0,
    retry_after_seconds: float | None = None,
) -> float:
    """Calculate exponential backoff with full jitter, honoring Retry-After."""
    cap = min(max_seconds, base_seconds * (2**attempt))
    jittered = random.uniform(0.0, cap)
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return max(jittered, retry_after_seconds)
    return jittered


def _is_retryable_error(exc: Exception) -> tuple[bool, float | None]:
    """Classify OpenAI exceptions into (should_retry, retry_after_seconds)."""
    if isinstance(exc, (AuthenticationError, PermissionDeniedError, BadRequestError)):
        return False, None

    if isinstance(exc, RateLimitError):
        # Hard billing quota exhaustion cannot be resolved by retrying.
        msg = str(exc).lower()
        if "insufficient_quota" in msg:
            return False, None
        retry_after = None
        response = getattr(exc, "response", None)
        if response is not None:
            raw_header = response.headers.get("retry-after")
            if raw_header:
                try:
                    retry_after = float(raw_header)
                except ValueError:
                    retry_after = None
        return True, retry_after

    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True, None

    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500 or exc.status_code in (408, 409), None

    return False, None


def call_with_jitter_backoff(
    fn: Callable[[], T],
    max_attempts: int = 4,
    base_seconds: float = 0.5,
    max_seconds: float = 16.0,
) -> T:
    """Execute an OpenAI SDK call with full-jitter exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - intentional SDK boundary guard
            last_exc = exc
            retryable, retry_after = _is_retryable_error(exc)
            if not retryable or attempt == max_attempts - 1:
                raise
            delay = compute_full_jitter_delay(
                attempt=attempt,
                base_seconds=base_seconds,
                max_seconds=max_seconds,
                retry_after_seconds=retry_after,
            )
            print(
                f"[retry] attempt={attempt + 1}/{max_attempts} "
                f"error={type(exc).__name__} sleeping={delay:.2f}s",
                file=sys.stderr,
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


def build_openai_client(api_key: str) -> OpenAI:
    """Create a production-configured OpenAI client with strict httpx timeouts."""
    # Disable built-in SDK retries (max_retries=0) when wrapping with our own
    # custom jittered retry policy so retries don't multiply (e.g., 3 x 4 = 12).
    return OpenAI(
        api_key=api_key,
        timeout=Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
        max_retries=0,
    )


def run_sync_completion(client: OpenAI, model: str) -> UsageReport:
    """Execute a standard synchronous Chat Completion call."""
    print("\n--- 1. Sync Chat Completions ---")
    t0 = time.perf_counter()
    response = call_with_jitter_backoff(
        lambda: client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise distributed systems engineer.",
                },
                {
                    "role": "user",
                    "content": "Explain why HTTP 429 retries need jitter in 2 sentences.",
                },
            ],
            temperature=0.2,
            max_completion_tokens=120,
        )
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    content = response.choices[0].message.content or ""
    print(f"Answer: {content.strip()}")
    report = extract_usage_report(model, response.usage, latency_ms)
    print(report.format_summary())
    return report


def run_streaming_completion(client: OpenAI, model: str) -> UsageReport:
    """Execute a streaming SSE Chat Completion call with TTFT tracking."""
    print("\n--- 2. Streaming SSE Chat Completions ---")
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    usage_obj: Any = None

    stream = call_with_jitter_backoff(
        lambda: client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Be brief and exact."},
                {
                    "role": "user",
                    "content": "List 3 metrics tracked in LLM streaming telemetry.",
                },
            ],
            max_completion_tokens=140,
            stream=True,
            stream_options={"include_usage": True},
        )
    )

    print("Stream: ", end="", flush=True)
    for chunk in stream:
        if chunk.usage is not None:
            usage_obj = chunk.usage
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                print(delta, end="", flush=True)

    print()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    report = extract_usage_report(model, usage_obj, latency_ms, ttft_ms=ttft_ms)
    print(report.format_summary())
    return report


def run_responses_api_demo(client: OpenAI, model: str) -> None:
    """Demonstrate the newer OpenAI Responses API if supported by the SDK."""
    print("\n--- 3. OpenAI Responses API ---")
    if not hasattr(client, "responses"):
        print("client.responses not available in installed openai package version.")
        return

    t0 = time.perf_counter()
    resp = call_with_jitter_backoff(
        lambda: client.responses.create(
            model=model,
            instructions="Respond in exactly one crisp sentence.",
            input="What is the advantage of project-scoped API keys?",
            max_output_tokens=80,
        )
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Output: {resp.output_text.strip()}")
    if getattr(resp, "usage", None) is not None:
        in_tok = getattr(resp.usage, "input_tokens", 0)
        out_tok = getattr(resp.usage, "output_tokens", 0)
        print(f"[{model}] input_tokens={in_tok} | output_tokens={out_tok} | latency={latency_ms:.1f}ms")


def run_dry_run_checks() -> None:
    """Offline self-tests validating cost math, jitter bounds, and client config."""
    print("Running offline --dry-run checks (no network or API key required)...")

    # 1. Cost math with cached tokens
    cost = compute_cost_usd(
        model="gpt-4o-mini",
        prompt_tokens=2000,
        cached_tokens=1500,
        completion_tokens=500,
    )
    expected = (500 * 0.15 + 1500 * 0.075 + 500 * 0.60) / 1_000_000.0
    assert abs(cost - expected) < 1e-12, f"Expected {expected}, got {cost}"

    # 2. Full jitter bounds + Retry-After floor
    for attempt in range(4):
        d = compute_full_jitter_delay(attempt, base_seconds=0.5, max_seconds=4.0)
        assert 0.0 <= d <= min(4.0, 0.5 * (2**attempt))
    floored = compute_full_jitter_delay(0, base_seconds=0.5, retry_after_seconds=3.5)
    assert floored >= 3.5

    # 3. Retry classification check
    dummy_client = build_openai_client(api_key="sk-proj-dry-run-placeholder")
    assert dummy_client.max_retries == 0

    # 4. Usage extraction check with nested details objects
    class _PromptDetails:
        cached_tokens = 1024

    class _CompletionDetails:
        reasoning_tokens = 256

    class _Usage:
        prompt_tokens = 2048
        completion_tokens = 512
        prompt_tokens_details = _PromptDetails()
        completion_tokens_details = _CompletionDetails()

    report = extract_usage_report("o3-mini", _Usage(), latency_ms=420.5, ttft_ms=110.2)
    assert report.cached_tokens == 1024
    assert report.reasoning_tokens == 256
    print(f"Sample telemetry output: {report.format_summary()}")
    print("All --dry-run checks passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 02 OpenAI SDK Quickstart")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline validation checks without calling the OpenAI API",
    )
    args = parser.parse_args()

    load_dotenv()

    if args.dry_run:
        run_dry_run_checks()
        return

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key.startswith("sk-..."):
        print(
            "OPENAI_API_KEY is missing or still set to the .env.example placeholder.\n"
            "Set OPENAI_API_KEY in .env to run live calls, or pass --dry-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = build_openai_client(api_key=api_key)
    try:
        run_sync_completion(client, args.model)
        run_streaming_completion(client, args.model)
        run_responses_api_demo(client, args.model)
    finally:
        client.close()


if __name__ == "__main__":
    main()
