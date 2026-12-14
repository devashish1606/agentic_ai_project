"""Module 06 Lab 2: Pydantic v2 Structured Outputs & Discriminated Union Agent.

Demonstrates production-grade structured control loops:
1. Pydantic v2 `BaseModel` with `ConfigDict(extra="forbid")` so generated JSON
   Schemas emit `"additionalProperties": false` (required by OpenAI `strict: true`).
2. Reasoning-first field ordering (`reasoning: str` BEFORE `action: AgentAction`)
   so autoregressive constrained decoding generates Chain-of-Thought tokens
   before committing to an action or final answer.
3. O(1) Discriminated Union (`Annotated[Union[...], Field(discriminator="action_type")]`)
   routing every step into strongly typed Python action objects.
4. Semantic `@model_validator` enforcement (beyond what CFG/JSON Schema checks).
5. Bounded `retry-on-ValidationError` loop feeding `err.errors()` back to the LLM.
6. Multi-provider support: `--mock` (offline demo), OpenAI (`strict: true`),
   Google Gemini (OpenAI-compatible endpoint), and local Ollama.

Requires:
    pip install pydantic>=2.10.0  (and `openai`, `python-dotenv` for live mode)

Usage:
    python3 pydantic_structured_agent.py --mock
    python3 pydantic_structured_agent.py --test
    python3 pydantic_structured_agent.py --provider openai --prompt "Investigate API 503 spike"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Annotated, Any, Literal, Protocol, Union

try:
    from pydantic import (
        BaseModel,
        ConfigDict,
        Field,
        ValidationError,
        model_validator,
    )
except ImportError as exc:
    print(
        "ERROR: Module 06 Lab 2 requires Pydantic v2 (`pip install 'pydantic>=2.10.0'`).",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


# ---------------------------------------------------------------------------
# 1. Pydantic v2 Action Schemas (Discriminated Union + Reasoning-First)
# ---------------------------------------------------------------------------


class QueryLogsAction(BaseModel):
    """Search simulated production service logs."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["query_logs"]
    service: Literal["api-gateway", "auth-service", "billing-worker"]
    severity: Literal["WARN", "ERROR"] = "ERROR"
    limit: int = Field(default=5, ge=1, le=20)


class CheckMetricAction(BaseModel):
    """Fetch a time-windowed metric snapshot for a service."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["check_metric"]
    service: Literal["api-gateway", "auth-service", "billing-worker"]
    metric: Literal["error_rate_pct", "p99_latency_ms", "db_pool_utilization_pct"]


class FinalAnswerAction(BaseModel):
    """Terminal action delivering a grounded root-cause report."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["final_answer"]
    root_cause: str = Field(min_length=10, max_length=600)
    remediation: str = Field(min_length=10, max_length=600)
    evidence_ids: list[str] = Field(min_length=1, max_length=10)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_high_confidence_has_multiple_evidence(self) -> FinalAnswerAction:
        """Semantic business invariant: >= 0.9 confidence requires >= 2 evidence IDs."""
        if self.confidence >= 0.9 and len(self.evidence_ids) < 2:
            raise ValueError(
                "High-confidence diagnosis (>= 0.9) requires at least 2 distinct evidence_ids."
            )
        return self


AgentAction = Annotated[
    Union[QueryLogsAction, CheckMetricAction, FinalAnswerAction],
    Field(discriminator="action_type"),
]


class AgentTurn(BaseModel):
    """Top-level structured envelope returned by the LLM on every step.

    CRITICAL FIELD ORDERING:
    `reasoning` is declared FIRST so causal left-to-right token generation
    produces analytical scratchpad tokens BEFORE selecting `action`.
    """

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(
        min_length=10,
        description="Step-by-step deduction based on observations before choosing an action.",
    )
    action: AgentAction


def build_openai_strict_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a strict-mode JSON Schema compatible with OpenAI Structured Outputs.

    Ensures every object schema node specifies `additionalProperties: false` and
    lists all properties in `required` when strict mode is enabled.
    """
    schema = model_cls.model_json_schema()

    def _harden(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
                props = node.get("properties")
                if isinstance(props, dict):
                    node["required"] = list(props.keys())
            for val in node.values():
                _harden(val)
        elif isinstance(node, list):
            for item in node:
                _harden(item)

    _harden(schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": model_cls.__name__,
            "strict": True,
            "schema": schema,
        },
    }


# ---------------------------------------------------------------------------
# 2. Simulated Production Telemetry Environment
# ---------------------------------------------------------------------------

_LOGS_DB: dict[tuple[str, str], list[dict[str, str]]] = {
    ("api-gateway", "ERROR"): [
        {
            "id": "LOG-401",
            "msg": "Upstream timeout calling auth-service /verify after 1500ms",
        },
        {
            "id": "LOG-402",
            "msg": "HTTP 503 returned to client; circuit breaker half-open for auth-service",
        },
    ],
    ("auth-service", "ERROR"): [
        {
            "id": "LOG-512",
            "msg": "psycopg2.pool.PoolError: connection pool exhausted (max=50/50 active)",
        },
        {
            "id": "LOG-513",
            "msg": "Token validation stalled waiting for primary Postgres connection slot",
        },
    ],
    ("billing-worker", "ERROR"): [],
}

_METRICS_DB: dict[tuple[str, str], dict[str, Any]] = {
    ("api-gateway", "error_rate_pct"): {"value": 18.4, "baseline": 0.2, "id": "MET-101"},
    ("api-gateway", "p99_latency_ms"): {"value": 1520, "baseline": 45, "id": "MET-102"},
    ("auth-service", "db_pool_utilization_pct"): {
        "value": 100.0,
        "baseline": 34.0,
        "id": "MET-201",
    },
    ("auth-service", "p99_latency_ms"): {"value": 1495, "baseline": 18, "id": "MET-202"},
}


def execute_typed_action(action: AgentAction) -> dict[str, Any]:
    """Dispatch a validated Pydantic action using exhaustive type matching."""
    if isinstance(action, QueryLogsAction):
        entries = _LOGS_DB.get((action.service, action.severity), [])[: action.limit]
        return {
            "service": action.service,
            "severity": action.severity,
            "count": len(entries),
            "entries": entries,
        }
    if isinstance(action, CheckMetricAction):
        snapshot = _METRICS_DB.get(
            (action.service, action.metric),
            {"value": 0.0, "baseline": 0.0, "id": "MET-UNKNOWN"},
        )
        return {
            "service": action.service,
            "metric": action.metric,
            **snapshot,
        }
    if isinstance(action, FinalAnswerAction):
        return action.model_dump()
    raise TypeError(f"Unhandled action type: {type(action)}")


# ---------------------------------------------------------------------------
# 3. Structured Backends (Mock + Live OpenAI-Compatible)
# ---------------------------------------------------------------------------


class StructuredLLMBackend(Protocol):
    model: str

    def generate_json(self, messages: list[dict[str, str]]) -> str: ...


class MockStructuredBackend:
    """Offline simulator showcasing typed actions AND ValidationError retry recovery."""

    def __init__(self, model: str = "mock-structured-v1") -> None:
        self.model = model
        self._call_count = 0

    def generate_json(self, messages: list[dict[str, str]]) -> str:
        self._call_count += 1
        last_user_msg = messages[-1]["content"]

        # Demonstrate automatic recovery if the previous response failed Pydantic validation.
        if "SCHEMA_VALIDATION_ERROR" in last_user_msg:
            return json.dumps(
                {
                    "reasoning": (
                        "Previous final_answer failed semantic validation because confidence=0.95 "
                        "requires at least 2 evidence_ids. I have LOG-401, LOG-512, and MET-201."
                    ),
                    "action": {
                        "action_type": "final_answer",
                        "root_cause": (
                            "auth-service Postgres connection pool reached 100% saturation (50/50), "
                            "causing 1500ms upstream timeouts and HTTP 503s at api-gateway."
                        ),
                        "remediation": (
                            "Increase PgBouncer pool capacity, terminate idle-in-transaction queries, "
                            "and add a 300ms DB acquire timeout on auth-service."
                        ),
                        "evidence_ids": ["LOG-401", "LOG-512", "MET-201"],
                        "confidence": 0.95,
                    },
                }
            )

        if self._call_count == 1:
            return json.dumps(
                {
                    "reasoning": "Start by checking api-gateway ERROR logs to see why clients receive 503.",
                    "action": {
                        "action_type": "query_logs",
                        "service": "api-gateway",
                        "severity": "ERROR",
                        "limit": 5,
                    },
                }
            )

        if self._call_count == 2:
            return json.dumps(
                {
                    "reasoning": "api-gateway is timing out calling auth-service. Inspect auth-service ERROR logs.",
                    "action": {
                        "action_type": "query_logs",
                        "service": "auth-service",
                        "severity": "ERROR",
                        "limit": 5,
                    },
                }
            )

        if self._call_count == 3:
            return json.dumps(
                {
                    "reasoning": "Logs point to Postgres PoolError. Verify auth-service db_pool_utilization_pct metric.",
                    "action": {
                        "action_type": "check_metric",
                        "service": "auth-service",
                        "metric": "db_pool_utilization_pct",
                    },
                }
            )

        # Turn 4: Intentionally violate the @model_validator rule (confidence >= 0.9 with only 1 evidence ID)
        # to prove the retry-on-ValidationError self-healing loop works!
        return json.dumps(
            {
                "reasoning": "All evidence points to auth-service DB pool exhaustion. Emit diagnosis.",
                "action": {
                    "action_type": "final_answer",
                    "root_cause": "auth-service Postgres connection pool saturated causing gateway 503s.",
                    "remediation": "Enable PgBouncer pooling and cap query timeouts.",
                    "evidence_ids": ["LOG-512"],  # Intentional semantic violation!
                    "confidence": 0.95,
                },
            }
        )


class OpenAIStructuredBackend:
    """Live backend using OpenAI `strict: true` JSON schema (or Gemini/Ollama JSON mode)."""

    def __init__(self, provider: Literal["openai", "gemini", "ollama"], model: str | None = None) -> None:
        try:
            from dotenv import load_dotenv
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Live mode requires `openai` and `python-dotenv`. "
                "Install requirements or run with `--mock`."
            ) from exc

        load_dotenv()
        self.provider = provider
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError("OPENAI_API_KEY is not set.")
            self.client = OpenAI(api_key=api_key)
            self.model = model or "gpt-4o-mini"
            self.response_format = build_openai_strict_schema(AgentTurn)
        elif provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY is not set.")
            self.client = OpenAI(api_key=api_key, base_url=GEMINI_OPENAI_BASE_URL)
            self.model = model or "gemini-2.5-flash"
            # Gemini OpenAI-compat supports json_object reliably across nested unions;
            # Pydantic + retry-on-ValidationError enforces the strict contract.
            self.response_format = {"type": "json_object"}
        else:
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1"
            self.client = OpenAI(api_key="ollama", base_url=base_url)
            self.model = model or "qwen2.5:7b"
            self.response_format = {"type": "json_object"}

    def generate_json(self, messages: list[dict[str, str]]) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            response_format=self.response_format,
        )
        return resp.choices[0].message.content or "{}"


# ---------------------------------------------------------------------------
# 4. Retry-on-ValidationError Loop & Agent Driver
# ---------------------------------------------------------------------------


def parse_turn_with_retries(
    backend: StructuredLLMBackend,
    messages: list[dict[str, str]],
    max_parse_retries: int = 2,
    verbose: bool = True,
) -> tuple[AgentTurn, int]:
    """Call the LLM and validate into `AgentTurn`, feeding `ValidationError` back on failure."""
    attempt = 0
    working_messages = list(messages)

    while True:
        attempt += 1
        raw_json = backend.generate_json(working_messages)
        try:
            turn = AgentTurn.model_validate_json(raw_json)
            return turn, attempt - 1
        except ValidationError as exc:
            if verbose:
                print(f"  [ValidationRetry {attempt}/{max_parse_retries + 1}] Caught Pydantic ValidationError:")
                for err in exc.errors():
                    print(f"    - loc={err['loc']} msg={err['msg']}")
            if attempt > max_parse_retries:
                raise RuntimeError(
                    f"Model failed schema validation after {attempt} attempts: {exc}"
                ) from exc

            feedback = {
                "error_type": "SCHEMA_VALIDATION_ERROR",
                "errors": [
                    {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                    for e in exc.errors()
                ],
                "instruction": "Fix ONLY the validation errors above and emit valid JSON matching AgentTurn.",
            }
            working_messages.append({"role": "assistant", "content": raw_json})
            working_messages.append({"role": "user", "content": json.dumps(feedback)})


def run_structured_agent(
    goal: str,
    backend: StructuredLLMBackend,
    max_steps: int = 8,
    max_parse_retries: int = 2,
    verbose: bool = True,
) -> tuple[FinalAnswerAction, int, int]:
    """Run a typed investigation loop until `FinalAnswerAction` or `max_steps`."""
    schema_hint = json.dumps(AgentTurn.model_json_schema())
    system_prompt = (
        "You are an SRE Incident Investigation Agent.\n"
        "Respond strictly with JSON conforming to the AgentTurn schema.\n"
        "Always investigate logs and metrics before returning `final_answer`.\n"
        f"Schema reference: {schema_hint}"
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": goal},
    ]

    total_retries = 0
    for step in range(1, max_steps + 1):
        turn, retries = parse_turn_with_retries(
            backend=backend,
            messages=messages,
            max_parse_retries=max_parse_retries,
            verbose=verbose,
        )
        total_retries += retries

        if verbose:
            print(f"\n--- Step {step} (parse_retries={retries}) ---")
            print(f"Reasoning: {turn.reasoning}")
            print(f"Action:    {turn.action.action_type} -> {turn.action.model_dump()}")

        if isinstance(turn.action, FinalAnswerAction):
            return turn.action, step, total_retries

        observation = execute_typed_action(turn.action)
        if verbose:
            print(f"Observed:  {json.dumps(observation)}")

        messages.append({"role": "assistant", "content": turn.model_dump_json()})
        messages.append(
            {
                "role": "user",
                "content": f"Tool observation: {json.dumps(observation)}",
            }
        )

    raise RuntimeError(f"Agent did not reach FinalAnswerAction within max_steps={max_steps}.")


# ---------------------------------------------------------------------------
# 5. Offline Self-Tests & CLI
# ---------------------------------------------------------------------------


def run_self_tests() -> None:
    """Verify strict schema generation, discriminated union, semantic validator, and mock loop."""
    strict_fmt = build_openai_strict_schema(AgentTurn)
    root_schema = strict_fmt["json_schema"]["schema"]
    assert root_schema["additionalProperties"] is False
    assert list(root_schema["properties"].keys())[0] == "reasoning"

    # Semantic validator blocks >= 0.9 confidence with < 2 evidence IDs
    try:
        FinalAnswerAction(
            action_type="final_answer",
            root_cause="Database pool exhausted under load.",
            remediation="Increase pool size and add timeouts.",
            evidence_ids=["LOG-512"],
            confidence=0.95,
        )
        raise AssertionError("Expected ValidationError for single evidence_id at 0.95 confidence")
    except ValidationError:
        pass

    # End-to-end mock run exercises validation failure + automatic retry recovery
    final, steps, retries = run_structured_agent(
        goal="Investigate elevated HTTP 503 errors on api-gateway.",
        backend=MockStructuredBackend(),
        verbose=False,
    )
    assert steps == 4
    assert retries == 1
    assert len(final.evidence_ids) >= 2
    assert "pool" in final.root_cause.lower()
    print("ALL STRUCTURED AGENT TESTS PASSED: strict schema, reasoning-first ordering, semantic validator, retry recovery.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Module 06 Lab 2: Pydantic v2 Structured Agent")
    parser.add_argument(
        "--provider",
        choices=["mock", "openai", "gemini", "ollama"],
        default="mock",
        help="LLM backend (default: mock)",
    )
    parser.add_argument("--mock", action="store_true", help="Run offline mock demonstration")
    parser.add_argument("--model", default=None, help="Override provider model")
    parser.add_argument(
        "--prompt",
        default="Investigate why api-gateway is returning HTTP 503 errors and provide root cause + remediation.",
        help="Incident investigation prompt",
    )
    parser.add_argument("--test", action="store_true", help="Run unit verification")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return 0

    provider = "mock" if args.mock else args.provider
    backend: StructuredLLMBackend = (
        MockStructuredBackend()
        if provider == "mock"
        else OpenAIStructuredBackend(provider=provider, model=args.model)
    )

    print(f"=== Running Pydantic Structured Agent (provider={provider}, model={backend.model}) ===")
    final, steps, retries = run_structured_agent(goal=args.prompt, backend=backend, verbose=True)

    print("\n=== Verified Typed FinalAnswerAction ===")
    print(final.model_dump_json(indent=2))
    print(f"\n[Summary] steps={steps} | validation_retries_recovered={retries}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
