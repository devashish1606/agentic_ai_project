"""Module 06 Lab 1: Complete ReAct Tool-Calling Agent from Scratch.

Demonstrates production-grade fundamentals of an AI agent loop:
1. Clean declarative `ToolRegistry` dispatcher (JSON Schema + Python callable).
2. Safe AST-based math evaluator (`calculate`) without insecure `eval()`.
3. Self-healing error feedback (`role="tool"` JSON error payloads so the LLM
   diagnoses bad arguments or runtime errors and retries on the next turn).
4. Canonical-argument `LoopDetector` to halt degenerate repeating tool calls.
5. `TokenBudgetTracker` tracking prompt, completion, and cached tokens plus
   estimated USD cost, with graceful `tool_choice="none"` final synthesis.
6. Multi-provider support: `--mock` (offline, zero dependencies/keys), OpenAI,
   Google Gemini (OpenAI-compatible endpoint), and local Ollama.

Usage:
    python3 first_react_agent.py --mock
    python3 first_react_agent.py --test
    python3 first_react_agent.py --provider openai --prompt "Compare GPU monthly costs..."
    python3 first_react_agent.py --provider gemini --prompt "..."
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"

ProviderName = Literal["mock", "openai", "gemini", "ollama"]

# Approximate per-1M token pricing (USD) for observability demonstrations.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "mock-react-v1": (0.15, 0.60),
}


# ---------------------------------------------------------------------------
# 1. Safe Observation Truncation & AST Math Evaluator
# ---------------------------------------------------------------------------


def truncate_observation(text: str, max_chars: int = 2400) -> str:
    """Bound tool output using head + tail preservation.

    Keeping both ends preserves headers/IDs at the top and error traces/totals
    at the bottom while preventing huge payloads from blowing up the context.
    """
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.45)
    tail_len = max_chars - head_len
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n... [truncated {omitted} chars] ...\n{text[-tail_len:]}"


_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "abs": abs,
    "round": round,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def safe_eval_math(expression: str) -> float:
    """Safely evaluate arithmetic expressions using Python's AST module.

    Rejects attribute access, imports, subscripts, and arbitrary function calls.
    """
    if len(expression) > 200:
        raise ValueError("Expression exceeds maximum length of 200 characters.")

    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTANTS:
                return _SAFE_CONSTANTS[node.id]
            raise ValueError(f"Unsupported identifier: '{node.id}'")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent magnitude capped at 100 for safety.")
            return float(_BINARY_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name not in _SAFE_MATH_FUNCS or len(node.args) != 1 or node.keywords:
                raise ValueError(f"Unsupported math function call: '{func_name}'")
            return float(_SAFE_MATH_FUNCS[func_name](_eval(node.args[0])))
        raise ValueError(f"Disallowed syntax node: {type(node).__name__}")

    return _eval(tree)


# ---------------------------------------------------------------------------
# 2. Declarative Tool Registry & Error-Feedback Dispatcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """Binds a JSON-schema tool definition to its Python handler."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def to_openai_tool(self) -> dict[str, Any]:
        """Serialize to OpenAI chat-completions `tools[]` wire format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Central registry that validates and dispatches tool invocations safely."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool registration: '{spec.name}'")
        self._tools[spec.name] = spec

    def openai_schemas(self) -> list[dict[str, Any]]:
        """Return schemas in deterministic sorted order for KV-cache prefix stability."""
        return [self._tools[name].to_openai_tool() for name in sorted(self._tools)]

    def dispatch(self, name: str, raw_arguments: str) -> tuple[bool, str]:
        """Execute a tool call, returning `(ok, json_observation_string)`.

        Never raises unhandled exceptions back into the agent loop; instead,
        formats structured error JSON so the LLM can self-correct on the next turn.
        """
        if name not in self._tools:
            payload = {
                "ok": False,
                "error_type": "UnknownToolError",
                "message": f"Tool '{name}' does not exist.",
                "available_tools": sorted(self._tools),
            }
            return False, json.dumps(payload)

        try:
            parsed_args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            if not isinstance(parsed_args, dict):
                raise TypeError("Tool arguments JSON must decode to an object.")
        except (json.JSONDecodeError, TypeError) as exc:
            payload = {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": f"Malformed tool JSON arguments: {exc}",
                "hint": "Provide a valid JSON object matching the tool schema.",
            }
            return False, json.dumps(payload)

        spec = self._tools[name]
        try:
            result = spec.handler(**parsed_args)
            serialized = json.dumps({"ok": True, "result": result}, ensure_ascii=False)
            return True, truncate_observation(serialized)
        except Exception as exc:
            payload = {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "hint": "Inspect the error message, fix your arguments, and retry.",
            }
            return False, truncate_observation(json.dumps(payload))


# ---------------------------------------------------------------------------
# 3. Domain Tools (Deterministic Offline Knowledge + Calculator)
# ---------------------------------------------------------------------------

_CLOUD_GPU_CATALOG: dict[str, dict[str, Any]] = {
    "a10g": {
        "sku": "g5.xlarge",
        "vram_gb": 24,
        "hourly_usd": 1.006,
        "spot_hourly_usd": 0.41,
        "best_for": "7B-13B quantized inference & embedding services",
    },
    "l4": {
        "sku": "g6.xlarge",
        "vram_gb": 24,
        "hourly_usd": 0.805,
        "spot_hourly_usd": 0.34,
        "best_for": "Cost-efficient FP8 / INT4 inference workloads",
    },
    "a100-80gb": {
        "sku": "p4de.single",
        "vram_gb": 80,
        "hourly_usd": 4.10,
        "spot_hourly_usd": 1.85,
        "best_for": "70B quantized serving or LoRA fine-tuning",
    },
    "h100-80gb": {
        "sku": "p5.single",
        "vram_gb": 80,
        "hourly_usd": 8.95,
        "spot_hourly_usd": 4.20,
        "best_for": "High-throughput tensor-parallel production inference",
    },
}

_RUNBOOKS: list[dict[str, str]] = [
    {
        "id": "RB-101",
        "title": "Monthly Cloud Compute Billing Formula",
        "content": (
            "Standard 24/7 monthly billing uses 730 hours/month. "
            "Reserved 1-year commitments grant a 32% discount off on-demand hourly rates."
        ),
    },
    {
        "id": "RB-102",
        "title": "Agentic KV-Cache Stability Guidelines",
        "content": (
            "Keep system prompts and sorted tool schemas immutable across agent turns. "
            "Mutating timestamps in the system prompt invalidates prefix KV caches."
        ),
    },
]


def tool_lookup_gpu_pricing(gpu_model: str) -> dict[str, Any]:
    """Look up hourly on-demand and spot pricing for a GPU tier."""
    key = gpu_model.strip().lower()
    if key not in _CLOUD_GPU_CATALOG:
        raise KeyError(
            f"Unknown gpu_model '{gpu_model}'. Valid keys: {sorted(_CLOUD_GPU_CATALOG)}"
        )
    return {"gpu_model": key, **_CLOUD_GPU_CATALOG[key]}


def tool_search_runbook(query: str) -> list[dict[str, str]]:
    """Search internal engineering runbooks by keyword overlap."""
    terms = [t.lower() for t in query.split() if len(t) > 2]
    matches: list[dict[str, str]] = []
    for doc in _RUNBOOKS:
        haystack = f"{doc['title']} {doc['content']}".lower()
        if any(term in haystack for term in terms):
            matches.append(doc)
    return matches or [{"id": "NONE", "title": "No match", "content": "Try broader terms."}]


def tool_calculate(expression: str) -> dict[str, Any]:
    """Evaluate a mathematical expression safely via AST."""
    value = safe_eval_math(expression)
    return {"expression": expression, "value": round(value, 6)}


def build_default_registry() -> ToolRegistry:
    """Construct the default tool registry used by the ReAct lab."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="lookup_gpu_pricing",
            description="Fetch cloud GPU pricing and VRAM specs by model key (e.g., 'l4', 'a10g', 'a100-80gb', 'h100-80gb').",
            parameters={
                "type": "object",
                "properties": {
                    "gpu_model": {
                        "type": "string",
                        "description": "GPU identifier such as 'l4', 'a10g', 'a100-80gb', or 'h100-80gb'.",
                    }
                },
                "required": ["gpu_model"],
                "additionalProperties": False,
            },
            handler=tool_lookup_gpu_pricing,
        )
    )
    registry.register(
        ToolSpec(
            name="search_runbook",
            description="Search internal engineering runbooks for billing rules or agent architecture standards.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords to search across runbook titles and bodies.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=tool_search_runbook,
        )
    )
    registry.register(
        ToolSpec(
            name="calculate",
            description="Safely evaluate arithmetic expressions (supports +, -, *, /, **, sqrt, round).",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '0.805 * 730 * 0.68'.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
            handler=tool_calculate,
        )
    )
    return registry


# ---------------------------------------------------------------------------
# 4. Loop Detector & Token Budget Tracker
# ---------------------------------------------------------------------------


class LoopDetector:
    """Detects repetitive `(tool_name, canonical_arguments)` action cycles."""

    def __init__(self, max_repeats: int = 2) -> None:
        self.max_repeats = max_repeats
        self._counts: dict[str, int] = {}

    @staticmethod
    def _fingerprint(tool_name: str, raw_arguments: str) -> str:
        try:
            canonical = json.dumps(json.loads(raw_arguments), sort_keys=True)
        except json.JSONDecodeError:
            canonical = raw_arguments.strip()
        digest = hashlib.sha256(f"{tool_name}:{canonical}".encode("utf-8")).hexdigest()
        return digest[:16]

    def record_and_check(self, tool_name: str, raw_arguments: str) -> bool:
        """Record call signature; return True if repetition exceeds threshold."""
        fp = self._fingerprint(tool_name, raw_arguments)
        self._counts[fp] = self._counts.get(fp, 0) + 1
        return self._counts[fp] > self.max_repeats


@dataclass
class TokenBudgetTracker:
    """Tracks token consumption, cache hits, and USD budget across steps."""

    model: str
    max_steps: int = 8
    max_total_tokens: int = 20_000
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    steps_executed: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(self.model, (0.50, 1.50))
        uncached_prompt = max(0, self.prompt_tokens - self.cached_tokens)
        cached_rate = in_rate * 0.25  # Typical 75% prompt-cache discount
        return (
            (uncached_prompt * in_rate)
            + (self.cached_tokens * cached_rate)
            + (self.completion_tokens * out_rate)
        ) / 1_000_000.0

    def record_usage(self, prompt: int, completion: int, cached: int = 0) -> None:
        self.steps_executed += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cached_tokens += cached

    def exhausted_reason(self) -> str | None:
        if self.steps_executed >= self.max_steps:
            return f"max_steps ({self.max_steps}) reached"
        if self.total_tokens >= self.max_total_tokens:
            return f"max_total_tokens ({self.max_total_tokens}) reached"
        return None


# ---------------------------------------------------------------------------
# 5. Unified LLM Backend Protocol (Mock + Live OpenAI-Compatible)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class NormalizedResponse:
    content: str | None
    tool_calls: list[NormalizedToolCall]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0


class LLMBackend(Protocol):
    model: str

    def create_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> NormalizedResponse: ...


class MockReActBackend:
    """Deterministic offline simulator demonstrating multi-step ReAct + error recovery.

    Scenario:
      Turn 1: Looks up runbook for monthly billing hours & reserved discount.
      Turn 2: Intentionally queries `'l4-gpu'` (invalid key) -> receives error feedback!
      Turn 3: Self-corrects to `'l4'` and `'a10g'` in parallel tool calls.
      Turn 4: Calls `calculate` for both 1-year reserved monthly costs.
      Turn 5: Produces final synthesized recommendation.
    """

    def __init__(self, model: str = "mock-react-v1") -> None:
        self.model = model
        self._turn = 0

    def create_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> NormalizedResponse:
        self._turn += 1
        if tool_choice == "none":
            return NormalizedResponse(
                content=(
                    "[Budget Guardrail Summary] Completed partial analysis within budget. "
                    "Verified runbook rules and GPU pricing retrieved so far."
                ),
                tool_calls=[],
                finish_reason="stop",
                prompt_tokens=420,
                completion_tokens=48,
                cached_tokens=280,
            )

        if self._turn == 1:
            return NormalizedResponse(
                content="Thought: I need the internal billing formula (hours/month & reserved discount) first.",
                tool_calls=[
                    NormalizedToolCall(
                        id="call_mock_1",
                        name="search_runbook",
                        arguments=json.dumps({"query": "monthly billing reserved discount"}),
                    )
                ],
                finish_reason="tool_calls",
                prompt_tokens=360,
                completion_tokens=32,
                cached_tokens=0,
            )

        if self._turn == 2:
            # Intentional mistake to demonstrate self-healing tool error feedback.
            return NormalizedResponse(
                content="Thought: Now let's inspect pricing for 'l4-gpu'.",
                tool_calls=[
                    NormalizedToolCall(
                        id="call_mock_2",
                        name="lookup_gpu_pricing",
                        arguments=json.dumps({"gpu_model": "l4-gpu"}),
                    )
                ],
                finish_reason="tool_calls",
                prompt_tokens=490,
                completion_tokens=28,
                cached_tokens=340,
            )

        if self._turn == 3:
            # Reacts to error message listing valid keys ['a100-80gb', 'a10g', 'h100-80gb', 'l4'].
            return NormalizedResponse(
                content="Thought: The catalog uses 'l4' and 'a10g' (not 'l4-gpu'). Let's fetch both in parallel.",
                tool_calls=[
                    NormalizedToolCall(
                        id="call_mock_3a",
                        name="lookup_gpu_pricing",
                        arguments=json.dumps({"gpu_model": "l4"}),
                    ),
                    NormalizedToolCall(
                        id="call_mock_3b",
                        name="lookup_gpu_pricing",
                        arguments=json.dumps({"gpu_model": "a10g"}),
                    ),
                ],
                finish_reason="tool_calls",
                prompt_tokens=620,
                completion_tokens=44,
                cached_tokens=470,
            )

        if self._turn == 4:
            return NormalizedResponse(
                content="Thought: Calculate 1-year reserved monthly cost (730 hrs * rate * 0.68) for L4 and A10G.",
                tool_calls=[
                    NormalizedToolCall(
                        id="call_mock_4a",
                        name="calculate",
                        arguments=json.dumps({"expression": "0.805 * 730 * 0.68"}),
                    ),
                    NormalizedToolCall(
                        id="call_mock_4b",
                        name="calculate",
                        arguments=json.dumps({"expression": "1.006 * 730 * 0.68"}),
                    ),
                ],
                finish_reason="tool_calls",
                prompt_tokens=810,
                completion_tokens=46,
                cached_tokens=600,
            )

        return NormalizedResponse(
            content=(
                "Based on Runbook RB-101 (730 hours/month with a 32% 1-year reserved discount):\n"
                "- **NVIDIA L4 (`g6.xlarge`, 24 GB VRAM)**: $0.805/hr on-demand -> **$399.60/month** reserved.\n"
                "- **NVIDIA A10G (`g5.xlarge`, 24 GB VRAM)**: $1.006/hr on-demand -> **$499.38/month** reserved.\n\n"
                "**Recommendation:** Choose **L4** for cost-efficient quantized inference, saving **$99.78/month** "
                "(~20%) per instance while keeping 24 GB VRAM."
            ),
            tool_calls=[],
            finish_reason="stop",
            prompt_tokens=940,
            completion_tokens=108,
            cached_tokens=790,
        )


class OpenAICompatBackend:
    """Live backend supporting OpenAI, Gemini OpenAI-compat, and local Ollama."""

    def __init__(self, provider: Literal["openai", "gemini", "ollama"], model: str | None = None) -> None:
        try:
            from dotenv import load_dotenv
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Live API mode requires `openai` and `python-dotenv`. "
                "Install dependencies via `pip install -r requirements.txt` or run with `--mock`."
            ) from exc

        load_dotenv()

        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError("OPENAI_API_KEY is not set.")
            self.client = OpenAI(api_key=api_key)
            self.model = model or "gpt-4o-mini"
        elif provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY is not set.")
            self.client = OpenAI(api_key=api_key, base_url=GEMINI_OPENAI_BASE_URL)
            self.model = model or "gemini-2.5-flash"
        elif provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            if not base_url.endswith("/v1"):
                base_url = base_url.rstrip("/") + "/v1"
            self.client = OpenAI(api_key="ollama", base_url=base_url)
            self.model = model or "qwen2.5:7b"
        else:
            raise ValueError(f"Unsupported live provider: {provider}")

    def create_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> NormalizedResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
        }
        if tools and tool_choice != "none":
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        elif tools and tool_choice == "none":
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "none"

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message

        tool_calls = [
            NormalizedToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
            for tc in (msg.tool_calls or [])
        ]

        usage = resp.usage
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "prompt_tokens_details", None)
        cached_tokens = getattr(details, "cached_tokens", 0) or 0 if details else 0

        return NormalizedResponse(
            content=msg.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )


# ---------------------------------------------------------------------------
# 6. ReAct Agent Runner
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise Cloud Infrastructure Engineering Agent.\n"
    "Always verify pricing and billing formulas using your tools before answering.\n"
    "If a tool returns an error payload, read the error message and self-correct."
)


@dataclass
class AgentRunResult:
    final_answer: str
    stop_reason: str
    budget: TokenBudgetTracker
    elapsed_ms: float
    trace: list[dict[str, Any]] = field(default_factory=list)


def run_react_agent(
    user_prompt: str,
    backend: LLMBackend,
    registry: ToolRegistry,
    max_steps: int = 8,
    max_total_tokens: int = 20_000,
    verbose: bool = True,
) -> AgentRunResult:
    """Execute a bounded ReAct loop with tool dispatch, error feedback, and loop detection."""
    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    tool_schemas = registry.openai_schemas()
    budget = TokenBudgetTracker(
        model=backend.model, max_steps=max_steps, max_total_tokens=max_total_tokens
    )
    loop_detector = LoopDetector(max_repeats=2)
    trace: list[dict[str, Any]] = []
    stop_reason = "natural_stop"
    final_answer = ""

    while True:
        exhausted = budget.exhausted_reason()
        if exhausted is not None:
            stop_reason = f"budget_exhausted:{exhausted}"
            if verbose:
                print(f"[Guardrail] {exhausted}. Requesting final synthesis (tool_choice='none')...")
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Execution budget reached ({exhausted}). "
                        "Do NOT call tools; summarize verified findings and note any gaps."
                    ),
                }
            )
            final_resp = backend.create_turn(messages, tool_schemas, tool_choice="none")
            budget.record_usage(
                final_resp.prompt_tokens, final_resp.completion_tokens, final_resp.cached_tokens
            )
            final_answer = final_resp.content or "(No summary returned.)"
            break

        resp = backend.create_turn(messages, tool_schemas, tool_choice="auto")
        budget.record_usage(resp.prompt_tokens, resp.completion_tokens, resp.cached_tokens)

        step_num = budget.steps_executed
        if verbose:
            print(
                f"\n--- Step {step_num} | finish={resp.finish_reason} "
                f"| tokens=+{resp.prompt_tokens}/{resp.completion_tokens} "
                f"(cached={resp.cached_tokens}) ---"
            )
            if resp.content:
                print(f"Assistant: {resp.content}")

        if not resp.tool_calls:
            final_answer = resp.content or ""
            trace.append({"step": step_num, "type": "final_answer", "content": final_answer})
            break

        # Append assistant message preserving exact tool_calls wire structure.
        messages.append(
            {
                "role": "assistant",
                "content": resp.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in resp.tool_calls
                ],
            }
        )

        loop_triggered = False
        for tc in resp.tool_calls:
            if loop_detector.record_and_check(tc.name, tc.arguments):
                loop_triggered = True
                obs = json.dumps(
                    {
                        "ok": False,
                        "error_type": "LoopDetectedError",
                        "message": f"Repeated identical call to '{tc.name}' detected.",
                        "hint": "Stop repeating this action and either try a different approach or finalize.",
                    }
                )
                ok = False
            else:
                ok, obs = registry.dispatch(tc.name, tc.arguments)

            if verbose:
                status = "OK" if ok else "ERR"
                print(f"  Tool[{status}] {tc.name}({tc.arguments}) -> {obs}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": obs,
                }
            )
            trace.append(
                {
                    "step": step_num,
                    "type": "tool_call",
                    "tool": tc.name,
                    "args": tc.arguments,
                    "ok": ok,
                    "observation": obs,
                }
            )

        if loop_triggered:
            stop_reason = "loop_detected"
            messages.append(
                {
                    "role": "user",
                    "content": "Loop detected. Provide your best final answer now without calling tools.",
                }
            )
            synth = backend.create_turn(messages, tool_schemas, tool_choice="none")
            budget.record_usage(synth.prompt_tokens, synth.completion_tokens, synth.cached_tokens)
            final_answer = synth.content or ""
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AgentRunResult(
        final_answer=final_answer,
        stop_reason=stop_reason,
        budget=budget,
        elapsed_ms=elapsed_ms,
        trace=trace,
    )


# ---------------------------------------------------------------------------
# 7. Offline Self-Tests
# ---------------------------------------------------------------------------


class _LoopingMockBackend:
    """Test helper backend that emits the exact same tool call forever."""

    model = "mock-looper"

    def create_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> NormalizedResponse:
        if tool_choice == "none":
            return NormalizedResponse(
                content="Stopped after loop detection.",
                tool_calls=[],
                finish_reason="stop",
                prompt_tokens=100,
                completion_tokens=10,
            )
        return NormalizedResponse(
            content=None,
            tool_calls=[
                NormalizedToolCall(
                    id="call_loop",
                    name="calculate",
                    arguments='{"expression": "1 + 1"}',
                )
            ],
            finish_reason="tool_calls",
            prompt_tokens=100,
            completion_tokens=15,
        )


def run_self_tests() -> None:
    """Verify AST safety, error feedback, loop detection, budget limits, and mock run."""
    registry = build_default_registry()

    # 1. Safe AST math blocks arbitrary code execution
    assert safe_eval_math("0.805 * 730 * 0.68") == 0.805 * 730 * 0.68
    try:
        safe_eval_math("__import__('os').system('echo pwned')")
        raise AssertionError("Unsafe expression should have raised ValueError")
    except ValueError:
        pass

    # 2. Error feedback on malformed JSON & missing key never crashes
    ok_json, obs_json = registry.dispatch("calculate", "{bad json")
    assert not ok_json and "JSONDecodeError" in obs_json
    ok_key, obs_key = registry.dispatch("lookup_gpu_pricing", '{"gpu_model": "v100"}')
    assert not ok_key and "KeyError" in obs_key

    # 3. Full offline mock run exercises error recovery + parallel tools + synthesis
    res = run_react_agent(
        user_prompt="Compare 1-year reserved monthly cost of L4 vs A10G.",
        backend=MockReActBackend(),
        registry=registry,
        verbose=False,
    )
    assert res.stop_reason == "natural_stop"
    assert res.budget.steps_executed == 5
    assert any(not item["ok"] for item in res.trace if item["type"] == "tool_call")
    assert "$399.6" in res.final_answer

    # 4. Loop detector halts runaway repetition cleanly
    loop_res = run_react_agent(
        user_prompt="Loop test",
        backend=_LoopingMockBackend(),
        registry=registry,
        max_steps=10,
        verbose=False,
    )
    assert loop_res.stop_reason == "loop_detected"
    assert loop_res.budget.steps_executed == 4  # 3 repeating calls + 1 synthesis turn

    # 5. Token budget ceiling stops agent gracefully
    budget_res = run_react_agent(
        user_prompt="Budget test",
        backend=MockReActBackend(),
        registry=registry,
        max_steps=2,
        verbose=False,
    )
    assert budget_res.stop_reason.startswith("budget_exhausted:")
    assert "Guardrail" in budget_res.final_answer

    print("ALL 5 SELF-TESTS PASSED: AST safety, error feedback, mock ReAct, loop detector, budget ceiling.")


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Module 06 Lab 1: ReAct Tool-Calling Agent")
    parser.add_argument(
        "--provider",
        choices=["mock", "openai", "gemini", "ollama"],
        default="mock",
        help="LLM backend provider (default: mock)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Shortcut for --provider mock (runs offline without API keys)",
    )
    parser.add_argument("--model", default=None, help="Override default model for provider")
    parser.add_argument(
        "--prompt",
        default="Compare the 1-year reserved monthly cost of an NVIDIA L4 vs A10G GPU and recommend one.",
        help="User task prompt",
    )
    parser.add_argument("--max-steps", type=int, default=8, help="Hard ceiling on agent steps")
    parser.add_argument("--max-tokens", type=int, default=20_000, help="Hard ceiling on total tokens")
    parser.add_argument("--test", action="store_true", help="Run built-in offline self-tests")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return 0

    provider: ProviderName = "mock" if args.mock else args.provider
    backend: LLMBackend
    if provider == "mock":
        backend = MockReActBackend(model=args.model or "mock-react-v1")
    else:
        backend = OpenAICompatBackend(provider=provider, model=args.model)

    registry = build_default_registry()
    print(f"=== Running ReAct Agent (provider={provider}, model={backend.model}) ===")
    print(f"Goal: {args.prompt}")

    result = run_react_agent(
        user_prompt=args.prompt,
        backend=backend,
        registry=registry,
        max_steps=args.max_steps,
        max_total_tokens=args.max_tokens,
        verbose=True,
    )

    print("\n=== Final Output ===")
    print(result.final_answer)
    print(
        f"\n[Audit] stop_reason={result.stop_reason} | steps={result.budget.steps_executed} "
        f"| total_tokens={result.budget.total_tokens} (cached={result.budget.cached_tokens}) "
        f"| est_cost=${result.budget.estimated_cost_usd:.6f} | elapsed={result.elapsed_ms:.1f}ms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
