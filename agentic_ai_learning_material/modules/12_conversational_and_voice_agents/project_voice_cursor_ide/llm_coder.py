"""Streaming LLM code planner and sentence-boundary chunker for low-latency voice output.

Key latency optimization:
In a Voice IDE, if the LLM emits raw JSON first, TTS cannot speak until the entire
diff finishes generating. Instead, our voice-optimized prompt emits a concise
``[SPEAK]`` summary *first*—allowing ``StreamingSentenceChunker`` to flush speakable
clauses to TTS within milliseconds—followed by a structured ``[PLAN_JSON]`` block
applied safely by ``WorkspaceSandbox``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Iterator, Literal

ABBREVIATIONS = frozenset({"e.g.", "i.e.", "etc.", "vs.", "mr.", "ms.", "dr.", "v1.", "v2.", "fig."})


@dataclass(frozen=True)
class CodeEditPlan:
    """Structured action produced by the Voice IDE planner."""

    action: Literal["edit", "search", "explain", "undo"]
    target_file: str
    old_snippet: str
    new_snippet: str
    spoken_summary: str
    search_query: str = ""


@dataclass(frozen=True)
class StreamEvent:
    """Incremental event emitted during LLM streaming."""

    kind: Literal["ttft", "sentence", "plan", "cancelled"]
    payload: str | float | CodeEditPlan


class StreamingSentenceChunker:
    """Accumulates LLM token deltas and flushes speakable clauses/sentences early.

    Protects against false splits on decimals (``3.14``), filenames (``calculator.py``),
    module paths (``os.path``), and common abbreviations (``e.g.``).
    """

    def __init__(self, min_first_clause_chars: int = 28, min_sentence_chars: int = 18) -> None:
        self.min_first_clause_chars = min_first_clause_chars
        self.min_sentence_chars = min_sentence_chars
        self._buffer = ""
        self._emitted_first_chunk = False

    def push(self, delta: str) -> list[str]:
        """Append a streaming token delta and return any ready-to-speak sentences."""
        if not delta:
            return []
        self._buffer += delta
        ready: list[str] = []

        while True:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            chunk = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip()
            if chunk:
                ready.append(chunk)
                self._emitted_first_chunk = True
        return ready

    def flush(self) -> list[str]:
        """Flush any remaining buffered text at stream end."""
        tail = self._buffer.strip()
        self._buffer = ""
        return [tail] if tail else []

    def reset(self) -> None:
        """Clear buffered state (used on barge-in cancellation)."""
        self._buffer = ""
        self._emitted_first_chunk = False

    def _find_split_index(self) -> int | None:
        buf = self._buffer
        n = len(buf)
        if n < 4:
            return None

        # 1. Hard sentence terminators (. ! ? \n) followed by whitespace
        for i, ch in enumerate(buf):
            if ch == "\n" and i >= self.min_sentence_chars:
                return i + 1
            if ch in ".!?" and i + 1 < n and buf[i + 1].isspace():
                if self._is_false_period(buf, i):
                    continue
                if i + 1 >= self.min_sentence_chars or self._emitted_first_chunk:
                    return i + 1

        # 2. Fast first-clause split on comma/colon/semicolon to minimize TTFA
        if not self._emitted_first_chunk and n >= self.min_first_clause_chars:
            for i, ch in enumerate(buf):
                if i >= self.min_first_clause_chars and ch in ",;:" and i + 1 < n and buf[i + 1] == " ":
                    return i + 1

        return None

    @staticmethod
    def _is_false_period(buf: str, dot_idx: int) -> bool:
        """Return True if the period at dot_idx is inside a decimal, filename, or abbreviation."""
        if buf[dot_idx] != ".":
            return False

        # Ellipsis "..."
        if (dot_idx > 0 and buf[dot_idx - 1] == ".") or (dot_idx + 1 < len(buf) and buf[dot_idx + 1] == "."):
            return True

        # Decimal or version number like 3.14 or 1.2
        if (
            dot_idx > 0
            and dot_idx + 1 < len(buf)
            and buf[dot_idx - 1].isdigit()
            and buf[dot_idx + 1].isdigit()
        ):
            return True

        # Token before/around period (e.g. "calculator.py", "os.path", "e.g.")
        start = dot_idx
        while start > 0 and not buf[start - 1].isspace():
            start -= 1
        end = dot_idx + 1
        while end < len(buf) and not buf[end].isspace():
            end += 1
        token = buf[start:end].lower().rstrip(",;:")

        if token in ABBREVIATIONS:
            return True
        if re.match(r"^[a-z0-9_/-]+\.[a-z0-9_]+$", token):
            return True
        return False


VOICE_SYSTEM_PROMPT = """You are a senior Voice-Driven AI Coding Assistant inside a Voice Cursor IDE.
Your spoken text goes directly to a Text-to-Speech synthesizer, so keep spoken words natural, concise, and free of raw punctuation/markdown like backticks, curly braces, or asterisks.

Always format your response in EXACTLY two sections in this order:
[SPEAK]
Write 1-3 short, natural spoken sentences explaining what you are changing or answering. Spell code references naturally (for example, "calculator dot p y" or "the divide function").
[PLAN_JSON]
{
  "action": "edit" | "search" | "explain" | "undo",
  "target_file": "relative/path.py",
  "old_snippet": "exact existing snippet from the file (empty if not editing)",
  "new_snippet": "exact replacement snippet (empty if not editing)",
  "search_query": "optional search keyword if action is search",
  "spoken_summary": "concise confirmation sentence"
}
"""


class VoiceCodePlanner:
    """Streams spoken guidance sentences immediately while building a structured code edit plan."""

    def __init__(
        self,
        mode: Literal["mock", "openai"] = "mock",
        model: str | None = None,
    ) -> None:
        self.mode = mode
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def stream_plan(
        self,
        user_command: str,
        workspace_context: str,
        cancel_event: threading.Event | None = None,
        mock_token_delay_s: float = 0.004,
    ) -> Iterator[StreamEvent]:
        """Yield incremental TTFT, speakable sentences, and final CodeEditPlan."""
        if self.mode == "mock":
            raw_tokens = self._build_mock_token_stream(user_command, workspace_context)
        else:
            raw_tokens = self._stream_openai_tokens(user_command, workspace_context)

        t0 = time.perf_counter()
        first_token_seen = False
        full_text_parts: list[str] = []
        speak_buffer = ""
        in_speak_section = False
        in_json_section = False
        chunker = StreamingSentenceChunker()

        for delta in raw_tokens:
            if cancel_event and cancel_event.is_set():
                chunker.reset()
                yield StreamEvent(kind="cancelled", payload="LLM stream cancelled due to user barge-in.")
                return

            if not first_token_seen:
                first_token_seen = True
                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                yield StreamEvent(kind="ttft", payload=ttft_ms)

            if self.mode == "mock" and mock_token_delay_s > 0:
                time.sleep(mock_token_delay_s)

            full_text_parts.append(delta)
            combined = "".join(full_text_parts)

            # Route only the [SPEAK] section to the sentence chunker for TTS
            if not in_json_section:
                if "[PLAN_JSON]" in combined:
                    in_json_section = True
                    speak_end = combined.index("[PLAN_JSON]")
                    speak_start = combined.index("[SPEAK]") + len("[SPEAK]") if "[SPEAK]" in combined else 0
                    final_speak = combined[speak_start:speak_end]
                    remaining = final_speak[len(speak_buffer) :]
                    speak_buffer = final_speak
                    for sentence in chunker.push(remaining) + chunker.flush():
                        yield StreamEvent(kind="sentence", payload=sentence)
                elif "[SPEAK]" in combined:
                    in_speak_section = True
                    speak_start = combined.index("[SPEAK]") + len("[SPEAK]")
                    current_speak = combined[speak_start:]
                    # Hold back partial "[PLAN_JSON]" prefix so tag characters never leak to TTS
                    safe_end = self._safe_speak_end(current_speak)
                    new_delta = current_speak[:safe_end][len(speak_buffer) :]
                    if new_delta:
                        speak_buffer += new_delta
                        for sentence in chunker.push(new_delta):
                            yield StreamEvent(kind="sentence", payload=sentence)
                elif not in_speak_section and len(combined) > 32 and "[" not in combined:
                    # Fallback if a live model omitted [SPEAK] header
                    for sentence in chunker.push(delta):
                        yield StreamEvent(kind="sentence", payload=sentence)

        if not in_json_section:
            for sentence in chunker.flush():
                yield StreamEvent(kind="sentence", payload=sentence)

        full_output = "".join(full_text_parts)
        plan = self._parse_plan(full_output, user_command)
        yield StreamEvent(kind="plan", payload=plan)

    @staticmethod
    def _safe_speak_end(speak_text: str) -> int:
        """Trim trailing '[' prefix that might be the start of '[PLAN_JSON]'."""
        bracket_pos = speak_text.rfind("[")
        if bracket_pos != -1 and "[PLAN_JSON]".startswith(speak_text[bracket_pos:]):
            return bracket_pos
        return len(speak_text)

    def _stream_openai_tokens(self, user_command: str, workspace_context: str) -> Iterator[str]:
        """Stream token deltas from OpenAI Chat Completions API."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install 'openai' package to use live OpenAI completions.") from exc

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for live OpenAI completions.")

        client = OpenAI(api_key=api_key)
        stream = client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            stream=True,
            messages=[
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Spoken developer command: {user_command}\n\n"
                        f"Current workspace files:\n{workspace_context}"
                    ),
                },
            ],
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def _build_mock_token_stream(self, user_command: str, workspace_context: str) -> Iterator[str]:
        """Generate realistic token-by-token stream for offline demos and self-tests."""
        cmd = user_command.lower()
        if "undo" in cmd or "rollback" in cmd or "revert" in cmd:
            plan = {
                "action": "undo",
                "target_file": "",
                "old_snippet": "",
                "new_snippet": "",
                "search_query": "",
                "spoken_summary": "Rolling back your most recent code edit now.",
            }
            speak = (
                "Got it, rolling back your most recent edit now. "
                "I will restore the previous version on disk."
            )
        elif "health" in cmd or "route" in cmd or "endpoint" in cmd:
            plan = {
                "action": "edit",
                "target_file": "routes.py",
                "old_snippet": 'def get_status() -> dict[str, str]:\n    return {"status": "ok"}',
                "new_snippet": (
                    'def get_status() -> dict[str, str]:\n'
                    '    return {"status": "ok"}\n\n\n'
                    'def health_check() -> dict[str, str]:\n'
                    '    """Return service liveness state for load balancers."""\n'
                    '    return {"healthy": "true", "service": "voice-ide"}'
                ),
                "search_query": "",
                "spoken_summary": "Added a health check handler to routes dot p y.",
            }
            speak = (
                "Sure, I am adding a health check handler inside routes.py. "
                "It returns a simple liveness dictionary for load balancers. "
                "Previewing the diff and applying safely."
            )
        elif "search" in cmd or "find" in cmd or "where" in cmd:
            query = "divide" if "divide" in cmd else "status"
            plan = {
                "action": "search",
                "target_file": "",
                "old_snippet": "",
                "new_snippet": "",
                "search_query": query,
                "spoken_summary": f"Searched the workspace for {query}.",
            }
            speak = (
                f"Searching your workspace for {query}. "
                "I will read out the matching file and line number in a moment."
            )
        elif "zero" in cmd or "divide" in cmd or "guard" in cmd or "calculator" in cmd:
            plan = {
                "action": "edit",
                "target_file": "calculator.py",
                "old_snippet": "def divide(a: float, b: float) -> float:\n    return a / b",
                "new_snippet": (
                    "def divide(a: float, b: float) -> float:\n"
                    '    """Divide a by b, raising ValueError on zero divisor."""\n'
                    "    if b == 0:\n"
                    '        raise ValueError("Cannot divide by zero.")\n'
                    "    return a / b"
                ),
                "search_query": "",
                "spoken_summary": "Added zero-division validation to divide in calculator dot p y.",
            }
            speak = (
                "On it, I found the divide function in calculator.py. "
                "I am adding a zero-divisor check that raises a ValueError instead of crashing. "
                "Applying the patch now."
            )
        else:
            plan = {
                "action": "explain",
                "target_file": "calculator.py",
                "old_snippet": "",
                "new_snippet": "",
                "search_query": "",
                "spoken_summary": "Explained the workspace structure.",
            }
            speak = (
                "Your workspace currently has calculator.py and routes.py. "
                "Ask me to guard division by zero, add a health route, or undo an edit."
            )

        synthetic_response = f"[SPEAK]\n{speak}\n[PLAN_JSON]\n{json.dumps(plan, indent=2)}"
        # Emit realistic 4-character subword-like chunks
        step = 4
        for idx in range(0, len(synthetic_response), step):
            yield synthetic_response[idx : idx + step]

    @staticmethod
    def _parse_plan(raw_output: str, fallback_command: str) -> CodeEditPlan:
        """Extract [PLAN_JSON] cleanly even if surrounded by markdown fences."""
        json_text = ""
        if "[PLAN_JSON]" in raw_output:
            json_text = raw_output.split("[PLAN_JSON]", 1)[1].strip()
        else:
            match = re.search(r"\{.*\}", raw_output, re.DOTALL)
            json_text = match.group(0) if match else ""

        json_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", json_text.strip(), flags=re.MULTILINE)
        try:
            data = json.loads(json_text)
        except json.JSONDecodeError:
            return CodeEditPlan(
                action="explain",
                target_file="",
                old_snippet="",
                new_snippet="",
                spoken_summary=f"Could not parse structured edit for: {fallback_command}",
            )

        action = data.get("action", "explain")
        if action not in {"edit", "search", "explain", "undo"}:
            action = "explain"

        return CodeEditPlan(
            action=action,
            target_file=str(data.get("target_file", "")),
            old_snippet=str(data.get("old_snippet", "")),
            new_snippet=str(data.get("new_snippet", "")),
            spoken_summary=str(data.get("spoken_summary", "Done.")),
            search_query=str(data.get("search_query", "")),
        )
