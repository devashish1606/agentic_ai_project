"""Module 14 - Example 02: Hosted OpenAI Tools vs Client-Side ComputerTool.

Demonstrates:
1. WebSearchTool (server-side live search inside OpenAI Responses API).
2. FileSearchTool (server-side RAG over OpenAI Vector Stores via vector_store_ids).
3. CodeInterpreterTool (server-side ephemeral Python sandbox execution).
4. ComputerTool (client-side GUI/browser automation loop with on_safety_check).

Usage:
    python3 02_hosted_tools.py --dry-run
    OPENAI_API_KEY=sk-... python3 02_hosted_tools.py
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import sys
from dataclasses import dataclass
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from agents import (
        Agent,
        CodeInterpreterTool,
        ComputerTool,
        FileSearchTool,
        Runner,
        WebSearchTool,
    )

    AGENTS_AVAILABLE = True
except ImportError:
    AGENTS_AVAILABLE = False
    Agent = Any  # type: ignore[misc, assignment]
    Runner = Any  # type: ignore[misc, assignment]


# 1x1 transparent PNG placeholder for dry-run ComputerTool demonstration
_TINY_PNG_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00"
    b"\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")


@dataclass
class SandboxedBrowserComputer:
    """Minimal AsyncComputer-compatible adapter representing an isolated browser VM.

    In production, back these methods with Playwright inside a hardened,
    network-egress-filtered Docker/Firecracker container—never your host OS desktop.
    """

    current_url: str = "https://docs.internal.example/status"

    @property
    def environment(self) -> str:
        return "browser"

    @property
    def dimensions(self) -> tuple[int, int]:
        return (1024, 768)

    async def screenshot(self) -> str:
        return _TINY_PNG_B64

    async def click(self, x: int, y: int, button: str = "left") -> None:
        print(f"  [SandboxBrowser] click(x={x}, y={y}, button={button})")

    async def double_click(self, x: int, y: int) -> None:
        print(f"  [SandboxBrowser] double_click(x={x}, y={y})")

    async def scroll(self, x: int, y: int, scroll_x: int, scroll_y: int) -> None:
        print(f"  [SandboxBrowser] scroll(x={x}, y={y}, dx={scroll_x}, dy={scroll_y})")

    async def type(self, text: str) -> None:
        print(f"  [SandboxBrowser] type({text!r})")

    async def wait(self) -> None:
        await asyncio.sleep(0.05)

    async def keypress(self, keys: list[str]) -> None:
        print(f"  [SandboxBrowser] keypress({keys})")

    async def move(self, x: int, y: int) -> None:
        print(f"  [SandboxBrowser] move(x={x}, y={y})")

    async def drag(self, path: list[tuple[int, int]]) -> None:
        print(f"  [SandboxBrowser] drag({path})")


def computer_safety_gate(data: Any) -> bool:
    """Client-side safety check hook for ComputerTool pending_safety_checks.

    Returns True ONLY if the safety check is safe to auto-acknowledge;
    returns False to block sensitive actions (e.g., payments, auth forms).
    """
    message = str(getattr(data, "message", data)).lower()
    blocked_keywords = ("password", "checkout", "credit card", "wire transfer", "delete account")
    for kw in blocked_keywords:
        if kw in message:
            print(f"  [SAFETY GATE BLOCKED] Sensitive action detected: {message!r}")
            return False
    print(f"  [SAFETY GATE APPROVED] Non-sensitive UI check: {message!r}")
    return True


def build_research_agent(vector_store_id: str | None = None) -> Any:
    """Build an agent combining server-side Hosted Tools (Responses API)."""
    if not AGENTS_AVAILABLE:
        raise RuntimeError("openai-agents is not installed.")

    tools: list[Any] = [
        WebSearchTool(search_context_size="low"),
        CodeInterpreterTool(
            tool_config={
                "type": "code_interpreter",
                "container": {"type": "auto"},
            }
        ),
    ]
    if vector_store_id:
        tools.append(
            FileSearchTool(
                vector_store_ids=[vector_store_id],
                max_num_results=5,
                include_search_results=True,
            )
        )

    return Agent(
        name="HostedToolsAnalyst",
        instructions=(
            "Use WebSearchTool for live facts, FileSearchTool for internal docs "
            "(when configured), and CodeInterpreterTool to verify quantitative math."
        ),
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        tools=tools,
    )


def build_computer_use_agent() -> Any:
    """Build an agent equipped with client-side ComputerTool + safety callback."""
    if not AGENTS_AVAILABLE:
        raise RuntimeError("openai-agents is not installed.")
    sandbox = SandboxedBrowserComputer()
    return Agent(
        name="BrowserQAAgent",
        instructions="Inspect the sandboxed web dashboard and summarize visible status.",
        model=os.getenv("OPENAI_CUA_MODEL", "computer-use-preview"),
        tools=[
            ComputerTool(
                computer=sandbox,
                on_safety_check=computer_safety_gate,
            )
        ],
    )


def run_dry_run() -> None:
    """Inspect hosted vs client-side tool topology and test the ComputerTool safety hook."""
    print("=" * 72)
    print("DRY-RUN MODE: Hosted Tools vs Client-Side ComputerTool")
    print("=" * 72)
    vector_store_id = os.getenv("OPENAI_VECTOR_STORE_ID") or "vs_demo_placeholder"

    matrix = [
        ("WebSearchTool", "OpenAI Server-Side", "Live web index; ~0.8-2.5s; search_context_size controls token cost"),
        ("FileSearchTool", "OpenAI Server-Side", f"Managed Vector Store ({vector_store_id}); native citations"),
        ("CodeInterpreterTool", "OpenAI Server-Side", "Ephemeral Python sandbox; ~1-3s cold start"),
        ("ComputerTool", "Client-Side Callback", "Local/VM Computer adapter; screenshot vision tokens per turn"),
    ]
    for name, exec_loc, notes in matrix:
        print(f"- {name:<20} | {exec_loc:<20} | {notes}")

    if AGENTS_AVAILABLE:
        analyst = build_research_agent(vector_store_id=vector_store_id)
        print(f"\nBuilt SDK Agent {analyst.name!r} with {len(analyst.tools)} hosted tools.")

    print("\nTesting ComputerTool safety hook:")
    computer_safety_gate("Verify navigation to public status page")
    computer_safety_gate("Confirm checkout and credit card submission")


async def run_live() -> None:
    """Run live Hosted Tools example using WebSearchTool + CodeInterpreterTool."""
    vector_store_id = os.getenv("OPENAI_VECTOR_STORE_ID")
    agent = build_research_agent(vector_store_id=vector_store_id)
    result = await Runner.run(
        agent,
        "Compute the compound annual growth rate (CAGR) from 120 to 245 over 3 years using Python.",
    )
    print(result.final_output)


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI Agents SDK Hosted Tools demo.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect tool configs without API calls.")
    args = parser.parse_args()

    if args.dry_run or not AGENTS_AVAILABLE or not os.getenv("OPENAI_API_KEY"):
        if not args.dry_run:
            print(
                "[INFO] Running --dry-run (requires 'openai-agents' and OPENAI_API_KEY for live run).",
                file=sys.stderr,
            )
        run_dry_run()
        return 0

    asyncio.run(run_live())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
