"""Async MCP Client connecting to server.py over stdio transport.

Demonstrates:
1. Spawning an MCP Server subprocess via StdioServerParameters + stdio_client.
2. Performing the mandatory initialize -> notifications/initialized handshake via ClientSession.
3. Discovering Tools, Resources, Resource Templates, and Prompts.
4. Reading a resource ('workspace://summary'), calling a tool ('compute_code_metrics'),
   and rendering a user prompt ('architecture_review_prompt').
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError as exc:  # pragma: no cover
    ClientSession = None  # type: ignore[assignment]
    StdioServerParameters = None  # type: ignore[assignment]
    stdio_client = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _print_section(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


async def run_client(workspace_root: Path, target_file: str) -> None:
    """Connect to server.py over stdio and exercise all MCP primitives."""
    if ClientSession is None or StdioServerParameters is None or stdio_client is None:
        raise RuntimeError(
            f"The 'mcp' package is not installed ({_IMPORT_ERROR}).\n"
            "Install it with:\n"
            "  pip install 'mcp>=1.3.0'\n"
            "Or run the zero-dependency JSON-RPC 2.0 simulator:\n"
            "  python3 jsonrpc_inspector.py"
        )

    server_script = Path(__file__).resolve().with_name("server.py")
    child_env = os.environ.copy()
    child_env["MCP_WORKSPACE_ROOT"] = str(workspace_root.resolve())

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
        env=child_env,
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 1. Protocol Handshake (initialize + notifications/initialized)
            init_result = await session.initialize()
            _print_section("1. Handshake Complete")
            print(f"Server Name   : {init_result.serverInfo.name}")
            print(f"Server Version: {init_result.serverInfo.version}")
            print(f"Protocol      : {init_result.protocolVersion}")

            # 2. Discover Tools (model-controlled primitives)
            _print_section("2. Tools (tools/list)")
            tools_resp = await session.list_tools()
            for tool in tools_resp.tools:
                print(f"- {tool.name}: {tool.description.splitlines()[0]}")

            # 3. Discover Resources (application-controlled primitives)
            _print_section("3. Resources (resources/list)")
            resources_resp = await session.list_resources()
            for res in resources_resp.resources:
                print(f"- {res.uri} ({res.mimeType})")

            # 4. Discover Prompts (user-controlled primitives)
            _print_section("4. Prompts (prompts/list)")
            prompts_resp = await session.list_prompts()
            for prompt in prompts_resp.prompts:
                print(f"- {prompt.name}: {prompt.description}")

            # 5. Read a Resource (resources/read)
            _print_section("5. Reading Resource: workspace://summary")
            summary_res = await session.read_resource("workspace://summary")
            for item in summary_res.contents:
                print(getattr(item, "text", "<binary blob>"))

            # 6. Invoke a Tool (tools/call)
            _print_section(f"6. Calling Tool: compute_code_metrics('{target_file}')")
            metrics_result = await session.call_tool(
                "compute_code_metrics",
                arguments={"relative_path": target_file},
            )
            for block in metrics_result.content:
                print(getattr(block, "text", str(block)))

            # 7. Render a Prompt (prompts/get)
            _print_section("7. Rendering Prompt: architecture_review_prompt")
            prompt_result = await session.get_prompt(
                "architecture_review_prompt",
                arguments={"component_name": target_file, "focus": "path traversal & stdio hygiene"},
            )
            for msg in prompt_result.messages:
                text = getattr(msg.content, "text", str(msg.content))
                print(f"[{msg.role}] {text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async MCP stdio client for WorkspaceOpsServer.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Workspace root passed to MCP_WORKSPACE_ROOT (default: this project directory).",
    )
    parser.add_argument(
        "--file",
        default="server.py",
        help="Relative Python filename to inspect with compute_code_metrics (default: server.py).",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Verify whether the 'mcp' package is importable without spawning the server.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.check_env:
        if ClientSession is None:
            print(f"[MISSING] mcp SDK not installed: {_IMPORT_ERROR}")
            return 1
        print("[OK] mcp SDK is installed and ready for stdio_client execution.")
        return 0

    try:
        asyncio.run(run_client(args.workspace, args.file))
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
