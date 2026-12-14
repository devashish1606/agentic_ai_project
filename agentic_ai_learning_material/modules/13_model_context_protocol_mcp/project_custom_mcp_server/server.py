"""Custom Workspace Operations MCP Server built with FastMCP.

Exposes:
- Tools (model-controlled):
    * inspect_workspace_file
    * search_workspace_text
    * compute_code_metrics
    * draft_adr_note
- Resources (application-controlled):
    * workspace://summary
    * workspace://manifest
    * workspace://file/{relative_path}
- Prompts (user-controlled):
    * architecture_review_prompt
    * incident_postmortem_prompt

Security invariants:
1. All logs go strictly to sys.stderr (never stdout, which carries JSON-RPC frames).
2. All filesystem operations are confined to MCP_WORKSPACE_ROOT via Path.resolve()
   and Path.is_relative_to() checks to prevent path traversal attacks.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# CRITICAL: In stdio MCP servers, stdout is exclusively reserved for JSON-RPC 2.0
# frames. Always direct logging to sys.stderr.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("workspace_ops_mcp")

try:
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
except ImportError as exc:  # pragma: no cover - surfaced clearly at runtime
    FastMCP = None  # type: ignore[assignment]
    ToolAnnotations = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


DEFAULT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path(os.getenv("MCP_WORKSPACE_ROOT", str(DEFAULT_ROOT))).resolve()
MAX_READ_BYTES = 64 * 1024  # 64 KB cap to protect LLM context budget


def _resolve_safe_path(relative_path: str) -> Path:
    """Resolve a relative path strictly inside WORKSPACE_ROOT.

    Raises:
        ValueError: If the path escapes WORKSPACE_ROOT or targets hidden/env files.
    """
    if not relative_path or relative_path.strip() == "":
        raise ValueError("relative_path must not be empty.")

    raw = Path(relative_path)
    if raw.is_absolute():
        raise ValueError("Absolute paths are forbidden; pass a relative path inside the workspace.")

    resolved = (WORKSPACE_ROOT / raw).resolve()
    if not resolved.is_relative_to(WORKSPACE_ROOT):
        raise ValueError(f"Path traversal blocked: '{relative_path}' escapes '{WORKSPACE_ROOT}'.")

    # Block common secret files even inside the workspace root
    if resolved.name == ".env" or resolved.name.startswith(".env.") or ".git" in resolved.parts:
        raise ValueError(f"Access to sensitive path '{relative_path}' is denied by policy.")

    return resolved


def _iter_workspace_files(limit: int = 100) -> list[Path]:
    """Enumerate safe workspace files up to a bounded limit."""
    files: list[Path] = []
    for path in sorted(WORKSPACE_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(WORKSPACE_ROOT).parts):
            continue
        files.append(path)
        if len(files) >= limit:
            break
    return files


def create_server() -> Any:
    """Instantiate and register all Tools, Resources, and Prompts on FastMCP."""
    if FastMCP is None:
        raise RuntimeError(
            f"The 'mcp' package is required to run server.py ({_IMPORT_ERROR}). "
            "Install it with: pip install 'mcp>=1.3.0' "
            "or run 'python3 jsonrpc_inspector.py' for the zero-dependency wire simulator."
        )

    mcp = FastMCP(
        name="WorkspaceOpsServer",
        instructions=(
            "Provides read-only workspace inspection, Python AST metrics, and "
            "ADR drafting strictly confined to the authorized workspace root."
        ),
    )

    # ------------------------------------------------------------------
    # TOOLS (Model-Controlled)
    # ------------------------------------------------------------------
    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    def inspect_workspace_file(relative_path: str, max_lines: int = 120) -> str:
        """Read a UTF-8 text file inside the workspace with a strict line & byte cap.

        Args:
            relative_path: Path relative to MCP_WORKSPACE_ROOT (e.g., 'server.py').
            max_lines: Maximum number of lines to return (1..500).
        """
        bounded_lines = max(1, min(max_lines, 500))
        target = _resolve_safe_path(relative_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {relative_path}")

        raw_bytes = target.read_bytes()[:MAX_READ_BYTES]
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        sliced = lines[:bounded_lines]
        header = f"# File: {relative_path} (showing {len(sliced)}/{len(lines)} lines)\n"
        return header + "\n".join(f"{idx + 1:>4}: {line}" for idx, line in enumerate(sliced))

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    def search_workspace_text(query: str, file_extension: str = ".py") -> list[dict[str, Any]]:
        """Case-insensitive substring search across workspace source files.

        Args:
            query: Search phrase (minimum 2 characters).
            file_extension: Optional suffix filter such as '.py' or '.md'. Pass '' for all files.
        """
        needle = query.strip().lower()
        if len(needle) < 2:
            raise ValueError("query must be at least 2 characters long.")

        matches: list[dict[str, Any]] = []
        for file_path in _iter_workspace_files():
            if file_extension and not file_path.name.endswith(file_extension):
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            rel = str(file_path.relative_to(WORKSPACE_ROOT))
            for line_no, line in enumerate(content.splitlines(), start=1):
                if needle in line.lower():
                    matches.append(
                        {
                            "file": rel,
                            "line": line_no,
                            "snippet": line.strip()[:160],
                        }
                    )
                    if len(matches) >= 50:
                        return matches
        return matches

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    def compute_code_metrics(relative_path: str) -> dict[str, Any]:
        """Parse a Python file using the AST and return structural metrics.

        Args:
            relative_path: Relative path to a '.py' file inside the workspace.
        """
        target = _resolve_safe_path(relative_path)
        if target.suffix != ".py":
            raise ValueError("compute_code_metrics only supports '.py' files.")
        if not target.exists():
            raise FileNotFoundError(f"File not found: {relative_path}")

        source = target.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=relative_path)

        functions = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        imports = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)))

        return {
            "file": relative_path,
            "total_lines": len(source.splitlines()),
            "blank_lines": sum(1 for line in source.splitlines() if not line.strip()),
            "import_statements": imports,
            "class_count": len(classes),
            "classes": classes,
            "function_count": len(functions),
            "functions": functions[:30],
        }

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    def draft_adr_note(title: str, context: str, decision: str, consequences: str) -> str:
        """Format a structured Architecture Decision Record (ADR) in Markdown without writing to disk.

        Args:
            title: Short ADR title (e.g., 'Adopt Streamable HTTP for Remote MCP').
            context: Problem statement and forces at play.
            decision: Chosen architectural option.
            consequences: Trade-offs, risks, and follow-up actions.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return (
            f"# ADR: {title.strip()}\n\n"
            f"- **Date:** {timestamp}\n"
            f"- **Status:** Proposed\n\n"
            f"## Context\n{context.strip()}\n\n"
            f"## Decision\n{decision.strip()}\n\n"
            f"## Consequences\n{consequences.strip()}\n"
        )

    # ------------------------------------------------------------------
    # RESOURCES (Application-Controlled)
    # ------------------------------------------------------------------
    @mcp.resource("workspace://summary", mime_type="text/markdown")
    def workspace_summary_resource() -> str:
        """High-level summary of the authorized workspace root and exposed files."""
        files = _iter_workspace_files()
        listing = "\n".join(f"- `{p.relative_to(WORKSPACE_ROOT)}` ({p.stat().st_size} bytes)" for p in files)
        return (
            f"# Workspace Summary\n\n"
            f"**Authorized Root:** `{WORKSPACE_ROOT}`\n"
            f"**Visible Files:** {len(files)}\n\n"
            f"## Files\n{listing}\n"
        )

    @mcp.resource("workspace://manifest", mime_type="application/json")
    def workspace_manifest_resource() -> str:
        """Machine-readable JSON manifest of workspace files and sizes."""
        files = _iter_workspace_files()
        payload = {
            "workspace_root": str(WORKSPACE_ROOT),
            "file_count": len(files),
            "files": [
                {
                    "path": str(p.relative_to(WORKSPACE_ROOT)),
                    "bytes": p.stat().st_size,
                    "extension": p.suffix,
                }
                for p in files
            ],
        }
        return json.dumps(payload, indent=2)

    @mcp.resource("workspace://file/{relative_path}", mime_type="text/plain")
    def workspace_file_template_resource(relative_path: str) -> str:
        """URI-template resource allowing hosts to attach any safe workspace file directly."""
        target = _resolve_safe_path(relative_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Resource not found: workspace://file/{relative_path}")
        return target.read_bytes()[:MAX_READ_BYTES].decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # PROMPTS (User-Controlled)
    # ------------------------------------------------------------------
    @mcp.prompt()
    def architecture_review_prompt(component_name: str, focus: str = "security") -> str:
        """Generate a structured architecture review prompt for an MCP or agent component."""
        return (
            f"Perform a rigorous production architecture review of `{component_name}`.\n"
            f"Primary lens: **{focus}**.\n\n"
            f"1. Read `workspace://summary` and inspect relevant Python modules.\n"
            f"2. Identify trust boundaries, path/input validation, and failure modes.\n"
            f"3. Recommend concrete, minimal-diff hardening changes ranked by severity."
        )

    @mcp.prompt()
    def incident_postmortem_prompt(service_name: str, severity: str = "SEV-2") -> str:
        """Generate a blameless incident postmortem template for an agent/MCP outage."""
        return (
            f"Draft a blameless {severity} postmortem for `{service_name}`.\n"
            f"Include: Timeline (UTC), Root Cause (5 Whys), Blast Radius, "
            f"Detection Gaps, and Preventive Action Items with owners."
        )

    return mcp


def main() -> None:
    """Entrypoint running the FastMCP server over stdio transport."""
    logger.info("Starting WorkspaceOpsServer (root=%s)", WORKSPACE_ROOT)
    server = create_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
