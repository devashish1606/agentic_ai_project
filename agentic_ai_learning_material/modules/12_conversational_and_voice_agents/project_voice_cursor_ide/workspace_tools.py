"""Sandboxed workspace file inspection, search, diff preview, and atomic edit tools.

Designed for voice-driven AI code editors where spoken commands must never escape
the project root or silently corrupt files via ambiguous text replacements.
"""

from __future__ import annotations

import difflib
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class FileMatch:
    """Represents a single line match returned by workspace code search."""

    rel_path: str
    line_number: int
    line_text: str


@dataclass(frozen=True)
class EditResult:
    """Outcome of applying (or dry-running) a proposed code edit."""

    success: bool
    rel_path: str
    diff: str
    message: str
    bytes_written: int = 0


@dataclass
class EditBackup:
    """In-memory snapshot allowing single-step spoken rollback ('undo last edit')."""

    rel_path: str
    previous_content: str


class SandboxSecurityError(ValueError):
    """Raised when a requested path escapes the configured workspace root."""


class WorkspaceSandbox:
    """Provides path-jailed read, search, diff, and atomic edit primitives."""

    IGNORED_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache"})

    def __init__(self, workspace_root: str | Path) -> None:
        self.root = Path(workspace_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._undo_stack: list[EditBackup] = []

    def resolve_safe_path(self, rel_path: str) -> Path:
        """Resolve a user/LLM-supplied relative path and ensure it stays inside root."""
        cleaned = rel_path.strip().lstrip("/")
        if not cleaned:
            raise SandboxSecurityError("Empty file path is not allowed.")

        candidate = (self.root / cleaned).resolve()
        if not candidate.is_relative_to(self.root):
            raise SandboxSecurityError(
                f"Path traversal blocked: '{rel_path}' resolves outside '{self.root}'."
            )
        return candidate

    def list_files(self, extensions: Iterable[str] | None = None) -> list[str]:
        """List relative file paths inside the workspace, excluding build/cache dirs."""
        ext_set = {e.lower() for e in extensions} if extensions else None
        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in self.IGNORED_DIRS)
            for fname in sorted(filenames):
                full_path = Path(dirpath) / fname
                if ext_set and full_path.suffix.lower() not in ext_set:
                    continue
                results.append(str(full_path.relative_to(self.root)))
        return results

    def read_file(self, rel_path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read a sandboxed file with optional 1-indexed inclusive line range."""
        target = self.resolve_safe_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in workspace: '{rel_path}'")

        lines = target.read_text(encoding="utf-8").splitlines()
        start_idx = max(0, start_line - 1)
        end_idx = len(lines) if end_line is None else min(len(lines), end_line)
        numbered = [
            f"{idx + 1:>4}: {line}" for idx, line in enumerate(lines[start_idx:end_idx], start=start_idx)
        ]
        return "\n".join(numbered)

    def read_raw(self, rel_path: str) -> str:
        """Return raw UTF-8 text of a sandboxed file."""
        target = self.resolve_safe_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in workspace: '{rel_path}'")
        return target.read_text(encoding="utf-8")

    def search_code(self, query: str, max_results: int = 12) -> list[FileMatch]:
        """Search workspace text files for a query string (case-insensitive)."""
        needle = query.strip()
        if not needle:
            return []

        matches: list[FileMatch] = []
        pattern = re.compile(re.escape(needle), re.IGNORECASE)
        for rel_path in self.list_files(extensions={".py", ".md", ".txt", ".json", ".yaml", ".yml"}):
            full_path = self.resolve_safe_path(rel_path)
            try:
                content = full_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(FileMatch(rel_path=rel_path, line_number=line_no, line_text=line.strip()))
                    if len(matches) >= max_results:
                        return matches
        return matches

    def resolve_target_file(self, spoken_hint: str) -> str | None:
        """Resolve spoken file hints like 'calculator dot py' or 'routes' to a workspace file."""
        normalized = spoken_hint.lower().replace(" dot ", ".").replace(" slash ", "/")
        files = self.list_files()
        if not files:
            return None

        # Exact or suffix match first
        for rel in files:
            if rel.lower() in normalized or Path(rel).name.lower() in normalized:
                return rel

        # Stem match (e.g., "calculator" -> "calculator.py")
        tokens = set(re.findall(r"[a-z0-9_]+", normalized))
        best_file: str | None = None
        best_score = 0
        for rel in files:
            stem_tokens = set(re.findall(r"[a-z0-9_]+", Path(rel).stem.lower()))
            overlap = len(tokens & stem_tokens)
            if overlap > best_score:
                best_score = overlap
                best_file = rel
        return best_file

    def preview_diff(self, rel_path: str, old_snippet: str, new_snippet: str) -> str:
        """Generate a unified diff for an intended snippet replacement without modifying disk."""
        original = self.read_raw(rel_path)
        count = original.count(old_snippet)
        if count == 0:
            raise ValueError(f"Target snippet not found in '{rel_path}'.")
        if count > 1:
            raise ValueError(
                f"Target snippet matched {count} locations in '{rel_path}'; "
                "include more surrounding lines for an unambiguous edit."
            )

        updated = original.replace(old_snippet, new_snippet, 1)
        diff_lines = difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
        return "".join(diff_lines)

    def apply_edit(
        self,
        rel_path: str,
        old_snippet: str,
        new_snippet: str,
        dry_run: bool = False,
    ) -> EditResult:
        """Atomically apply a unique snippet replacement with rollback history."""
        target = self.resolve_safe_path(rel_path)
        if not target.is_file():
            return EditResult(
                success=False,
                rel_path=rel_path,
                diff="",
                message=f"File '{rel_path}' does not exist.",
            )

        original = target.read_text(encoding="utf-8")
        try:
            diff = self.preview_diff(rel_path, old_snippet, new_snippet)
        except ValueError as exc:
            return EditResult(success=False, rel_path=rel_path, diff="", message=str(exc))

        updated = original.replace(old_snippet, new_snippet, 1)
        if dry_run:
            return EditResult(
                success=True,
                rel_path=rel_path,
                diff=diff,
                message="Dry-run diff generated; file untouched.",
                bytes_written=0,
            )

        self._undo_stack.append(EditBackup(rel_path=rel_path, previous_content=original))
        self._atomic_write(target, updated)
        return EditResult(
            success=True,
            rel_path=rel_path,
            diff=diff,
            message=f"Successfully updated '{rel_path}'.",
            bytes_written=len(updated.encode("utf-8")),
        )

    def rollback_last_edit(self) -> EditResult:
        """Restore the most recently edited file to its prior state."""
        if not self._undo_stack:
            return EditResult(
                success=False,
                rel_path="",
                diff="",
                message="Nothing to undo; edit history is empty.",
            )
        backup = self._undo_stack.pop()
        target = self.resolve_safe_path(backup.rel_path)
        current = target.read_text(encoding="utf-8") if target.exists() else ""
        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                backup.previous_content.splitlines(keepends=True),
                fromfile=f"a/{backup.rel_path}",
                tofile=f"b/{backup.rel_path}",
            )
        )
        self._atomic_write(target, backup.previous_content)
        return EditResult(
            success=True,
            rel_path=backup.rel_path,
            diff=diff,
            message=f"Rolled back '{backup.rel_path}' to previous version.",
            bytes_written=len(backup.previous_content.encode("utf-8")),
        )

    @staticmethod
    def _atomic_write(target: Path, content: str) -> None:
        """Write to a sibling temp file and os.replace so partial writes never corrupt code."""
        fd, tmp_path = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def build_context_summary(self, max_chars_per_file: int = 1600) -> str:
        """Collect concise numbered file listings to ground the LLM code planner."""
        sections: list[str] = []
        for rel_path in self.list_files(extensions={".py"}):
            content = self.read_file(rel_path)
            if len(content) > max_chars_per_file:
                content = content[:max_chars_per_file] + "\n... [truncated]"
            sections.append(f"### File: {rel_path}\n```python\n{content}\n```")
        return "\n\n".join(sections) if sections else "(Workspace has no Python files.)"


def seed_demo_workspace(workspace_root: str | Path) -> WorkspaceSandbox:
    """Create a clean, deterministic sample Python workspace for voice IDE demos."""
    root = Path(workspace_root)
    root.mkdir(parents=True, exist_ok=True)

    calc_file = root / "calculator.py"
    if not calc_file.exists():
        calc_file.write_text(
            '"""Basic arithmetic utilities for the demo workspace."""\n\n\n'
            "def add(a: float, b: float) -> float:\n"
            "    return a + b\n\n\n"
            "def divide(a: float, b: float) -> float:\n"
            "    return a / b\n",
            encoding="utf-8",
        )

    routes_file = root / "routes.py"
    if not routes_file.exists():
        routes_file.write_text(
            '"""Minimal API route handlers."""\n\n\n'
            "def get_status() -> dict[str, str]:\n"
            '    return {"status": "ok"}\n',
            encoding="utf-8",
        )

    return WorkspaceSandbox(root)
