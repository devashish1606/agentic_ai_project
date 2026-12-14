"""Workspace Tool Implementations for the CLI Coding Agent.

Implements the five core coding agent tools:
- `list_files`: bounded directory tree ignoring build/VCS noise
- `read_file`: line-numbered file slicing inside `WorkspacePathJail`
- `write_file`: create/overwrite files with unified diff preview & confirmation
- `edit_file`: exact-match surgical replacement with unified diff preview
- `run_command`: risk-classified subprocess runner with secret-scrubbed env & truncation
"""

from __future__ import annotations

import difflib
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from safety import (
    CommandSafetyClassifier,
    SecurityViolationError,
    WorkspacePathJail,
    build_sanitized_env,
)
from schemas import (
    AgentConfig,
    CommandRiskLevel,
    EditFileArgs,
    ListFilesArgs,
    ReadFileArgs,
    RunCommandArgs,
    SafetyVerdict,
    ToolExecutionResult,
    WriteFileArgs,
)

IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache", ".mypy_cache"}
)

ConfirmCallback = Callable[[str, str], bool]


def truncate_text(text: str, max_chars: int) -> str:
    """Head + tail truncation keeping start headers and trailing errors/summaries."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.45)
    tail = max_chars - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def make_unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    """Generate a readable unified diff string for human review."""
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            lineterm="",
        )
    )
    return "".join(diff_lines) if diff_lines else "(no textual changes)"


def default_cli_confirm(action_title: str, detail: str) -> bool:
    """Interactive terminal confirmation prompt defaulting to NO."""
    print(f"\n[CONFIRMATION REQUIRED] {action_title}")
    if detail:
        print(detail)
    try:
        answer = input("Approve execution? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


class WorkspaceToolset:
    """Sandboxed filesystem & shell toolset bound to a single workspace."""

    def __init__(
        self,
        config: AgentConfig,
        confirm_fn: ConfirmCallback | None = None,
    ) -> None:
        self.config = config
        self.jail = WorkspacePathJail(config.workspace_root)
        self.classifier = CommandSafetyClassifier()
        self.confirm_fn = confirm_fn or default_cli_confirm
        self.files_modified: list[str] = []
        self.commands_run: list[str] = []

    def _record_modified(self, rel_path: str) -> None:
        if rel_path not in self.files_modified:
            self.files_modified.append(rel_path)

    # ------------------------------------------------------------------
    # Tool Implementations
    # ------------------------------------------------------------------

    def list_files(self, args: ListFilesArgs) -> ToolExecutionResult:
        target_dir = self.jail.resolve_path(args.subdir, allow_directory=True)
        if not target_dir.exists() or not target_dir.is_dir():
            return ToolExecutionResult(
                ok=False,
                tool_name="list_files",
                output=f"Directory not found: {args.subdir}",
            )

        collected: list[str] = []
        base_depth = len(target_dir.parts)

        for root, dirs, files in os.walk(target_dir):
            root_path = Path(root)
            depth = len(root_path.parts) - base_depth
            # Prune ignored directories and enforce max_depth
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
            if depth >= args.max_depth:
                dirs[:] = []

            for fname in sorted(files):
                if fname.startswith(".") and fname not in {".gitignore", ".env.example"}:
                    continue
                full = root_path / fname
                try:
                    rel = self.jail.relative_display(full.resolve())
                except Exception:
                    continue
                collected.append(rel)
                if len(collected) >= args.max_entries:
                    break
            if len(collected) >= args.max_entries:
                break

        summary = "\n".join(collected) if collected else "(empty directory)"
        return ToolExecutionResult(
            ok=True,
            tool_name="list_files",
            output=truncate_text(summary, self.config.max_output_chars),
        )

    def read_file(self, args: ReadFileArgs) -> ToolExecutionResult:
        target = self.jail.resolve_path(args.path)
        if not target.exists() or not target.is_file():
            return ToolExecutionResult(
                ok=False,
                tool_name="read_file",
                output=f"File not found: {args.path}",
            )

        try:
            raw_lines = target.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            return ToolExecutionResult(
                ok=False,
                tool_name="read_file",
                output=f"Cannot read binary/non-UTF-8 file: {args.path}",
            )

        total_lines = len(raw_lines)
        start_idx = max(0, args.start_line - 1)
        end_idx = min(total_lines, args.end_line)
        numbered = [
            f"{idx + 1:04d} | {raw_lines[idx]}"
            for idx in range(start_idx, end_idx)
        ]
        header = f"File: {self.jail.relative_display(target)} (lines {start_idx + 1}-{end_idx} of {total_lines})"
        body = "\n".join(numbered) if numbered else "(empty range)"
        return ToolExecutionResult(
            ok=True,
            tool_name="read_file",
            output=truncate_text(f"{header}\n{body}", self.config.max_output_chars),
        )

    def write_file(self, args: WriteFileArgs) -> ToolExecutionResult:
        target = self.jail.resolve_path(args.path)
        rel = self.jail.relative_display(target)
        old_text = target.read_text(encoding="utf-8") if target.exists() else ""
        diff = make_unified_diff(rel, old_text, args.content)

        if self.config.dry_run:
            return ToolExecutionResult(
                ok=True,
                tool_name="write_file",
                output=f"[DRY RUN] Would write '{rel}' ({len(args.content)} chars).",
                diff_preview=truncate_text(diff, self.config.max_output_chars),
            )

        needs_confirm = not (self.config.auto_approve_all or self.config.auto_approve_mutating)
        if needs_confirm:
            approved = self.confirm_fn(
                f"write_file -> {rel}",
                truncate_text(diff, 1800),
            )
            if not approved:
                return ToolExecutionResult(
                    ok=False,
                    tool_name="write_file",
                    output=f"User denied write_file to '{rel}'.",
                    diff_preview=truncate_text(diff, 1200),
                    blocked_by_safety=True,
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        self._record_modified(rel)
        return ToolExecutionResult(
            ok=True,
            tool_name="write_file",
            output=f"Wrote '{rel}' ({len(args.content)} chars).",
            diff_preview=truncate_text(diff, self.config.max_output_chars),
        )

    def edit_file(self, args: EditFileArgs) -> ToolExecutionResult:
        target = self.jail.resolve_path(args.path)
        rel = self.jail.relative_display(target)
        if not target.exists() or not target.is_file():
            return ToolExecutionResult(
                ok=False,
                tool_name="edit_file",
                output=f"File not found: {args.path}",
            )

        old_content = target.read_text(encoding="utf-8")
        occurrences = old_content.count(args.old_text)
        if occurrences == 0:
            return ToolExecutionResult(
                ok=False,
                tool_name="edit_file",
                output=f"Target snippet not found in '{rel}'. Call read_file to inspect exact lines.",
            )
        if occurrences > 1:
            return ToolExecutionResult(
                ok=False,
                tool_name="edit_file",
                output=(
                    f"Target snippet matched {occurrences} times in '{rel}'. "
                    "Provide more surrounding context so old_text is unique."
                ),
            )

        new_content = old_content.replace(args.old_text, args.new_text, 1)
        diff = make_unified_diff(rel, old_content, new_content)

        if self.config.dry_run:
            return ToolExecutionResult(
                ok=True,
                tool_name="edit_file",
                output=f"[DRY RUN] Would patch '{rel}'.",
                diff_preview=truncate_text(diff, self.config.max_output_chars),
            )

        needs_confirm = not (self.config.auto_approve_all or self.config.auto_approve_mutating)
        if needs_confirm:
            approved = self.confirm_fn(
                f"edit_file -> {rel}",
                truncate_text(diff, 1800),
            )
            if not approved:
                return ToolExecutionResult(
                    ok=False,
                    tool_name="edit_file",
                    output=f"User denied edit_file on '{rel}'.",
                    diff_preview=truncate_text(diff, 1200),
                    blocked_by_safety=True,
                )

        target.write_text(new_content, encoding="utf-8")
        self._record_modified(rel)
        return ToolExecutionResult(
            ok=True,
            tool_name="edit_file",
            output=f"Successfully patched '{rel}'.",
            diff_preview=truncate_text(diff, self.config.max_output_chars),
        )

    def run_command(self, args: RunCommandArgs) -> ToolExecutionResult:
        verdict: SafetyVerdict = self.classifier.classify(args.command)
        if not verdict.allowed or verdict.risk_level == CommandRiskLevel.BLOCKED:
            return ToolExecutionResult(
                ok=False,
                tool_name="run_command",
                output=f"BLOCKED by Safety Classifier ({verdict.matched_rule}): {verdict.reason}",
                blocked_by_safety=True,
            )

        if self.config.dry_run:
            return ToolExecutionResult(
                ok=True,
                tool_name="run_command",
                output=(
                    f"[DRY RUN] Would execute `{args.command}` "
                    f"(risk={verdict.risk_level.value}: {verdict.reason})."
                ),
            )

        should_prompt = False
        if verdict.risk_level == CommandRiskLevel.DANGEROUS and not self.config.auto_approve_all:
            should_prompt = True
        elif verdict.risk_level == CommandRiskLevel.MUTATING and not (
            self.config.auto_approve_all or self.config.auto_approve_mutating
        ):
            should_prompt = True
        elif verdict.risk_level == CommandRiskLevel.SAFE_READONLY and not self.config.auto_approve_safe:
            should_prompt = True

        if should_prompt:
            approved = self.confirm_fn(
                f"run_command [{verdict.risk_level.value}]",
                f"Command: {args.command}\nReason:  {verdict.reason}",
            )
            if not approved:
                return ToolExecutionResult(
                    ok=False,
                    tool_name="run_command",
                    output=f"User denied command `{args.command}` ({verdict.reason}).",
                    blocked_by_safety=True,
                )

        use_shell = verdict.matched_rule == "shell_metacharacter"
        try:
            cmd_arg: str | list[str] = args.command if use_shell else shlex.split(args.command)
            proc = subprocess.run(
                cmd_arg,
                cwd=self.jail.root,
                env=build_sanitized_env(),
                shell=use_shell,
                capture_output=True,
                text=True,
                timeout=self.config.command_timeout_s,
            )
            self.commands_run.append(args.command)
            combined = f"exit_code={proc.returncode}\n"
            if proc.stdout:
                combined += f"--- STDOUT ---\n{proc.stdout}\n"
            if proc.stderr:
                combined += f"--- STDERR ---\n{proc.stderr}\n"
            return ToolExecutionResult(
                ok=(proc.returncode == 0),
                tool_name="run_command",
                output=truncate_text(combined.strip(), self.config.max_output_chars),
                exit_code=proc.returncode,
            )
        except subprocess.TimeoutExpired:
            return ToolExecutionResult(
                ok=False,
                tool_name="run_command",
                output=f"Command timed out after {self.config.command_timeout_s}s: `{args.command}`",
            )
        except OSError as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name="run_command",
                output=f"OS error executing command: {exc}",
            )

    # ------------------------------------------------------------------
    # OpenAI Tool Schemas & Unified Dispatch
    # ------------------------------------------------------------------

    @staticmethod
    def openai_tool_schemas() -> list[dict[str, Any]]:
        """Generate OpenAI `tools[]` definitions directly from Pydantic argument schemas."""
        specs = [
            ("edit_file", "Surgically replace an exact unique substring inside an existing file.", EditFileArgs),
            ("list_files", "List workspace files up to max_depth while skipping .git and caches.", ListFilesArgs),
            ("read_file", "Read a workspace file with line numbers for a given line range.", ReadFileArgs),
            ("run_command", "Execute a workspace shell command gated by safety policy.", RunCommandArgs),
            ("write_file", "Create a new file or overwrite an existing file inside the workspace.", WriteFileArgs),
        ]
        tools: list[dict[str, Any]] = []
        for name, desc, model_cls in sorted(specs, key=lambda item: item[0]):
            schema = model_cls.model_json_schema()
            schema.pop("title", None)
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": schema,
                    },
                }
            )
        return tools

    def dispatch(self, name: str, raw_arguments: str) -> ToolExecutionResult:
        """Validate JSON arguments via Pydantic and execute the requested workspace tool."""
        model_map: dict[str, tuple[type[Any], Callable[[Any], ToolExecutionResult]]] = {
            "list_files": (ListFilesArgs, self.list_files),
            "read_file": (ReadFileArgs, self.read_file),
            "write_file": (WriteFileArgs, self.write_file),
            "edit_file": (EditFileArgs, self.edit_file),
            "run_command": (RunCommandArgs, self.run_command),
        }
        if name not in model_map:
            return ToolExecutionResult(
                ok=False,
                tool_name=name,
                output=f"Unknown tool '{name}'. Available: {sorted(model_map)}",
            )

        arg_model, handler = model_map[name]
        try:
            parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
            validated = arg_model.model_validate(parsed)
            return handler(validated)
        except (json.JSONDecodeError, ValidationError) as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=name,
                output=f"Argument validation error: {exc}",
            )
        except SecurityViolationError as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=name,
                output=f"SECURITY VIOLATION: {exc}",
                blocked_by_safety=True,
            )
        except Exception as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=name,
                output=f"Unexpected tool error ({type(exc).__name__}): {exc}",
            )
