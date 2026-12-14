"""Pydantic v2 schemas for the CLI Coding Agent (`project_cli_coding_agent`).

Defines strongly typed configuration, tool argument contracts, safety verdicts,
execution plans, and audit summaries used across `safety.py`, `tools.py`, and `agent.py`.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProviderName(str, Enum):
    MOCK = "mock"
    OPENAI = "openai"
    GEMINI = "gemini"
    OLLAMA = "ollama"


class CommandRiskLevel(str, Enum):
    """Tiered risk classification for shell commands."""

    SAFE_READONLY = "safe_readonly"
    MUTATING = "mutating"
    DANGEROUS = "dangerous"
    BLOCKED = "blocked"


class SafetyVerdict(BaseModel):
    """Decision returned by `CommandSafetyClassifier` or `WorkspacePathJail`."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    risk_level: CommandRiskLevel
    requires_confirmation: bool
    reason: str
    matched_rule: str = "default"


class AgentConfig(BaseModel):
    """Runtime configuration and safety boundaries for the coding agent."""

    model_config = ConfigDict(extra="forbid")

    workspace_root: Path
    provider: ProviderName = ProviderName.MOCK
    model: str | None = None
    max_steps: int = Field(default=15, ge=1, le=60)
    max_context_tokens: int = Field(default=24_000, ge=2_000, le=200_000)
    compaction_watermark: float = Field(default=0.75, gt=0.3, lt=0.95)
    command_timeout_s: int = Field(default=20, ge=1, le=300)
    max_output_chars: int = Field(default=3_500, ge=500, le=50_000)
    auto_approve_safe: bool = True
    auto_approve_mutating: bool = False
    auto_approve_all: bool = False
    dry_run: bool = False


class ReadFileArgs(BaseModel):
    """Arguments for `read_file` tool."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, description="Workspace-relative file path.")
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=200, ge=1)

    @model_validator(mode="after")
    def check_line_order(self) -> ReadFileArgs:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class WriteFileArgs(BaseModel):
    """Arguments for `write_file` tool."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, description="Workspace-relative file path.")
    content: str = Field(description="Full UTF-8 file contents to write.")


class EditFileArgs(BaseModel):
    """Arguments for surgical `edit_file` search-and-replace."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, description="Workspace-relative file path.")
    old_text: str = Field(min_length=1, description="Exact unique snippet to replace.")
    new_text: str = Field(description="Replacement snippet (empty string deletes old_text).")


class ListFilesArgs(BaseModel):
    """Arguments for `list_files` tool."""

    model_config = ConfigDict(extra="forbid")

    subdir: str = Field(default=".", description="Workspace-relative subdirectory.")
    max_depth: int = Field(default=3, ge=1, le=6)
    max_entries: int = Field(default=120, ge=1, le=500)


class RunCommandArgs(BaseModel):
    """Arguments for `run_command` tool."""

    model_config = ConfigDict(extra="forbid")

    command: str = Field(min_length=1, max_length=1_000)


class ToolExecutionResult(BaseModel):
    """Normalized structured output returned by every workspace tool."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    tool_name: str
    output: str
    diff_preview: str | None = None
    blocked_by_safety: bool = False
    exit_code: int | None = None


class PlanStep(BaseModel):
    """Individual item inside an `AgentPlan`."""

    model_config = ConfigDict(extra="forbid")

    step_id: int = Field(ge=1)
    description: str = Field(min_length=3)
    status: Literal["pending", "in_progress", "completed", "failed"] = "pending"


class AgentPlan(BaseModel):
    """Optional structured execution plan maintained during complex edits."""

    model_config = ConfigDict(extra="forbid")

    goal: str = Field(min_length=3)
    steps: list[PlanStep] = Field(min_length=1)


class RunSummary(BaseModel):
    """Final audit metrics for an interactive turn or scripted run."""

    model_config = ConfigDict(extra="forbid")

    stop_reason: str
    steps_executed: int
    prompt_tokens: int
    completion_tokens: int
    compactions_triggered: int
    files_modified: list[str]
    commands_run: list[str]
    final_response: str
