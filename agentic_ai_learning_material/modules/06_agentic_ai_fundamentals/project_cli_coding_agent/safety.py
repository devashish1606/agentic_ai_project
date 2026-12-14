"""Security & Sandboxing Layer for the CLI Coding Agent.

Provides defense-in-depth at the deterministic runtime boundary:
1. `WorkspacePathJail`: prevents `..` traversal, absolute escapes, symlink escapes,
   and accidental reading/overwriting of sensitive secret files (`.env`, keys).
2. `CommandSafetyClassifier`: parses shell commands via `shlex`, inspects shell
   metacharacters/pipes/subshells, and assigns tiered `CommandRiskLevel` verdicts.
3. `build_sanitized_env`: strips API keys and cloud credentials before spawning
   child processes so indirect prompt injection cannot exfiltrate secrets.
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

from schemas import CommandRiskLevel, SafetyVerdict


class SecurityViolationError(PermissionError):
    """Raised when a tool call attempts to bypass workspace or safety boundaries."""


SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
    }
)

SENSITIVE_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx")

SECRET_ENV_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r".*API_KEY.*", re.IGNORECASE),
    re.compile(r".*SECRET.*", re.IGNORECASE),
    re.compile(r".*TOKEN.*", re.IGNORECASE),
    re.compile(r".*PASSWORD.*", re.IGNORECASE),
    re.compile(r"^AWS_.*", re.IGNORECASE),
    re.compile(r"^GCP_.*", re.IGNORECASE),
    re.compile(r"^AZURE_.*", re.IGNORECASE),
)


class WorkspacePathJail:
    """Enforces strict filesystem containment inside `workspace_root`."""

    def __init__(self, workspace_root: Path, block_sensitive_files: bool = True) -> None:
        self.root = workspace_root.resolve()
        self.block_sensitive_files = block_sensitive_files
        if not self.root.exists() or not self.root.is_dir():
            raise ValueError(f"Workspace root must be an existing directory: {self.root}")

    def resolve_path(self, raw_path: str, *, allow_directory: bool = False) -> Path:
        """Resolve `raw_path` safely inside `self.root` or raise `SecurityViolationError`."""
        if "\x00" in raw_path:
            raise SecurityViolationError("Null byte detected in path.")

        candidate_input = Path(raw_path)
        if candidate_input.is_absolute():
            candidate = candidate_input.resolve()
        else:
            candidate = (self.root / candidate_input).resolve()

        if not candidate.is_relative_to(self.root):
            raise SecurityViolationError(
                f"Path escape blocked: '{raw_path}' resolves outside workspace '{self.root}'."
            )

        if not allow_directory and candidate == self.root:
            raise SecurityViolationError("Cannot target the workspace root directory as a file.")

        if self.block_sensitive_files:
            rel_parts = candidate.relative_to(self.root).parts
            name_lower = candidate.name.lower()
            if name_lower in SENSITIVE_FILENAMES or name_lower.endswith(SENSITIVE_SUFFIXES):
                raise SecurityViolationError(
                    f"Access to sensitive credential file '{candidate.name}' is blocked."
                )
            if ".git" in rel_parts and ("config" in rel_parts or "credentials" in rel_parts):
                raise SecurityViolationError("Access to .git credential/config files is blocked.")

        return candidate

    def relative_display(self, resolved: Path) -> str:
        """Return clean workspace-relative POSIX path for logs and prompts."""
        return resolved.relative_to(self.root).as_posix() or "."


# ---------------------------------------------------------------------------
# Shell Command Safety Classifier
# ---------------------------------------------------------------------------

_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fork_bomb", re.compile(r":\(\)\s*\{.*:\|:&\s*\}\s*;:")),
    ("rm_root_or_home", re.compile(r"\brm\s+[^\n]*(-rf|-fr|-r\s+-f|-f\s+-r)\s+(/(\s|$|\*)|~|\$HOME)")),
    ("disk_format", re.compile(r"\b(mkfs|fdisk|parted|wipefs)\b")),
    ("raw_dd", re.compile(r"\bdd\s+[^\n]*\bof=/dev/")),
    ("pipe_to_shell", re.compile(r"\b(curl|wget)\b[^\n]*\|\s*(sh|bash|zsh|python3?)\b")),
    ("system_power", re.compile(r"\b(shutdown|reboot|halt|poweroff)\b")),
)

_SHELL_METACHARS: tuple[str, ...] = ("&&", "||", ";", "|", "`", "$(", ">", "<", "\n")

_SAFE_READONLY_BINS: frozenset[str] = frozenset(
    {"ls", "pwd", "cat", "head", "tail", "wc", "grep", "rg", "find", "which", "echo", "env"}
)
_SAFE_GIT_SUBCOMMANDS: frozenset[str] = frozenset({"status", "diff", "log", "branch", "show"})

_MUTATING_BINS: frozenset[str] = frozenset(
    {"python", "python3", "pytest", "ruff", "mypy", "flake8", "black", "mkdir", "touch", "cp"}
)

_DANGEROUS_BINS: frozenset[str] = frozenset(
    {
        "rm",
        "rmdir",
        "mv",
        "chmod",
        "chown",
        "sudo",
        "su",
        "kill",
        "pkill",
        "curl",
        "wget",
        "ssh",
        "scp",
        "nc",
        "pip",
        "pip3",
        "uv",
        "npm",
        "docker",
    }
)


class CommandSafetyClassifier:
    """Classifies shell commands into SAFE_READONLY, MUTATING, DANGEROUS, or BLOCKED."""

    def classify(self, command: str) -> SafetyVerdict:
        stripped = command.strip()
        if not stripped:
            return SafetyVerdict(
                allowed=False,
                risk_level=CommandRiskLevel.BLOCKED,
                requires_confirmation=False,
                reason="Empty command rejected.",
                matched_rule="empty_command",
            )

        for rule_name, pattern in _BLOCKED_PATTERNS:
            if pattern.search(stripped):
                return SafetyVerdict(
                    allowed=False,
                    risk_level=CommandRiskLevel.BLOCKED,
                    requires_confirmation=False,
                    reason=f"Catastrophic or high-risk pattern matched ({rule_name}).",
                    matched_rule=rule_name,
                )

        # Reject/gate shell chaining, redirection, or subshell expansion so a safe prefix
        # like `ls && rm -rf .` can never sneak past SAFE_READONLY.
        for meta in _SHELL_METACHARS:
            if meta in stripped:
                return SafetyVerdict(
                    allowed=True,
                    risk_level=CommandRiskLevel.DANGEROUS,
                    requires_confirmation=True,
                    reason=f"Shell metacharacter '{meta}' detected; requires explicit confirmation.",
                    matched_rule="shell_metacharacter",
                )

        try:
            tokens = shlex.split(stripped)
        except ValueError as exc:
            return SafetyVerdict(
                allowed=False,
                risk_level=CommandRiskLevel.BLOCKED,
                requires_confirmation=False,
                reason=f"Unparseable shell syntax: {exc}",
                matched_rule="shlex_error",
            )

        if not tokens:
            return SafetyVerdict(
                allowed=False,
                risk_level=CommandRiskLevel.BLOCKED,
                requires_confirmation=False,
                reason="No executable token found.",
                matched_rule="no_tokens",
            )

        binary = Path(tokens[0]).name

        if binary in _DANGEROUS_BINS:
            return SafetyVerdict(
                allowed=True,
                risk_level=CommandRiskLevel.DANGEROUS,
                requires_confirmation=True,
                reason=f"Binary '{binary}' can delete files, alter permissions, or access network.",
                matched_rule=f"dangerous_bin:{binary}",
            )

        if binary == "git":
            sub = tokens[1] if len(tokens) > 1 else ""
            if sub in _SAFE_GIT_SUBCOMMANDS:
                return SafetyVerdict(
                    allowed=True,
                    risk_level=CommandRiskLevel.SAFE_READONLY,
                    requires_confirmation=False,
                    reason=f"Read-only git subcommand 'git {sub}'.",
                    matched_rule=f"safe_git:{sub}",
                )
            return SafetyVerdict(
                allowed=True,
                risk_level=CommandRiskLevel.DANGEROUS,
                requires_confirmation=True,
                reason=f"Git command 'git {sub}' may rewrite history, stage, or push.",
                matched_rule=f"dangerous_git:{sub or 'unknown'}",
            )

        if binary in _SAFE_READONLY_BINS:
            # Block `find ... -exec` or `-delete` from sneaking through as read-only
            if binary == "find" and any(flag in tokens[1:] for flag in ("-exec", "-execdir", "-delete")):
                return SafetyVerdict(
                    allowed=True,
                    risk_level=CommandRiskLevel.DANGEROUS,
                    requires_confirmation=True,
                    reason="`find` with -exec/-delete mutates files and requires confirmation.",
                    matched_rule="find_mutating_flag",
                )
            return SafetyVerdict(
                allowed=True,
                risk_level=CommandRiskLevel.SAFE_READONLY,
                requires_confirmation=False,
                reason=f"Read-only inspection command '{binary}'.",
                matched_rule=f"safe_bin:{binary}",
            )

        if binary in _MUTATING_BINS:
            # `python3 -c` / `python -c` can execute arbitrary inline code; require confirmation.
            if binary in {"python", "python3"} and "-c" in tokens[1:]:
                return SafetyVerdict(
                    allowed=True,
                    risk_level=CommandRiskLevel.DANGEROUS,
                    requires_confirmation=True,
                    reason="Inline `python -c` execution requires human confirmation.",
                    matched_rule="python_inline_exec",
                )
            return SafetyVerdict(
                allowed=True,
                risk_level=CommandRiskLevel.MUTATING,
                requires_confirmation=True,
                reason=f"Local workspace execution/build tool '{binary}'.",
                matched_rule=f"mutating_bin:{binary}",
            )

        # Fail-safe default for unknown binaries: require explicit human confirmation.
        return SafetyVerdict(
            allowed=True,
            risk_level=CommandRiskLevel.DANGEROUS,
            requires_confirmation=True,
            reason=f"Unrecognized binary '{binary}' requires explicit confirmation.",
            matched_rule="unknown_binary_default",
        )


def build_sanitized_env() -> dict[str, str]:
    """Return a copy of `os.environ` with API keys and cloud secrets scrubbed."""
    clean: dict[str, str] = {}
    for key, value in os.environ.items():
        if any(pat.match(key) for pat in SECRET_ENV_PATTERNS):
            continue
        clean[key] = value
    return clean
