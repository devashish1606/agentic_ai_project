# Project: CLI Coding Agent from Scratch (`project_cli_coding_agent`)

A modular, security-hardened **terminal coding agent** (inspired by Claude Code and OpenAI Codex CLI) built cleanly from first principles using Pydantic v2 and the OpenAI-compatible tool-calling protocol.

---

## Architecture Overview

```mermaid
flowchart TB
    CLI["CLI / Interactive REPL (agent.py)"] -->|"Goal + Workspace Snapshot"| COMP{"Watermark Check\n(>= 75% max_context)"}
    COMP -->|"Yes"| SUM["compact_history()\n(Pin System+Goal, Compress Middle)"]
    COMP -->|"No"| LLM["CodingLLMBackend\n(Mock / OpenAI / Gemini / Ollama)"]
    SUM --> LLM

    LLM -->|"Tool Call JSON"| DISP["WorkspaceToolset.dispatch() (tools.py)"]
    DISP -->|"Pydantic v2 Arg Validation (schemas.py)"| ROUTE{"Tool Router"}

    ROUTE -->|"list_files / read_file"| JAIL["WorkspacePathJail (safety.py)\n(resolve + is_relative_to + secret block)"]
    ROUTE -->|"write_file / edit_file"| DIFF["Unified Diff Preview\n+ Path Jail + Confirm Gate"]
    ROUTE -->|"run_command"| CLS["CommandSafetyClassifier\n(SAFE / MUTATING / DANGEROUS / BLOCKED)"]

    CLS -->|"Allowed + Approved"| SUB["Sanitized Subprocess\n(Secret-Scrubbed Env + Timeout + Truncation)"]
    JAIL --> OBS["ToolExecutionResult JSON"]
    DIFF --> OBS
    SUB --> OBS
    OBS -->|"role='tool'"| LLM
```

---

## Project Files

| File | Responsibility |
|---|---|
| [`schemas.py`](schemas.py) | Pydantic v2 `BaseModel` contracts: `AgentConfig`, `CommandRiskLevel`, `SafetyVerdict`, `ReadFileArgs`, `WriteFileArgs`, `EditFileArgs`, `ListFilesArgs`, `RunCommandArgs`, `ToolExecutionResult`, `AgentPlan`, `RunSummary` |
| [`safety.py`](safety.py) | `WorkspacePathJail` (traversal/symlink/secret protection), `CommandSafetyClassifier` (4-tier command classification + shell metacharacter detection), `build_sanitized_env()` |
| [`tools.py`](tools.py) | `WorkspaceToolset` implementing `list_files`, `read_file`, `write_file`, `edit_file`, and `run_command` with unified diffs and head+tail output truncation |
| [`agent.py`](agent.py) | `CodingAgent` loop with workspace context injection, watermark context compaction, loop detection, `--mock` sandbox demo, `--test` suite, and live interactive REPL |

---

## Security Model (Defense-in-Depth)

1. **Workspace Path Jail (`WorkspacePathJail`)**:
   - Canonicalizes every path via `Path.resolve()` and enforces `candidate.is_relative_to(workspace_root.resolve())`.
   - Blocks `..` traversal, out-of-workspace absolute paths, symlink escapes, null bytes, and sensitive credential files (`.env`, `*.pem`, `*.key`, `.git/config`).
2. **Tiered Shell Command Classifier (`CommandSafetyClassifier`)**:
   - **`BLOCKED`**: Catastrophic or pipe-to-shell patterns (`rm -rf /`, fork bombs, `mkfs`, `dd of=/dev/...`, `curl ... | sh`). Rejected immediately.
   - **`DANGEROUS`**: Shell chaining/redirection (`&&`, `;`, `|`, `$(...)`, `>`), `rm`, `mv`, `chmod`, `sudo`, `git push`, `python -c`, or unknown binaries. Always triggers human `[y/N]` confirmation (unless `--auto-approve-all`).
   - **`MUTATING`**: Local build/test tools (`pytest`, `python3`, `ruff`, `mkdir`). Prompts unless `--auto-approve-mutating`.
   - **`SAFE_READONLY`**: Inspection commands (`ls`, `cat`, `rg`, `grep`, `git status`, `git diff`, `git log`).
3. **Subprocess Secret Scrubbing (`build_sanitized_env`)**:
   - Strips `*API_KEY*`, `*SECRET*`, `*TOKEN*`, `*PASSWORD*`, `AWS_*`, `GCP_*`, and `AZURE_*` from child process environments so untrusted repo tests cannot leak host credentials.
4. **Dry-Run & Unified Diff Preview**:
   - `write_file` and `edit_file` generate `difflib.unified_diff` previews before touching disk. Use `--dry-run` to inspect proposed patches safely.

---

## Quick Start

### 1. Run Offline Demo & Unit Tests (No API Keys Required)

> Requires `pydantic>=2.10.0` (see root `requirements.txt`).

```bash
# Run the full unit test suite (path jail, classifier, secret scrubber, compaction, mock demo)
python3 modules/06_agentic_ai_fundamentals/project_cli_coding_agent/agent.py --test

# Run the scripted offline coding session in an isolated temp sandbox
python3 modules/06_agentic_ai_fundamentals/project_cli_coding_agent/agent.py --mock
```

### 2. Run Live Against a Real Repository

Set `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `OLLAMA_BASE_URL` in `.env`, then launch:

```bash
# Interactive REPL with OpenAI
python3 modules/06_agentic_ai_fundamentals/project_cli_coding_agent/agent.py \
  --provider openai --workspace /path/to/your/repo

# Single-shot task with Google Gemini in dry-run preview mode
python3 modules/06_agentic_ai_fundamentals/project_cli_coding_agent/agent.py \
  --provider gemini --workspace /path/to/your/repo --dry-run \
  --prompt "Inspect app.py and explain any edge-case bugs."

# Local Ollama coding model (e.g. qwen2.5-coder:7b)
python3 modules/06_agentic_ai_fundamentals/project_cli_coding_agent/agent.py \
  --provider ollama --model qwen2.5-coder:7b --workspace .
```

### Interactive REPL Commands

- `/files` — List workspace files inside the sandbox
- `/stats` — Show cumulative prompt/completion tokens, compactions, and modified files
- `/reset` — Clear conversation history while keeping the system prompt
- `/help` — Show available slash commands
- `/exit` — Quit the session
