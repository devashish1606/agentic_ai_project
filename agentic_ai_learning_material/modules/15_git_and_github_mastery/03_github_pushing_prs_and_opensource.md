# Lesson 03: GitHub Syncing, Refspecs, Pull Requests & Open-Source Workflows

> **Module 15 — Git & GitHub Mastery**
> **Difficulty Progression:** Beginner GitHub Syncing → Intermediate PR & Fork Workflows → Production Refspecs, Atomic Force-Push Leases, CI Security & Merge Strategies

---

## 1. Insights of Pushing Code to GitHub

### 1.1 Beginner Intuition: Local Branches vs Remote-Tracking Branches

Your local repository and GitHub are **two completely separate Git repositories** connected only when you run network commands (`fetch`, `pull`, `push`).

To remember what GitHub looked like the last time you talked to it, your local `.git/` maintains **remote-tracking branches** inside `.git/refs/remotes/origin/`:

| Ref Location | Full Ref Name | Editable Directly? | Updated When? |
|---|---|---|---|
| **Local branch** | `refs/heads/main` | Yes (`commit`, `reset`, `rebase`) | Every local commit/merge/reset |
| **Remote-tracking ref** | `refs/remotes/origin/main` | **No** (read-only local cache!) | `git fetch`, `git pull`, or successful `git push` |
| **Actual remote branch** | `refs/heads/main` (on GitHub) | Via `push` or GitHub UI | `git push` or PR merge |

When `git status` says:
> `Your branch is ahead of 'origin/main' by 2 commits, and behind 'origin/main' by 1 commit.`

Git did **not** contact the internet — it simply counted commits between your local `refs/heads/main` and your cached `refs/remotes/origin/main`!

---

### 1.2 Intermediate Mechanics: `git fetch` vs `git pull` (`--rebase` / `--ff-only`)

1. **`git fetch origin` (Safe, Non-Destructive):**
   - Downloads missing commits, trees, and blobs from GitHub into `.git/objects/`.
   - Updates `.git/refs/remotes/origin/*`.
   - **Never touches your working tree, staging index, or local branches.** You can inspect incoming changes safely with `git log HEAD..origin/main --oneline` or `git diff HEAD...origin/main`.

2. **`git pull` (`fetch` + integration):**
   `git pull` is literally a two-step macro: `git fetch` followed immediately by integrating `origin/<branch>` into your current branch:
   - **Default (`git pull`):** Runs `git merge origin/main`. If you had unpushed local commits, this creates noisy `"Merge branch 'main' of github.com:..."` merge commits!
   - **`git pull --ff-only`:** Only succeeds if your local branch can fast-forward cleanly; aborts if histories diverged so you can decide deliberately.
   - **`git pull --rebase`:** Runs `git fetch` then replays your unpushed local commits on top of `origin/main` (keeping history flat and linear).

```mermaid
sequenceDiagram
    autonumber
    participant WT as "Local Working Tree & HEAD"
    participant RT as "Remote-Tracking Ref (origin/main)"
    participant GH as "GitHub Remote (refs/heads/main)"

    Note over WT,GH: 1. Safe Inspection: git fetch origin
    GH-->>RT: Transfer missing objects + update refs/remotes/origin/main
    Note over WT: Working tree & local branches UNTOUCHED

    Note over WT,GH: 2. Integration: git pull --rebase
    GH-->>RT: Fetch new remote commits
    RT->>WT: Rebase unpushed local commits onto updated origin/main

    Note over WT,GH: 3. Publishing: git push -u origin feat/auth
    WT->>GH: Packfile delta transfer + update refs/heads/feat/auth
    GH-->>RT: Update refs/remotes/origin/feat/auth & set upstream tracking
```

> [!TIP]
> **Eliminate Accidental Merge Commits Forever:** Configure `pull.ff = only` (strict) or `pull.rebase = true` globally:
> ```bash
> git config --global pull.ff only
> ```

---

### 1.3 Authentication: SSH Ed25519 Keys vs HTTPS PATs

Git speaks two main transport protocols to GitHub:

| Dimension | SSH (`git@github.com:org/repo.git`) | HTTPS (`https://github.com/org/repo.git`) |
|---|---|---|
| **Credential** | Asymmetric keypair (`~/.ssh/id_ed25519` + `.pub`) | Fine-grained Personal Access Token (PAT) or OAuth via Credential Manager |
| **Corporate Firewalls** | Port `22` (sometimes blocked; fallback `ssh.github.com:443`) | Port `443` (universally allowed through proxies) |
| **Security & Scoping** | Key is per-machine; can also **sign Git commits** (`gpg.format = ssh`) | Fine-grained PATs scope per-repo, per-permission, with strict expiration |
| **UX Friction** | Zero prompts once loaded into `ssh-agent` / macOS Keychain | Seamless with `git-credential-osxkeychain` / GCM |

#### Setting Up Modern SSH Ed25519 Keys (Preferred Over Legacy RSA)
Ed25519 uses twisted Edwards curves (128-bit security level with tiny 68-char public keys and constant-time signing):

```bash
# 1. Generate Ed25519 keypair (always set a passphrase!)
ssh-keygen -t ed25519 -C "ada@acmecorp.com" -f ~/.ssh/id_ed25519_github

# 2. Persist passphrase in macOS Keychain / ssh-agent via ~/.ssh/config
cat <<'EOF' >> ~/.ssh/config
Host github.com
    HostName github.com
    User git
    AddKeysToAgent yes
    UseKeychain yes
    IdentityFile ~/.ssh/id_ed25519_github
    IdentitiesOnly yes
EOF

# 3. Load key and verify handshake with GitHub
ssh-add --apple-use-keychain ~/.ssh/id_ed25519_github
ssh -T git@github.com
```

---

### 1.4 Upstream Tracking (`-u`), `--force-with-lease` vs `--force` & Refspecs

#### 1. `git push -u origin <branch>`
The `-u` (`--set-upstream`) flag writes two lines into `.git/config`:
```ini
[branch "feat/auth"]
    remote = origin
    merge = refs/heads/feat/auth
```
Once set, bare `git push`, `git pull`, and `git status` ahead/behind indicators automatically know which remote branch corresponds to your local branch. (Pro tip: `git config --global push.autoSetupRemote true` in Git 2.37+ makes `-u` automatic on first push!)

#### 2. `--force-with-lease` (and `--force-if-includes`) vs Destructive `--force`
After running `git rebase -i` on a branch you already pushed to a PR, a normal `git push` is rejected as `non-fast-forward` because remote `C3` is not an ancestor of your rewritten `C3'`.

- **`git push --force` (DANGEROUS):** Unconditionally overwrites the remote branch pointer. If a teammate (or a CI bot) pushed commit `C_teammate` to that branch 30 seconds ago, `--force` **silently erases their commit**!
- **`git push --force-with-lease` (SAFE Compare-and-Swap):** Sends GitHub an expected SHA (`old_sha = local refs/remotes/origin/feat`). GitHub accepts the rewrite **only if** the remote branch still points to that exact SHA. If someone else pushed first, GitHub rejects your push!

```mermaid
sequenceDiagram
    autonumber
    participant A as "Dev A (Rebased locally)"
    participant B as "Dev B"
    participant GH as "GitHub (feat/api)"

    Note over A,GH: Both start at commit C2
    B->>GH: git push (advances feat/api: C2 -> C3)
    Note over A: Dev A still caches origin/feat/api = C2
    A->>GH: git push --force-with-lease (expects remote == C2)
    GH--xA: REJECTED! (stale info: remote is C3 != C2)
    Note over A: Dev A runs git fetch, integrates C3, then pushes safely!
```

> [!IMPORTANT]
> **Subtle Edge Case — `--force-if-includes`:** If you ran `git fetch` in the background (e.g., via VS Code auto-fetch) *without* integrating `C3` into your local branch, `--force-with-lease` alone would see updated `origin/feat == C3` and allow the overwrite! Combining `--force-with-lease --force-if-includes` (or setting `git config --global alias.pushf "push --force-with-lease --force-if-includes"`) verifies that `C3` is actually included in your local reflog/history before allowing the push.

#### 3. Very Advanced Mechanics: Refspec Syntax (`+src:dst`)
Every `fetch` and `push` translates branch names using a **refspec**:

```text
[+]<source_ref>:<destination_ref>
```
- `+` = allow non-fast-forward updates (force update)
- `<src>` = where objects/commits come from (local for `push`, remote for `fetch`)
- `<dst>` = where the ref pointer is written

Inspect your repo's default fetch refspec in `.git/config`:
```ini
[remote "origin"]
    url = git@github.com:acme/agent-core.git
    fetch = +refs/heads/*:refs/remotes/origin/*
```
This tells Git: *"Fetch every branch under `refs/heads/` on `origin` and mirror it into my local `refs/remotes/origin/` (allowing force-updates if upstream rebased)."*

**Practical Power-User Refspecs:**
```bash
# Push local branch `exp-v2` to a DIFFERENT remote branch name `staging`
git push origin exp-v2:refs/heads/staging

# Delete a remote branch (empty <src> mapped to <dst>!)
git push origin :old-feature          # Equivalent to: git push origin --delete old-feature

# Fetch ANY GitHub Pull Request #42 locally without adding the contributor's fork!
git fetch origin pull/42/head:pr-42
git switch pr-42
```

---

## 2. How to Make a Pull Request and Open-Source Contribution

### 2.1 Beginner Intuition: Fork & Upstream Workflow

In open-source projects, you do **not** have write permission to push branches directly to the maintainer's repository. Instead, you create a server-side copy under your GitHub account (**Fork**), push your feature branch to your fork (`origin`), and open a **Pull Request (PR)** asking the maintainer's repo (`upstream`) to pull your branch in.

```mermaid
flowchart LR
    UP["upstream (original-org/repo on GitHub)"]
    FORK["origin (your-username/repo Fork on GitHub)"]
    LOCAL["Your Laptop (Local Clone)"]

    UP -->|"1. Fork once on GitHub UI"| FORK
    FORK -->|"2. git clone (sets origin)"| LOCAL
    UP -->|"3. git remote add upstream + git fetch upstream"| LOCAL
    LOCAL -->|"4. git push -u origin feat/fix-bug"| FORK
    FORK -->|"5. Open Pull Request (base: upstream/main)"| UP
```

#### Step-by-Step Fork Setup & Syncing Without Mess
```bash
# 1. Clone YOUR fork
git clone git@github.com:your-user/langchain.git
cd langchain

# 2. Register the canonical repository as `upstream`
git remote add upstream git@github.com:langchain-ai/langchain.git
git remote -v

# 3. NEVER commit directly on `main`! Always keep `main` a clean mirror of `upstream/main`:
git fetch upstream
git switch main
git merge --ff-only upstream/main
git push origin main

# 4. Always branch your new feature off fresh `main`:
git switch -c feat/streaming-tool-errors
```

---

### 2.2 Intermediate Mechanics: Conventional Commits, Draft PRs & High-Signal PRs

#### 1. Conventional Commits Specification
Many open-source and production repos enforce **Conventional Commits** via `commit-msg` hooks or CI to automate semantic versioning (`SemVer`) and `CHANGELOG.md` generation:

```text
<type>[optional scope][!]: <imperative description>

[optional body explaining WHY, not just what]

[optional footer(s): BREAKING CHANGE: ..., Closes #123]
```

| Type | SemVer Impact | Meaning |
|---|---|---|
| `feat` | `MINOR` (`1.x.0`) | New user-facing capability |
| `fix` | `PATCH` (`1.0.x`) | Bug fix |
| `feat!` / `BREAKING CHANGE:` | `MAJOR` (`2.0.0`) | Incompatible API change |
| `docs`, `test`, `refactor`, `chore`, `ci`, `perf` | None (or patch for `perf`) | Non-feature maintenance |

Examples:
```text
feat(memory): add TTL eviction to Redis episodic store
fix(parser)!: reject unclosed JSON tool calls instead of returning empty dict

BREAKING CHANGE: parse_tool_call() now raises ToolParseError on malformed JSON.
Closes #418
```

#### 2. Draft PRs vs Ready-for-Review PRs
Open a **Draft PR** early when:
- You want CI (`pytest`, `mypy`, `ruff`) to run on your work-in-progress.
- You want early architectural alignment on an interface before writing 500 lines of tests.
- You want to prevent accidental merging (`Draft` blocks the Merge button even with approvals).

#### 3. Writing High-Signal PR Descriptions
Maintainers spend 30 seconds deciding whether a PR is easy to review or a burden. Always include:
1. **Why / Context:** Link the issue (`Closes #418`) and state the root cause or motivation.
2. **What Changed:** Concise bullet list of architectural decisions (and alternatives rejected).
3. **Verification / Evidence:** Exact commands run (`pytest tests/test_memory.py -v`), benchmark numbers, or screenshots.
4. **Risk & Rollback:** Database migrations, feature flags, or breaking behaviors.

---

### 2.3 Advanced Team Workflows: Code Review Etiquette, Merge Strategies, CI & `CODEOWNERS`

#### 1. Responding to Code Review Without Force-Pushing Chaos

> [!WARNING]
> **Do NOT `rebase` and `push --force` mid-review unless maintainers explicitly ask!**
> Why? Force-pushing rewrites commit SHAs, which breaks GitHub's *"View changes since your last review"* button and orphans inline review comments, forcing reviewers to re-read your entire PR from line 1.

**Recommended Review Loop:**
1. Keep your branch clean *before* requesting review (`rebase -i`).
2. Once review starts, address feedback by pushing **incremental fix commits** (`fix: handle empty token stream per review`).
3. If `upstream/main` moves ahead and you need updates, prefer `git merge upstream/main` during active review (or wait until final approval before rebasing).
4. Once approved, either GitHub's **Squash and Merge** collapses everything cleanly, or you run one final `git rebase -i` right before merge.

```mermaid
sequenceDiagram
    autonumber
    participant Dev as "Contributor"
    participant PR as "GitHub PR (feat/cache)"
    participant CI as "GitHub Actions CI"
    participant Rev as "Maintainer / CODEOWNER"

    Dev->>PR: Push clean branch + Open Draft PR
    PR->>CI: Trigger pull_request workflow (lint + unit tests)
    CI-->>PR: Checks Green -> Mark "Ready for Review"
    PR->>Rev: Auto-assign via .github/CODEOWNERS
    Rev->>PR: Request Changes (inline comments on commit A1)
    Dev->>PR: Push incremental commit A2 (preserves review diff anchor!)
    PR->>CI: Re-run CI checks
    Rev->>PR: View "changes since last review" (A1..A2) -> Approve!
    PR->>PR: Squash-and-Merge -> 1 atomic commit on main
```

#### 2. GitHub's 3 Merge Button Modes — Engineering Trade-offs

| Strategy | Resulting `main` History | Best For | Trade-Offs / Gotchas |
|---|---|---|---|
| **Create a Merge Commit (`--no-ff`)** | Preserves every PR commit + 2-parent merge commit | Long-lived feature branches where individual sub-commits matter | Graph gets noisy with 100+ developers; `git bisect` walks sub-commits unless `--first-parent` is used |
| **Squash and Merge** | **1 single atomic commit** on `main` per PR | Most product teams & OSS repos; dirty WIP PR commits disappear cleanly | Loses granular sub-commit authorship if multiple devs paired on one PR; **always delete the source branch afterward** so Git doesn't re-conflict on future edits! |
| **Rebase and Merge** | Replays all PR commits linearly onto `main` (new SHAs, no merge commit) | Disciplined teams maintaining atomic, independently buildable commits | Every single commit in the PR must pass tests individually, otherwise `git bisect` lands on broken intermediate commits |

#### 3. GitHub Actions CI Security (`pull_request` vs `pull_request_target`) & `CODEOWNERS`

**`.github/CODEOWNERS`:** Automatically requests mandatory reviews from domain owners whenever protected paths change:
```text
# .github/CODEOWNERS
*                              @platform-team
/src/auth/                     @security-team
/infrastructure/terraform/     @sre-lead @security-team
```
Combined with **Branch Protection Rules** (*Require status checks to pass*, *Require review from Code Owners*, *Require linear history*, *Disallow force pushes*), `main` becomes production-hardened.

**CI Workflow Example (`.github/workflows/ci.yml`):**
```yaml
name: CI
on:
  pull_request:
    branches: [main]
  push:
    branches: [main]

permissions:
  contents: read   # Principle of least privilege for GITHUB_TOKEN

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python3 -m pip install -e ".[dev]"
      - run: ruff check . && pytest -q
```

> [!CAUTION]
> **Critical GitHub Actions Security Footgun (`pull_request` vs `pull_request_target`):**
> - `on: pull_request` runs untrusted fork code in an isolated sandbox with a **read-only `GITHUB_TOKEN`** and **zero repository secrets**.
> - `on: pull_request_target` runs in the context of the *base* repo **with write tokens and secrets**! If a `pull_request_target` workflow checks out the PR's untrusted `head` (`actions/checkout` with `ref: ${{ github.event.pull_request.head.sha }}`) and runs `pytest` or `npm install`, an attacker can open a PR that exfiltrates all CI secrets! Never check out and execute untrusted PR code under `pull_request_target`.

---

> [!IMPORTANT]
> **Module 03 Checklist:**
> - [ ] Understand the difference between `refs/heads/main`, `refs/remotes/origin/main`, and remote `main`.
> - [ ] Set `git config --global pull.ff only` and `git config --global push.autoSetupRemote true`.
> - [ ] Use Ed25519 SSH keys and `--force-with-lease` (never raw `--force`) when pushing rebased feature branches.
> - [ ] Master the Fork → `upstream` sync loop, Conventional Commits, incremental review commits, and `CODEOWNERS` + safe CI triggers.
