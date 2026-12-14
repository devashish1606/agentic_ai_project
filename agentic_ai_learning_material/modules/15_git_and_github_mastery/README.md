# Module 15: Git & GitHub Mastery — Internals, Graph Surgery & Production Workflows

Welcome to **Module 15** — your complete engineering guide to **Git from the inside out**. Instead of memorizing fragile incantations, you will build a first-principles mental model of Git's **content-addressed Merkle DAG**, **binary index & packfile storage**, **3-way `ort` merge & rebase mechanics**, and **production GitHub collaboration workflows**.

---

## 🗺️ Module Mindmap

```mermaid
flowchart TB
    M15["Module 15: Git and GitHub Mastery"]

    M15 --> L1["01. Git Internals, Commits and Configs"]
    M15 --> L2["02. Branching, Merging, Diff, Stash and Rebase"]
    M15 --> L3["03. GitHub Syncing, PRs and Open Source"]
    M15 --> CODE["Pure-Python Internals Lab"]

    L1 --> L1A["CVCS vs DVCS, Snapshot vs Delta, 3-Tree Model"]
    L1 --> L1B[".git Anatomy (HEAD, objects, refs, index DIRC, hooks, exclude)"]
    L1 --> L1C["Merkle DAG (blob, tree, commit, tag), git log and reflog"]
    L1 --> L1D["SHA-1/SHA-256, zlib, Packfiles, gc, Config Precedence and includeIf"]

    L2 --> L2A["Fast-Forward vs 3-Way ort Merge, LCA, zdiff3 and rerere"]
    L2 --> L2B["git diff (.. vs ...) and 3-Parent refs/stash Internals"]
    L2 --> L2C["Rebase, Interactive -i, --onto Transplant, Golden Rule and Recovery"]

    L3 --> L3A["Remote-Tracking Refs, fetch vs pull, SSH Ed25519, --force-with-lease, Refspecs"]
    L3 --> L3B["Fork/upstream Workflow, Conventional Commits, Review Etiquette, CI and CODEOWNERS"]

    CODE --> C1["code/inspect_git_internals.py"]
```

---

## 📚 Lesson Navigation & Complete Topic Map

| File | Topics Covered (100% Coverage) | Depth Progression |
|---|---|---|
| **[01_git_internals_commits_and_configs.md](01_git_internals_commits_and_configs.md)** | • Introduction to Git series (CVCS vs DVCS, Snapshot graph vs Delta storage, 3-tree model)<br>• `git init` and `.git/` hidden folder (`HEAD`, `objects/`, `refs/heads/` & `tags/`, binary `DIRC` `index`, `hooks/`, `info/exclude`)<br>• Git commits & logs (Merkle DAG: `blob`, `tree`, `commit`, annotated `tag`; parent pointers; `git log --oneline --graph --decorate --all`, `--follow`, `-S`/`-G`, `git reflog`)<br>• Git internals & configs (SHA-1/SHA-256 `<type> <size>\0<content>`, zlib deflate, loose objects vs `.pack`/`.idx`, `git gc`, `system`→`global`→`local` precedence, `includeIf` profiles) | Mental models → `.git` directory & DAG schemas → Binary `DIRC` layout, Racy Git, `.pack`/`.idx` delta sliding window |
| **[02_branching_merging_diff_stash_rebase.md](02_branching_merging_diff_stash_rebase.md)** | • Git merge & conflicts (41-byte branch pointers, Fast-Forward vs 3-way `ort` merge, LCA, conflict markers, `zdiff3` `|||||||` ancestor block, `git rerere`)<br>• Git diff & stashing (Working Tree vs Index vs `HEAD`, `A..B` vs `A...B`, `git stash push -u -m`, 2-or-3-parent `refs/stash` commit DAG, `apply` vs `pop` vs `branch`)<br>• Git rebase (`pick`/`reword`/`edit`/`squash`/`fixup`/`drop`, new SHA generation, `git rebase --onto` transplanting, Golden Rule of Public History, `ORIG_HEAD` & `reflog` undo) | Branch pointer intuition → 3-way LCA & interactive rebase → Criss-cross virtual bases, `rerere` cache, 3-parent stash internals |
| **[03_github_pushing_prs_and_opensource.md](03_github_pushing_prs_and_opensource.md)** | • Pushing code to GitHub (local vs `refs/remotes/origin/*`, `fetch` vs `pull` `--rebase`/`--ff-only`, SSH Ed25519 vs HTTPS PATs, `push -u`, `--force-with-lease` vs `--force`, `+src:dst` refspecs)<br>• Pull Requests & Open Source (Fork → `upstream` sync, feature branching, Conventional Commits, high-signal PRs, Draft PRs, non-destructive review commits, Squash vs Rebase vs Merge, GitHub Actions CI & `CODEOWNERS`) | Local-vs-remote syncing → Fork PR lifecycle → Atomic compare-and-swap push leases, refspecs, `pull_request_target` security |
| **[code/inspect_git_internals.py](code/inspect_git_internals.py)** | Pure-Python stdlib `.git` inspector & fixture generator: resolves `HEAD` & branch/tag refs, zlib-decompresses objects, verifies SHA-1 integrity, parses binary `tree`, `commit`, and `tag` objects, walks DAGs, and runs `--test` | Zero dependencies, runnable CLI + unit test suite |

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:
1. Read and verify raw `.git/objects/` (`blob`, `tree`, `commit`, `tag`) and `.git/HEAD` without invoking the `git` binary.
2. Explain **why** Git branches and snapshots are instant, **how** packfiles achieve delta compression without sacrificing O(1) snapshot semantics, and **how** `includeIf` isolates work/personal signing identities.
3. Resolve complex merge conflicts calmly using `zdiff3`, index stage slots (`1`/`2`/`3`), and `git rerere`.
4. Use `git rebase -i`, `--onto`, `git stash branch`, and `git reflog` to craft spotless commit histories and recover from any local mistake.
5. Collaborate on GitHub and open-source repositories safely using Ed25519 SSH keys, `--force-with-lease`, `upstream` fork syncing, Conventional Commits, `CODEOWNERS`, and secure CI workflows.

---

## 🧪 Running the Pure-Python Git Internals Lab

[`code/inspect_git_internals.py`](code/inspect_git_internals.py) uses **only the Python standard library** (`zlib`, `hashlib`, `pathlib`, `tempfile`):

```bash
# 1. Verify syntax and run the self-contained pure-Python object fixture tests
python3 -m py_compile modules/15_git_and_github_mastery/code/inspect_git_internals.py
python3 modules/15_git_and_github_mastery/code/inspect_git_internals.py --test

# 2. Inspect a real local Git repository
python3 modules/15_git_and_github_mastery/code/inspect_git_internals.py --repo . --target HEAD --log 5
```

> [!TIP]
> **Recommended One-Time Global Git Setup (Apply After Reading Lessons 01–03):**
> ```bash
> git config --global init.defaultBranch main
> git config --global merge.conflictStyle zdiff3
> git config --global rerere.enabled true
> git config --global diff.algorithm histogram
> git config --global pull.ff only
> git config --global push.autoSetupRemote true
> ```
