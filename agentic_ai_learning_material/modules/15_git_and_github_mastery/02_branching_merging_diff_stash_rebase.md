# Lesson 02: Branching, Merging, Diffing, Stashing & Rebase Mastery

> **Module 15 — Git & GitHub Mastery**
> **Difficulty Progression:** Beginner Commit-Graph Intuition → Intermediate Workflows & Conflict Resolution → Advanced `ort` LCA, Stash 3-Parent DAGs & `--onto` Transplants

---

## 1. Git Merge and Git Conflicts

### 1.1 Beginner Intuition: Branches Are Just 41-Byte Pointers

In Git, a branch is **not** a folder copy of your code. It is literally a 41-byte file inside `.git/refs/heads/<branch-name>` containing a 40-character SHA-1 commit hash plus a newline.

- Creating a branch (`git branch feature/rag`) writes one tiny file pointing to your current commit.
- `HEAD` points to whichever branch is currently checked out (`ref: refs/heads/main`).
- Merging brings the work from another branch pointer into your current branch.

---

### 1.2 Intermediate Mechanics: Fast-Forward vs 3-Way Merge Commit

#### Case A: Fast-Forward Merge (`--ff`)
If `main` has **not** received any new commits since `feature` branched off, `main` is a direct ancestor of `feature`. Git does not even need a merge commit — it simply slides the `main` pointer forward to `feature`'s tip!

```mermaid
flowchart LR
    subgraph Before["Before Fast-Forward Merge"]
        C1["C1 (root)"] --> C2["C2 (main)"]
        C2 --> C3["C3"]
        C3 --> C4["C4 (feature, HEAD)"]
    end

    subgraph After["After: git switch main && git merge feature"]
        D1["C1"] --> D2["C2"]
        D2 --> D3["C3"]
        D3 --> D4["C4 (main, feature, HEAD)"]
    end
```

- Force fast-forward only (fails cleanly if diverged): `git merge --ff-only feature`
- Force a merge commit even when fast-forward is possible (preserves feature grouping in history): `git merge --no-ff feature`

#### Case B: 3-Way Merge (`ort` Strategy)
When both `main` and `feature` have new commits since they diverged, a fast-forward is impossible. Git must perform a **3-way merge**:

1. Find the **Lowest Common Ancestor (LCA)** — the most recent commit shared by both branches (also called the *merge base*, found via `git merge-base main feature`).
2. Compare **three snapshots**:
   - **Base (`O`):** The common ancestor (`C2`)
   - **Ours (`A`):** Current `HEAD` (`C5` on `main`)
   - **Theirs (`B`):** Target branch (`C4` on `feature`)
3. Create a **Merge Commit (`M`)** with **two parents**: `parent[0] = C5` (ours) and `parent[1] = C4` (theirs).

```mermaid
flowchart LR
    C1["C1"] --> C2["C2 (LCA / Merge Base)"]
    C2 --> C3["C3"]
    C3 --> C4["C4 (feature - Theirs)"]
    C2 --> C5["C5 (main - Ours)"]
    C5 -->|"parent 0"| M["M (3-Way Merge Commit)"]
    C4 -->|"parent 1"| M
```

**Why 3-Way Merge Needs the Base (`O`) — Why 2-Way Fails:**
Suppose `Ours` has line `"timeout = 30"` and `Theirs` does *not* have that line. With only 2 files, Git wouldn't know whether `Ours` **added** the line or `Theirs` **deleted** it! Comparing both against `Base (O)` makes the intent unambiguous:
- If `O == Ours` and `Theirs` changed → silently take `Theirs`.
- If `O == Theirs` and `Ours` changed → silently take `Ours`.
- If `Ours` and `Theirs` both changed the **same line region differently** → **Merge Conflict!**

---

### 1.3 Very Advanced Internals: `ort`, Criss-Cross Virtual Bases, `zdiff3` & `git rerere`

#### 1. The `ort` Merge Engine (Default Since Git 2.34)
Git's modern merge strategy is **`ort`** (*Ostensibly Recursive's Twin*), replacing the older `recursive` engine.
- **Criss-Cross Merge Bases:** If two branches merged back and forth earlier, there can be *two* equally valid LCAs (`B1` and `B2`). `ort` recursively merges `B1` and `B2` in memory into a **virtual common ancestor**, then runs the 3-way merge against that virtual base.
- **Speed & Rename Detection:** `ort` skips unchanged directory subtrees in `O(changed_trees)` instead of flattening every file in huge monorepos, making large merges 10x–100x faster.

#### 2. Conflict Markers & `merge.conflictStyle = zdiff3`
Default Git conflict markers (`merge`) only show **Ours** and **Theirs**, hiding what the code originally looked like before either branch touched it:

```python
# Default style ("merge") - hides the original base!
<<<<<<< HEAD (Ours)
retry_limit = 5
=======
retry_limit = 10
>>>>>>> feature/backoff (Theirs)
```

Was `retry_limit` originally `3`, `5`, or didn't exist? Enable **`zdiff3`** ("zealous diff3") globally:

```bash
git config --global merge.conflictStyle zdiff3
```

Now Git inserts the `|||||||` section showing the **common ancestor**, while trimming common unchanged prefix/suffix lines inside the conflict block:

```python
<<<<<<< HEAD
retry_limit = 5
||||||| parent of a1b2c3d (Common Ancestor)
retry_limit = 3
=======
retry_limit = 10
>>>>>>> feature/backoff
```

Seeing `retry_limit = 3` in the ancestor immediately tells you both branches bumped the same default (`3 -> 5` vs `3 -> 10`), so choosing `10` (or refactoring) is obvious!

#### 3. Index Stage Slots During a Conflict
When a conflict occurs, `.git/index` pauses and stores up to three versions of the conflicted file under stage numbers `1`, `2`, `3`:

```bash
git ls-files -u                  # Inspect unmerged index stage slots:
# 100644 <sha_base>   1 config.py   (stage 1 = LCA Base)
# 100644 <sha_ours>   2 config.py   (stage 2 = HEAD / Ours)
# 100644 <sha_theirs> 3 config.py   (stage 3 = Incoming / Theirs)

# Quick resolution helpers (for binary files or wholesale replacement):
git checkout --ours -- config.py    # Take stage 2
git checkout --theirs -- config.py  # Take stage 3
git add config.py                   # Collapses stages 1-3 -> stage 0 (resolved)
```

> [!WARNING]
> **Careful with `--ours` / `--theirs` during `git rebase`!** During `git merge`, `--ours` is your current branch. During `git rebase`, Git checks out the *target base* first and replays your commits one by one, so `--ours` is the **upstream base** and `--theirs` is **your commit being replayed**! Always read the labels carefully.

#### 4. `git rerere`: Reuse Recorded Resolution
If you maintain a long-lived feature branch, rebase a 10-commit PR repeatedly, or test-merge branches daily, you end up fixing the **exact same conflict** over and over.

Enable **`rerere`**:
```bash
git config --global rerere.enabled true
```
**How it works internally:**
1. When a conflict occurs, Git normalizes the conflict hunk (stripping branch names) and hashes the pre-image into `.git/rr-cache/<conflict_hash>/preimage`.
2. When you resolve it and run `git add` / `git commit`, Git saves your exact post-resolution hunk as `postimage`.
3. The next time *any* merge, rebase, or cherry-pick hits an identical conflict `preimage`, Git automatically writes `postimage` into your working tree! (Git still leaves the file unstaged so you can verify and `git add` it.)

---

## 2. Git Diff and Stashing

### 2.1 Beginner Intuition: Comparing Any Two States

`git diff` answers: *"What changed between snapshot X and snapshot Y?"*
Without flags, `git diff` compares your **Working Tree** against your **Staging Index** (i.e., edits you have *not* `git add`ed yet).

---

### 2.2 Intermediate Mechanics: The Diff Matrix & Two-Dot (`..`) vs Three-Dot (`...`)

```mermaid
flowchart LR
    HEAD["HEAD (Last Commit)"]
    IDX["Staging Index (.git/index)"]
    WT["Working Tree (Disk)"]

    HEAD <-->|"git diff --staged (or --cached)"| IDX
    IDX <-->|"git diff (no args)"| WT
    HEAD <-->|"git diff HEAD"| WT
```

| Command | Left Side (`--- a/`) | Right Side (`+++ b/`) | Question Answered |
|---|---|---|---|
| `git diff` | Staging Index | Working Tree | What unstaged edits do I have? |
| `git diff --staged` | `HEAD` Commit | Staging Index | What will my next `git commit` contain? |
| `git diff HEAD` | `HEAD` Commit | Working Tree | Total uncommitted changes (staged + unstaged)? |
| `git diff main..feature` | Tip of `main` | Tip of `feature` | Direct snapshot difference between two commits |
| `git diff main...feature` | `merge-base(main, feature)` | Tip of `feature` | **What `feature` introduced since branching off `main`** |

#### Critical Distinction: `A..B` vs `A...B` in `git diff` vs `git log`!
Be careful — `..` and `...` mean **different things** in `git log` versus `git diff`:
- In **`git diff A..B`**: Direct difference between snapshot `A` and snapshot `B` (same as `git diff A B`). If `main` moved ahead while you worked on `feature`, `git diff main..feature` pollutes your diff with *reverted* changes from `main`!
- In **`git diff A...B`** (3 dots): Computes `git diff $(git merge-base A B) B`. This shows **only what `B` changed since it diverged from `A`** — this is exactly what GitHub Pull Requests display!

> [!TIP]
> **Power-User Diff Flags:**
> - `git diff --word-diff` — highlights inline word changes (awesome for Markdown/prompts/SQL).
> - `git diff --check` — exits non-zero if trailing whitespace or unresolved `<<<<<<<` conflict markers exist!
> - `git diff --diff-algorithm=histogram` — cleaner diffs on refactored blocks with repeated braces/imports (`git config --global diff.algorithm histogram`).

---

### 2.3 Stashing: Saving Work-In-Progress & Internal 3-Parent Commit Structure

Suppose you are half-way through refactoring `memory.py` (with both staged and unstaged changes, plus a brand-new untracked file `test_mem.py`) when an urgent production bug hits `main`. You aren't ready to commit dirty code.

```bash
# Stash tracked changes + untracked files (-u) with a descriptive label (-m)
git stash push -u -m "wip: refactor episodic memory retrieval"

# Inspect your stash stack
git stash list
# stash@{0}: On feat/memory: wip: refactor episodic memory retrieval
# stash@{1}: On main: quick experiment

# Preview diff inside a stash without applying it
git stash show -p stash@{0}
```

#### Very Advanced Internals: How `refs/stash` Really Works Under the Hood

A stash is **not** a magic hidden patch file! When you run `git stash push -u`, Git actually builds **commits** inside `.git/objects/` and updates `.git/refs/stash` (plus `.git/logs/refs/stash` so multiple stashes form a reflog stack!):

```mermaid
flowchart LR
    HEAD["C_HEAD (Current HEAD commit)"]
    IDX["I (Commit of Staged Index)"]
    UNT["U (Commit of Untracked Files, only with -u/-a)"]
    STASH["W / refs/stash (Merge Commit of Working Tree)"]

    IDX -->|"parent"| HEAD
    STASH -->|"parent 0 (HEAD)"| HEAD
    STASH -->|"parent 1 (Index)"| IDX
    STASH -.->|"parent 2 (Untracked if -u/-a)"| UNT
```

- **Without `-u`:** `W` (`refs/stash`) is a **2-parent commit**: `parent[0] = HEAD`, `parent[1] = Index`.
- **With `-u` / `-a`:** `W` (`refs/stash`) is a **3-parent commit**: `parent[0] = HEAD`, `parent[1] = Index`, `parent[2] = Untracked tree` (whose own parent list is empty `[]`).

Because a stash is just a commit DAG, you can even inspect it with `git log --graph --oneline refs/stash` or our [`inspect_git_internals.py`](code/inspect_git_internals.py) script!

#### `stash apply` vs `stash pop` vs `stash branch`

| Command | Applies Changes? | Removes from Stack? | When to Use |
|---|---|---|---|
| `git stash apply stash@{0}` | Yes | **No** | You want to apply the same WIP patch to multiple branches or stay safe |
| `git stash pop` | Yes | **Yes** (ONLY if merge succeeds without conflicts!) | Standard single-use resume; keeps stash if conflicts occur |
| `git stash apply --index` | Yes (restores staged state too!) | No | Preserves which changes were staged vs unstaged |
| `git stash branch fix-wip stash@{0}` | Yes, on a **new branch** at original `HEAD` | Yes (if checkout+apply succeed) | **Lifesaver when `main` diverged and `pop` causes messy conflicts!** |
| `git stash drop stash@{1}` | No | Yes | Delete a specific stash |

---

## 3. Git Rebase Is Not That Scary

### 3.1 Beginner Intuition: Moving Your Branch to a Newer Base

Suppose you branched `feature` off `main` at `C2`. While you built `C3` and `C4`, your teammates merged `C5` and `C6` into `main`.

You have two ways to incorporate `C5` and `C6`:
1. **`git merge main`**: Keeps history exactly as it happened, adding a merge commit `M`.
2. **`git rebase main`**: *"Pick up my commits `C3` and `C4`, temporarily set them aside, fast-forward `feature` to `C6`, and replay `C3` and `C4` one-by-one on top of `C6`."* Result: a clean, linear history!

```mermaid
flowchart LR
    subgraph Before["Before Rebase: feature branched at C2"]
        B1["C1"] --> B2["C2"]
        B2 --> B5["C5"]
        B5 --> B6["C6 (main)"]
        B2 --> B3["C3"]
        B3 --> B4["C4 (feature)"]
    end

    subgraph After["After: git switch feature && git rebase main"]
        A1["C1"] --> A2["C2"]
        A2 --> A5["C5"]
        A5 --> A6["C6 (main)"]
        A6 --> A3["C3' (New SHA!)"]
        A3 --> A4["C4' (feature, New SHA!)"]
    end
```

---

### 3.2 Intermediate Mechanics: Why New SHAs Are Generated & Interactive Rebase (`-i`)

Look closely at the diagram above: `C3` became **`C3'`** and `C4` became **`C4'`**.
Even if the patch diff inside `C3` is identical, `C3'` **must** get a completely new SHA-1 hash because:
1. Its `parent` header changed from `C2` to `C6`.
2. Its root `tree` SHA now includes the files from `C5` and `C6`.
3. Its `committer` timestamp updated to right now.

Remember: in a Merkle DAG, you never "edit" a commit — you create **new commit objects** and move the branch pointer (`refs/heads/feature`) to `C4'`. The old `C3` and `C4` stay in `.git/objects/` (reachable via `git reflog`) until GC expires them.

#### Interactive Rebase (`git rebase -i`) — Polishing Local History Before a PR

Before opening a Pull Request, clean up noisy `"wip"`, `"fix typo"`, `"forgot import"` commits:

```bash
git rebase -i HEAD~4
# Or rebase interactively against main:
git rebase -i main
```

Git opens your editor with a commit plan (ordered **oldest-to-newest**, top-to-bottom):

```text
pick 4a1b2c3 feat: add vector index loader
pick 8d9e0f1 wip: debug print statement
pick 1f2a3b4 fixup typo in docstring
pick 9c8d7e6 feat: expose cosine similarity threshold
```

| Command | Short | Behavior |
|---|---|---|
| **`pick`** | `p` | Keep commit as-is |
| **`reword`** | `r` | Keep code changes, pause to edit commit message |
| **`edit`** | `e` | Pause *after* applying commit so you can split it, edit files, or `git commit --amend` |
| **`squash`** | `s` | Meld changes into *previous* commit AND combine both commit messages |
| **`fixup`** | `f` | Meld changes into *previous* commit and **discard** this commit's message (`fixup -C` keeps this one's message instead) |
| **`drop`** | `d` | Delete this commit completely (or delete the line) |
| **`exec`** | `x` | Run a shell check after a commit (e.g., `x pytest -q`) — stops automatically if tests fail! |

> [!TIP]
> **Pro Workflow — `--autosquash`:** When you spot a bug in an earlier commit `4a1b2c3` while working, run:
> ```bash
> git commit --fixup 4a1b2c3
> git rebase -i --autosquash main
> ```
> Git automatically moves the fixup commit right beneath `4a1b2c3` and marks it `fixup`!

---

### 3.3 Very Advanced Mechanics: `git rebase --onto` Transplanting & Recovery

#### 1. Transplanting Sub-Branches with `git rebase --onto`
Suppose you branched `feat-ui` off `feat-api` (because `feat-ui` needed an endpoint from `feat-api`). Meanwhile, `feat-api` was **squash-merged** into `main` as `M_api`. Now `feat-ui` still carries the old un-squashed `feat-api` commits (`A1`, `A2`), causing bogus conflicts if you just run `git rebase main`!

**Solution:** Cut `feat-ui` at `feat-api` and graft *only* `U1` and `U2` onto `main`:

```bash
# Syntax: git rebase --onto <new-base> <exclusive-old-base> <branch-to-move>
git rebase --onto main feat-api feat-ui
```

```mermaid
flowchart LR
    subgraph Before["Before --onto: feat-ui sits on stale feat-api"]
        C1["C1"] --> M_API["M_api (main, squashed feat-api)"]
        C1 --> A1["A1"]
        A1 --> A2["A2 (feat-api)"]
        A2 --> U1["U1"]
        U1 --> U2["U2 (feat-ui)"]
    end

    subgraph After["After: git rebase --onto main feat-api feat-ui"]
        D1["C1"] --> DM["M_api (main)"]
        DM --> DU1["U1'"]
        DU1 --> DU2["U2' (feat-ui)"]
    end
```

#### 2. The Golden Rule of Public History

> [!CAUTION]
> **The Golden Rule of Rebasing:** **NEVER rebase commits that have already been pushed to a shared branch (`main`, `develop`, or a shared team branch) that other engineers have pulled!**
>
> **Why:** Rewriting commits creates new SHAs (`C3'` instead of `C3`). Your teammate's local branch still points to old `C3`. When they pull/merge, Git treats `C3` and `C3'` as two *independent* histories with identical changes, creating duplicated commits and painful merge conflicts.
> - **Safe to rebase:** Your own local commits, or your solo feature PR branch (before others base work on it).
> - **Never rebase:** `main`, `release/*`, or any branch where teammates are collaborating.

#### 3. Undoing a Bad Rebase (`ORIG_HEAD` and `git reflog`)

If a rebase goes sideways mid-way (too many conflicts):
```bash
git rebase --abort    # Instantly restores branch & working tree to pre-rebase state
```

What if you **finished** the rebase, realized 5 minutes later that you accidentally dropped a critical commit or mangled conflict resolution?
1. **Immediate Undo via `ORIG_HEAD`:**
   Before any destructive movement (`rebase`, `merge`, `reset`), Git saves the previous branch tip SHA in `.git/ORIG_HEAD`:
   ```bash
   git reset --hard ORIG_HEAD
   ```
   *(Caveat: `ORIG_HEAD` only holds ONE slot — the next merge/reset/rebase overwrites it.)*
2. **Always-Works Undo via `git reflog`:**
   ```bash
   git reflog show feat-ui
   # a4f91e2 feat-ui@{0}: rebase (finish): returning to refs/heads/feat-ui
   # 8b2c1d0 feat-ui@{1}: rebase (start): checkout main
   # 7e3d4f5 feat-ui@{2}: commit: add retry backoff   <-- Pre-rebase tip!

   git reset --hard feat-ui@{2}
   ```
   Just like that, `feat-ui` points straight back to `7e3d4f5` as if the rebase never happened!

---

> [!IMPORTANT]
> **Module 02 Checklist:**
> - [ ] Set `git config --global merge.conflictStyle zdiff3` and `git config --global rerere.enabled true`.
> - [ ] Know the difference between `git diff A..B` and `git diff A...B` (merge-base PR diff).
> - [ ] Understand why `refs/stash` is a 2-or-3-parent commit DAG and when `git stash branch` saves you.
> - [ ] Know `git rebase -i`, `git rebase --onto`, the Golden Rule of Public History, and `git reset --hard ORIG_HEAD` / `reflog`.
