# Lesson 01: Git Internals, `.git` Anatomy, Merkle DAG Commits & Config Architecture

> **Module 15 — Git & GitHub Mastery**
> **Difficulty Progression:** Beginner Mental Models → Intermediate Commands & Schemas → Production Internals & Binary Formats

---

## 1. Introduction to the Git Series

### 1.1 Beginner Intuition: Why Version Control Exists & CVCS vs DVCS

Imagine writing a complex Python agent without version control. You end up with `agent_v1.py`, `agent_v2_final.py`, `agent_v2_final_ACTUALLY_FINAL.py`. Worse, when two engineers edit `agent.py` simultaneously, someone overwrites the other's work.

Version Control Systems (VCS) solve this by recording history as an auditable timeline. Historically, VCS evolved through two major architectures:

1. **CVCS (Centralized Version Control — e.g., CVS, Subversion / SVN, Perforce):**
   - One central server holds the entire repository history.
   - Developers check out only a *working copy* of the latest version.
   - Every commit, log query, diff against history, or branch creation requires a network round-trip to the central server.
   - **Single Point of Failure:** If the central server's disk dies without backups, the entire project history vanishes.
2. **DVCS (Distributed Version Control — e.g., Git, Mercurial):**
   - Every developer's `git clone` downloads the **entire repository history** (all commits, trees, blobs, and tags) to their local disk.
   - Committing, branching, diffing, and inspecting history happen at local SSD speed (`< 1 ms`), completely offline.
   - Any clone can act as a full backup of the project's history. "Origin" (like GitHub) is merely a social convention for a shared coordination remote, not a technical master node.

```mermaid
flowchart LR
    subgraph CVCS["Centralized VCS (SVN / Perforce)"]
        CS["Central Server (Full History DB)"]
        D1["Dev A (Working Copy Only)"]
        D2["Dev B (Working Copy Only)"]
        D1 <-->|"Network Required for Commit / Log / Branch"| CS
        D2 <-->|"Network Required for Commit / Log / Branch"| CS
    end

    subgraph DVCS["Distributed VCS (Git)"]
        GH["GitHub Remote (Full Repo Copy)"]
        L1["Dev A Local Repo (Full History + Working Tree)"]
        L2["Dev B Local Repo (Full History + Working Tree)"]
        L1 <-->|"Sync Only on Push / Fetch"| GH
        L2 <-->|"Sync Only on Push / Fetch"| GH
        L1 <-.->|"Optional Peer-to-Peer Fetch"| L2
    end
```

---

### 1.2 Intermediate Mechanics: Snapshot Graph vs Delta Storage

A common misconception is that Git stores file *diffs* (deltas) inside every commit. **It does not.**

- **Delta-Based VCS (SVN, CVS):** Stores Base File `v1` plus forward patches `Δ(v1→v2)`, `Δ(v2→v3)`, `Δ(v3→v4)`. To reconstruct `v4` (or check out a branch from 2 years ago), the system must sequentially apply potentially thousands of deltas.
- **Snapshot-Based VCS (Git):** Conceptually, every commit is a **full snapshot** of your entire project directory tree at that instant. If a file did *not* change between Commit 1 and Commit 2, Git does **not** copy the file again — Commit 2's directory tree simply points to the **exact same immutable object hash** stored during Commit 1!

```text
DELTA STORAGE (SVN / RCS style)
  Commit 1:  File A (full)     File B (full)     File C (full)
  Commit 2:  +ΔA1              (unchanged)       +ΔC1
  Commit 3:  +ΔA2              +ΔB1              (unchanged)
  --> Checking out Commit N requires walking & patching from Base + Δ1 + ... + ΔN

SNAPSHOT STORAGE (Git commit/tree model)
  Commit 1:  Tree1 ---> [ A_v1 ]   [ B_v1 ]   [ C_v1 ]
                           |          |          |
  Commit 2:  Tree2 ---> [ A_v2 ]   [ B_v1 ]   [ C_v2 ]   <-- B_v1 pointer reused!
                           |          |          |
  Commit 3:  Tree3 ---> [ A_v3 ]   [ B_v2 ]   [ C_v2 ]   <-- C_v2 pointer reused!
  --> Checking out ANY commit is O(files in snapshot), zero patch replay!
```

> [!TIP]
> **Why This Makes Git Branching Instant:** Creating a branch in SVN historically meant copying directories on a server. In Git, creating a branch writes a 41-byte text file containing a commit hash, and switching branches swaps files to match that commit's snapshot tree.

---

### 1.3 The Three-Tree Model: Working Tree, Staging Index, Local Repository

Git manages files across **three distinct trees** (plus remotes). Understanding which commands move bytes between which trees eliminates 90% of Git confusion:

1. **Working Tree (Working Directory):** Actual files checked out on your filesystem that your editor modifies.
2. **Staging Index (`.git/index`):** A binary cache representing the *proposed next commit snapshot*. It lets you craft clean, atomic commits (e.g., staging only 2 of 5 modified files, or even specific hunks with `git add -p`).
3. **Local Repository (`HEAD` / `.git/objects/`):** The permanent, immutable object database storing committed snapshots.

```mermaid
flowchart LR
    WT["1. Working Tree (Disk Files)"]
    IDX["2. Staging Index (.git/index)"]
    REPO["3. Local Repository (HEAD / .git/objects)"]

    WT -->|"git add <file>"| IDX
    IDX -->|"git commit"| REPO
    REPO -->|"git switch / git restore --source=HEAD"| WT
    REPO -->|"git restore --staged <file>"| IDX
    IDX -->|"git restore <file>"| WT
```

---

### 1.4 Very Advanced Internals: How Git Achieves O(1) Deduplication & Packfile Hybridization

At the logical object layer (`commit` → `tree` → `blob`), Git is purely snapshot-based and content-addressed: two identical files anywhere in history (even in completely unrelated directories or branches) hash to the same SHA and are stored **once**.

However, storing 50,000 slightly edited versions of a 1 MB source file as 50,000 independent snapshots would consume 50 GB. Therefore, Git separates **logical semantics** (immutable snapshots) from **physical storage optimization** (packfiles):
- Newly created objects start as **loose objects** (zlib-compressed full snapshots).
- Periodically (via `git gc` or during `git push`/`fetch`), Git bundles loose objects into `.pack` files that compute **binary deltas** across similar objects (even across different files/revisions) while preserving logical snapshot semantics. We unpack this binary mechanism in Section 4.

---

## 2. `git init` and the Hidden `.git/` Folder

### 2.1 Beginner Intuition: What `git init` Actually Does

When you run `git init` (or `git init --initial-branch=main`), Git does **not** contact any network service or create a database daemon. It simply creates a hidden directory named `.git/` in your project root. Delete `.git/`, and your folder stops being a Git repository; copy `.git/` elsewhere, and you copied the entire repository.

For servers that only receive pushes and never have files checked out for editing, `git init --bare repo.git` puts the contents of `.git/` directly at the top level without a Working Tree.

```mermaid
flowchart TB
    DOTGIT[".git/ Repository Root"]
    DOTGIT --> HEAD["HEAD (Current branch pointer or detached SHA)"]
    DOTGIT --> CONFIG["config (Repo-local settings & remotes)"]
    DOTGIT --> INDEX["index (Binary staging area cache)"]
    DOTGIT --> OBJ["objects/ (Content-addressed database)"]
    DOTGIT --> REFS["refs/ (Human-readable branch & tag pointers)"]
    DOTGIT --> HOOKS["hooks/ (Lifecycle automation scripts)"]
    DOTGIT --> INFO["info/ (exclude file & metadata)"]
    DOTGIT --> LOGS["logs/ (Reflog history of ref movements)"]

    OBJ --> FAN["xx/yyyy... (Loose zlib objects)"]
    OBJ --> PACK["pack/ (.pack data + .idx lookup)"]
    REFS --> RHEADS["heads/ (Local branches)"]
    REFS --> RTAGS["tags/ (Release markers)"]
    REFS --> RREM["remotes/ (Remote-tracking refs)"]
```

---

### 2.2 Intermediate Mechanics: Every Key File Inside `.git/`

#### 1. `.git/HEAD`
`HEAD` tells Git *"where you currently are"* — which commit will become the parent of your next `git commit`.
- **Attached (normal branch):** Contains a symbolic reference:
  ```text
  ref: refs/heads/main
  ```
- **Detached HEAD** (e.g., `git checkout v1.0.0` or `git checkout 7d0a8c8`): Contains a raw 40-character hex SHA-1:
  ```text
  7d0a8c8c5e3a...
  ```
  If you commit in detached `HEAD` state, `HEAD` moves forward, **no branch ref updates**, and switching away leaves that commit unreachable (until `git reflog` rescues it or `git gc` prunes it).

#### 2. `.git/objects/`
All Git content (`blob`, `tree`, `commit`, `tag`) lives here. To prevent filesystem directory bottlenecks when a repository has 100,000+ files in a single directory, Git uses the **first 2 hex characters** of the hash as a subdirectory (`256` buckets `00`–`ff`) and the **remaining 38 hex characters** as the filename:
```text
SHA-1: 7d0a8c8f12e4...
Path:  .git/objects/7d/0a8c8f12e4...
```

#### 3. `.git/refs/heads/` and `.git/refs/tags/`
Branches and tags are tiny plain-text files (40 hex chars + `\n` = **41 bytes**):
- `.git/refs/heads/main` → stores the tip commit SHA of `main`.
- Nested branch names like `feature/auth-v2` literally create nested directories: `.git/refs/heads/feature/auth-v2`.
- `.git/refs/tags/v1.0.0` → stores either a commit SHA (lightweight tag) or a `tag` object SHA (annotated tag).
- Once a repo accumulates many refs, `git pack-refs` consolidates them into a single sorted text file `.git/packed-refs` for fast scanning.

#### 4. `.git/hooks/`
Executable scripts invoked at specific Git lifecycle points:
- **Client-side hooks:** `pre-commit` (linters/tests before commit object is created), `prepare-commit-msg`, `commit-msg` (enforce Conventional Commits), `post-commit`, `pre-push`.
- **Server-side hooks:** `pre-receive`, `update` (per-branch ACL), `post-receive` (trigger CI/deploys).
- By default, `.git/hooks/*.sample` files are inert because of the `.sample` extension. Removing `.sample` and running `chmod +x` activates them.
- **Important Security/Team Caveat:** `.git/hooks/` is **not tracked or cloned** by Git! Teams share hooks safely by committing scripts to a tracked folder (e.g., `.githooks/`) and setting `git config core.hooksPath .githooks` (or using tools like `pre-commit`).

#### 5. `.git/info/exclude`
Works identically to `.gitignore` using the exact same glob patterns, **except it is never committed or shared**. Use `.git/info/exclude` for personal editor artifacts (e.g., `.vscode/`, `scratch_notes.md`) when you shouldn't pollute the shared `.gitignore`.

Ignore precedence order (highest to lowest):
1. Command-line flags (e.g., `git add -f`)
2. `.gitignore` in the same directory (then walking up toward repo root)
3. `.git/info/exclude`
4. Global excludes file (`core.excludesFile`, default `~/.config/git/ignore`)

---

### 2.3 Very Advanced Internals: Binary `.git/index` (`DIRC`) Format & Racy Git

The Staging Index (`.git/index`) is **not** text — it is a memory-mapped, network-byte-order (big-endian) binary structure designed so `git status` can scan 100,000 files in milliseconds without hashing every file on disk.

```text
+-------------------------------------------------------------------+
| 12-BYTE HEADER                                                    |
|   [4B] Signature: "DIRC" (0x44 0x49 0x52 0x43 = DirCache)         |
|   [4B] Format Version: 2, 3, or 4 (uint32 big-endian)             |
|   [4B] Number of Index Entries (uint32 big-endian)                |
+-------------------------------------------------------------------+
| ENTRY 1 (62 bytes fixed metadata + variable NUL-padded path)      |
|   [4B] ctime seconds       [4B] ctime nanoseconds                 |
|   [4B] mtime seconds       [4B] mtime nanoseconds                 |
|   [4B] dev                 [4B] ino                               |
|   [4B] mode (100644/100755/120000/160000)                         |
|   [4B] uid                 [4B] gid                               |
|   [4B] file_size (32-bit truncated)                               |
|   [20B] raw SHA-1 object ID of the staged blob                    |
|   [2B] flags:                                                     |
|        bit 15: assume-unchanged                                   |
|        bit 14: extended flag (v3+)                                |
|        bits 13-12: merge stage (0=normal, 1=base, 2=ours, 3=theirs)|
|        bits 11-0: path length (or 0xFFF if >= 4095)               |
|   [var] UTF-8 relative path + NUL padding to 8-byte boundary (v2/3)|
+-------------------------------------------------------------------+
| ENTRY 2 ... ENTRY N                                               |
+-------------------------------------------------------------------+
| OPTIONAL EXTENSIONS (e.g., "TREE" cache, "REUC" resolve-undo,     |
|                      "UNTR" untracked cache, "FSMN" fsmonitor)    |
+-------------------------------------------------------------------+
| [20B] Trailing SHA-1 checksum of all preceding bytes in index     |
+-------------------------------------------------------------------+
```

**How `git status` is so fast:**
Instead of re-reading and SHA-1 hashing every working tree file, Git runs `lstat()` on each tracked path and compares `(mtime, ctime, size, ino)` against the cached `.git/index` entry. If `stat` metadata matches, Git assumes the file is clean!

**Edge Case — The "Racy Git" Problem:**
What if a build script writes a file, runs `git add`, and *within the same filesystem timestamp tick* edits the file again to the exact same byte length? `mtime` and `size` match `.git/index`, threatening a silent missed edit! Git defends against this by checking whether `entry.mtime >= index_file.mtime`: if so, Git marks the entry as "racily clean" and forces a full byte-by-byte content check.

> [!IMPORTANT]
> Look at **bits 13–12 (merge stage)** in the index entry above! During a merge conflict, `.git/index` holds up to **three** entries for the *same* path simultaneously: stage `1` (common ancestor), stage `2` (ours/`HEAD`), and stage `3` (theirs). You cannot `git commit` until `git add` collapses stages 1–3 back into a single stage `0` entry.

---

## 3. Git Commits and Logs

### 3.1 Beginner Intuition: Commits as Linked Snapshots

A commit is a permanent checkpoint containing:
- **Who** authored and committed it (name, email, timestamp + timezone)
- **Why** it happened (commit message)
- **What** the whole repo looked like (`tree` pointer)
- **Where** it came from (`parent` pointer(s))

Because every commit points backward to its parent(s), Git history forms a **DAG (Directed Acyclic Graph)** — directed from child to parent, and acyclic because a commit's hash depends on its parent's hash, making cycles cryptographically impossible.

---

### 3.2 Intermediate Mechanics: The 4 Git Object Types (Merkle DAG)

Every object inside `.git/objects/` is one of four types:

| Object Type | Role | Contains |
|---|---|---|
| **`blob`** | Raw file bytes | File content only (**no filename**, no permissions, no timestamps) |
| **`tree`** | Directory listing | Sorted list of `[POSIX mode, filename, 20-byte SHA-1]` pointing to `blob`s or sub-`tree`s |
| **`commit`** | Version snapshot | `tree` SHA, 0+ `parent` SHAs, `author`, `committer`, blank line, message |
| **`tag`** (annotated) | Signed/annotated release | Target `object` SHA, `type`, `tag` name, `tagger`, message (+ optional GPG/SSH signature) |

```mermaid
flowchart TB
    TAG["tag: v1.0.0 (SHA: e4f1...)"] -->|"object"| C2
    MAIN["refs/heads/main"] -->|"points to"| C2

    C2["commit 7d0a8c8 (parent: 4dbf5d4)"] -->|"parent"| C1["commit 4dbf5d4 (ROOT)"]
    C2 -->|"tree"| RT2["root tree (v2)"]
    C1 -->|"tree"| RT1["root tree (v1)"]

    RT2 -->|"100644 README.md"| B_README["blob: README.md (SHARED!)"]
    RT2 -->|"40000 src"| ST2["tree: src (v2)"]
    ST2 -->|"100644 app.py"| B_APP2["blob: app.py v2"]

    RT1 -->|"100644 README.md"| B_README
    RT1 -->|"40000 src"| ST1["tree: src (v1)"]
    ST1 -->|"100644 app.py"| B_APP1["blob: app.py v1"]
```

Notice two critical properties of this **Merkle DAG**:
1. **Structural Sharing / Deduplication:** `README.md` did not change in Commit 2, so `RT2` points directly to the existing `B_README` blob.
2. **Cryptographic Tamper-Evidence:** If someone alters 1 byte inside `app.py v1`, `B_APP1`'s SHA changes → `ST1`'s SHA changes → `RT1`'s SHA changes → `C1`'s SHA changes → `C2`'s `parent` hash breaks! You cannot silently rewrite history without changing every downstream SHA.

#### Parent Pointers in Practice
- **Root commit:** 0 `parent` lines (the initial commit of a history).
- **Normal commit:** 1 `parent` line.
- **Merge commit:** 2 `parent` lines (`parent[0]` = branch you were on; `parent[1]` = branch you merged in).
- **Octopus merge:** 3+ `parent` lines (merging multiple branches at once).

---

### 3.3 Mastering `git log` Forensics & `git reflog`

Basic `git log` is noisy. Senior engineers rely on targeted flags:

```bash
# 1. Bird's-eye DAG topology across all branches & tags
git log --oneline --graph --decorate --all

# 2. Follow a single file even across renames/moves (`mv old.py new.py`)
git log --follow -p -- src/new_agent.py

# 3. Pickaxe (-S): Find commits where the COUNT of occurrences of a string changed
#    (Ideal for: "When was function `verify_token` added or deleted?")
git log -S "verify_token" --oneline

# 4. Regex Pickaxe (-G): Find commits whose DIFF PATCH matches a regex
#    (Ideal for: "When was any line touching `timeout=` modified?")
git log -G "timeout\s*=" -p

# 5. First-parent only: Ignore noisy feature-branch sub-commits; show only main integration steps
git log --first-parent --oneline main

# 6. Machine-readable custom formatting
git log -n 10 --pretty=format:"%h %ad | %an | %s" --date=short
```

#### `git reflog`: Your Local Time-Machine Safety Net

Every time a branch tip (`refs/heads/*`) or `HEAD` moves locally (commit, checkout, reset, rebase, amend, merge), Git appends an entry to `.git/logs/HEAD` and `.git/logs/refs/heads/<branch>`.

```bash
git reflog                 # Show movements of HEAD (HEAD@{0}, HEAD@{1}, ...)
git reflog show main       # Show movements specifically of `main`
```

Even if you ran `git reset --hard HEAD~5` or deleted a branch (`git branch -D feat`), the commit objects are **not immediately deleted** from `.git/objects/`! They remain reachable via reflog until:
- `gc.reflogExpire` (default **90 days** for reachable commits)
- `gc.reflogExpireUnreachable` (default **30 days** for orphaned/rebased commits)

To rescue lost work:
```bash
git reflog                          # Locate the SHA before the mistake, e.g., HEAD@{2} = a1b2c3d
git switch -c rescue-branch a1b2c3d # Re-attach a branch pointer to it
```

> [!WARNING]
> **Reflogs are strictly local!** They are never pushed to GitHub and do not exist in fresh clones. If you delete uncommitted working-tree changes (`git reset --hard` on *un-added* files), `git reflog` cannot recover them because no `blob` was ever written to `.git/objects/`. (If you ran `git add` before resetting, the dangling `blob` *is* in `.git/objects/` and can be recovered via `git fsck --lost-found`!)

---

## 4. Git Internal Working & Config Architecture

### 4.1 Beginner Intuition: Content-Addressed Storage

Think of `.git/objects/` as a giant Python `dict[sha_hash, bytes]`. Instead of looking up data by *where* it sits ("file path X"), Git hashes the content itself to compute its storage key. If two files anywhere in the universe have identical content, they produce the exact same key.

---

### 4.2 Intermediate Mechanics: Object Framing, SHA-1/SHA-256 & Zlib Compression

Before hashing or storing any object, Git prepends a canonical ASCII header:

```text
Raw Object Byte Stream = "<type> <byte_length>\0<payload_bytes>"
```

Example for a file containing `"hello\n"` (6 bytes):
```text
Header:  b"blob 6\x00"
Payload: b"hello\n"
Raw:     b"blob 6\x00hello\n"   (13 bytes total)
SHA-1:   hashlib.sha1(b"blob 6\x00hello\n").hexdigest()
         -> "ce013625030ba8dba906f756967f9e9ca394464a"
Stored:  .git/objects/ce/013625030ba8dba906f756967f9e9ca394464a
         containing zlib.compress(b"blob 6\x00hello\n")
```

You can verify this interactively with `git hash-object` or our pure-Python tool [`code/inspect_git_internals.py`](code/inspect_git_internals.py):
```bash
printf 'hello\n' | git hash-object --stdin
# ce013625030ba8dba906f756967f9e9ca394464a
```

#### SHA-1 vs SHA-256 (`--object-format=sha256`)
- **SHA-1 (default, 160-bit / 40 hex chars):** Demonstrated vulnerable to chosen-prefix collision attacks (2017 *SHAttered* PDF collision). Modern Git mitigates this at hash time via hardened SHA-1 (`sha1dc`, which detects collision-attack cryptanalysis patterns).
- **SHA-256 (`git init --object-format=sha256`, 256-bit / 64 hex chars):** Cryptographically collision-resistant; Git 2.45+ supports interoperability mapping tables, though GitHub and most ecosystems still default to SHA-1 repositories.

---

### 4.3 Very Advanced Internals: Packfiles (`.pack`/`.idx`), Delta Compression & `git gc`

Loose zlib objects work great for fast incremental commits, but scale poorly when a repo reaches 100,000 commits. Running `git gc` (Garbage Collection) triggers `git repack` + `git prune` + `git pack-refs`:

1. **Loose Objects → Packfiles (`.git/objects/pack/pack-<hash>.pack` + `.idx`):**
   - Git collects loose objects and sorts them using a heuristic key: **`(object_type, basename_hash, inverted_size)`**.
   - Why sort this way? Versions of the *same* file (`app.py`) end up adjacent in the sorted list, with the **largest/newest** version first!
   - Git runs a **sliding window** (default `pack.window = 10`, max delta chain `pack.depth = 50`) comparing each object against its neighbors to compute compact binary diffs (`OBJ_OFS_DELTA` pointing to a byte offset within the same pack, or `OBJ_REF_DELTA` pointing to a base SHA).
   - **Why newest-first?** Users almost always check out recent commits (`HEAD`). Storing the newest revision as a full base object and older revisions as reverse deltas makes modern checkouts `O(1)` while compressing history by **10x–50x**.

```text
.idx (Pack Index File - v2)                 .pack (Pack Data File)
+-----------------------------------+       +----------------------------------+
| Magic: 0xff 't' 'O' 'c' | Ver: 2  |       | Header: "PACK" | Ver: 2 | Count  |
+-----------------------------------+       +----------------------------------+
| 256-entry Fan-out Table           |       | [Obj 1] commit (zlib compressed) |
|   fanout[0x7d] = cumulative count |       | [Obj 2] tree   (zlib compressed) |
|   (enables instant O(log N) range)|       | [Obj 3] blob v2 (FULL base)      |
+-----------------------------------+       | [Obj 4] OBJ_OFS_DELTA -> Obj 3   |
| Sorted 20-byte SHA-1 Table        | ----> |         (tiny diff for blob v1!) |
| 4-byte CRC32 Table                |       +----------------------------------+
| 4-byte (or 8-byte >2GiB) Offsets  |       | Trailing 20-byte Pack SHA-1      |
+-----------------------------------+       +----------------------------------+
```

2. **`git gc` & Pruning Safety Window:**
   - `git gc --auto` triggers automatically when loose objects exceed `gc.auto` (default ~6700) or packs exceed `gc.autoPackLimit` (default 50).
   - Unreachable objects are **not** immediately deleted by `git gc`; `git prune` respects `gc.pruneExpire` (default `2.weeks.ago`) so concurrent Git processes or recent mistakes aren't destroyed mid-flight.

---

### 4.4 Config Precedence (`system` → `global` → `local`) & Conditional `includeIf`

Git reads configuration from multiple scopes in strict precedence order (later scopes override earlier ones for single-valued keys; multi-valued keys like `remote.origin.fetch` accumulate):

| Precedence | Scope | Typical File Path | Use Case |
|---|---|---|---|
| 1 (Lowest) | **`--system`** | `/etc/gitconfig` (or Homebrew `/opt/homebrew/etc/gitconfig`) | Machine-wide sysadmin defaults, credential helpers |
| 2 | **`--global`** | `~/.gitconfig` or `~/.config/git/config` | Your personal defaults, aliases, editor, `pull.rebase`, `zdiff3` |
| 3 | **`--local`** | `<repo>/.git/config` | Repo remotes, branch tracking, repo-specific email |
| 4 | **`--worktree`** | `<repo>/.git/config.worktree` | Per-worktree overrides (when `extensions.worktreeConfig = true`) |
| 5 (Highest) | **CLI `-c` / Env** | `git -c user.email=...` / `GIT_AUTHOR_EMAIL` | Ephemeral CI/script overrides |

Inspect exact active values and *which file set them*:
```bash
git config --list --show-origin --show-scope
```

#### Conditional Profiles with `includeIf` (Work vs Personal Accounts)

Never accidentally commit to a company repository with your personal Gmail (or vice versa). Git supports conditional config includes based on directory path (`gitdir:`) or remote URL (`hasconfig:remote.*.url:`):

```ini
# ~/.gitconfig
[user]
    name = Ada Lovelace
    email = ada@personal.example.com

[init]
    defaultBranch = main

[merge]
    conflictStyle = zdiff3

[rerere]
    enabled = true

# Automatically override identity & SSH key for anything inside ~/work/
[includeIf "gitdir:~/work/"]
    path = ~/.gitconfig-work

# Or match by remote URL regardless of local folder path (Git 2.36+)
[includeIf "hasconfig:remote.*.url:git@github.com:acme-corp/**"]
    path = ~/.gitconfig-work
```

```ini
# ~/.gitconfig-work
[user]
    email = ada.lovelace@acmecorp.com
    signingkey = ~/.ssh/id_ed25519_work.pub

[core]
    sshCommand = "ssh -i ~/.ssh/id_ed25519_work -o IdentitiesOnly=yes"
```

> [!TIP]
> Note the trailing slash in `gitdir:~/work/` — Git automatically treats a trailing `/` as matching `~/work/**` recursively! Use `gitdir/i:` on macOS/Windows for case-insensitive matching.

---

## 5. Hands-On Verification Lab

Run the pure-Python Git internals inspector in [`code/inspect_git_internals.py`](code/inspect_git_internals.py) to watch Git object creation, zlib compression, binary tree serialization, SHA-1 verification, and commit DAG traversal in action:

```bash
# Run self-contained unit tests in an isolated temporary directory
python3 modules/15_git_and_github_mastery/code/inspect_git_internals.py --test

# Inspect any real local Git repository
python3 modules/15_git_and_github_mastery/code/inspect_git_internals.py --repo . --target HEAD --log 5
```

> [!IMPORTANT]
> **Module 01 Checklist:**
> - [ ] Can explain why Git stores **snapshots logically** (`commit`→`tree`→`blob`) and **deltas physically** (`.pack` files).
> - [ ] Know `.git/HEAD`, `.git/objects/xx/yyyy...`, `.git/refs/heads/`, `.git/index` stage bits (0–3), `.git/hooks/`, `.git/info/exclude`.
> - [ ] Use `git log --oneline --graph --decorate --all`, `--follow`, `-S`/`-G`, and `git reflog` confidently.
> - [ ] Configured `~/.gitconfig` with `includeIf` so work and personal identities never mix.
