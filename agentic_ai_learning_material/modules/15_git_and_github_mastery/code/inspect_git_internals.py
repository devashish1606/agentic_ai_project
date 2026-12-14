#!/usr/bin/env python3
"""Pure-Python Git Internals Inspector & Verification Lab.

Reads and verifies low-level `.git` repository structures using only the
Python standard library (`zlib`, `hashlib`, `pathlib`, `argparse`, `tempfile`):
  - Resolves `.git/HEAD` (symbolic refs and detached commit SHAs)
  - Resolves branch and tag refs under `.git/refs/` (plus `.git/packed-refs`)
  - Decompresses zlib loose objects from `.git/objects/xx/yyyy...`
  - Verifies SHA-1 integrity (`<type> <size>\\0<payload>`)
  - Parses `blob`, `tree` (binary 20-byte SHA-1 entries), `commit`, and `tag` objects
  - Walks commit DAGs and recursively dumps tree structures

Usage:
    python3 inspect_git_internals.py --test
    python3 inspect_git_internals.py --repo /path/to/repo --target HEAD --log 5
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class GitObjectError(Exception):
    """Base exception raised when parsing or validating Git internals."""


class Sha1MismatchError(GitObjectError):
    """Raised when a decompressed Git object's SHA-1 does not match its address."""


class ObjectNotFoundError(GitObjectError):
    """Raised when a requested loose object or ref cannot be located."""


@dataclass(frozen=True)
class TreeEntry:
    """Single entry inside a Git `tree` binary object."""

    mode: str
    name: str
    sha1: str

    @property
    def entry_type(self) -> str:
        """Infer Git object type from the stored POSIX mode string."""
        if self.mode == "40000" or self.mode == "040000":
            return "tree"
        if self.mode == "160000":
            return "commit"  # Git submodule (gitlink)
        return "blob"


@dataclass(frozen=True)
class CommitObject:
    """Parsed fields of a Git `commit` object."""

    sha1: str
    tree_sha1: str
    parents: Tuple[str, ...]
    author: str
    committer: str
    message: str
    extra_headers: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class TagObject:
    """Parsed fields of a Git annotated `tag` object."""

    sha1: str
    target_sha1: str
    target_type: str
    tag_name: str
    tagger: str
    message: str


@dataclass(frozen=True)
class RawGitObject:
    """Raw decompressed Git object with verified header and payload."""

    sha1: str
    obj_type: str
    size: int
    payload: bytes


def hash_git_object(obj_type: str, payload: bytes) -> Tuple[str, bytes]:
    """Build the canonical Git object byte stream and compute its SHA-1 digest.

    Git object format:
        b"<type> <decimal_byte_length>\\x00" + payload
    """
    if obj_type not in {"blob", "tree", "commit", "tag"}:
        raise GitObjectError(f"Unsupported Git object type: {obj_type!r}")
    header = f"{obj_type} {len(payload)}\0".encode("ascii")
    raw = header + payload
    sha1 = hashlib.sha1(raw).hexdigest()
    return sha1, raw


def write_loose_object(git_dir: Path, obj_type: str, payload: bytes) -> str:
    """Compress and persist a loose object into `.git/objects/xx/yyyy...`."""
    sha1, raw = hash_git_object(obj_type, payload)
    obj_dir = git_dir / "objects" / sha1[:2]
    obj_path = obj_dir / sha1[2:]
    obj_dir.mkdir(parents=True, exist_ok=True)
    if not obj_path.exists():
        compressed = zlib.compress(raw)
        obj_path.write_bytes(compressed)
    return sha1


def build_tree_payload(entries: List[TreeEntry]) -> bytes:
    """Serialize `TreeEntry` items into Git's binary tree payload format.

    Each entry is encoded as:
        b"<mode_without_leading_zero_for_dirs> <name>\\x00" + <20 raw SHA-1 bytes>

    Git requires tree entries to be sorted lexicographically by name, treating
    subtrees (`40000`) as if their name ended with `/`.
    """
    def sort_key(entry: TreeEntry) -> bytes:
        suffix = b"/" if entry.entry_type == "tree" else b""
        return entry.name.encode("utf-8") + suffix

    chunks: List[bytes] = []
    for entry in sorted(entries, key=sort_key):
        # Git stores directory mode as "40000" (no leading zero) inside tree objects.
        mode_str = "40000" if entry.mode in {"40000", "040000"} else entry.mode
        sha_bytes = bytes.fromhex(entry.sha1)
        if len(sha_bytes) != 20:
            raise GitObjectError(f"Invalid SHA-1 hex length for tree entry: {entry.sha1}")
        chunks.append(f"{mode_str} {entry.name}\0".encode("utf-8") + sha_bytes)
    return b"".join(chunks)


def build_commit_payload(
    tree_sha1: str,
    parents: List[str],
    author: str,
    committer: str,
    message: str,
) -> bytes:
    """Serialize a Git commit object payload."""
    lines = [f"tree {tree_sha1}"]
    for parent in parents:
        lines.append(f"parent {parent}")
    lines.append(f"author {author}")
    lines.append(f"committer {committer}")
    body = "\n".join(lines) + "\n\n" + message.rstrip("\n") + "\n"
    return body.encode("utf-8")


def build_tag_payload(
    target_sha1: str,
    target_type: str,
    tag_name: str,
    tagger: str,
    message: str,
) -> bytes:
    """Serialize an annotated Git tag object payload."""
    lines = [
        f"object {target_sha1}",
        f"type {target_type}",
        f"tag {tag_name}",
        f"tagger {tagger}",
    ]
    body = "\n".join(lines) + "\n\n" + message.rstrip("\n") + "\n"
    return body.encode("utf-8")


class GitRepositoryInspector:
    """Read-only inspector for `.git` directories (loose objects and refs)."""

    def __init__(self, repo_path: Path) -> None:
        self.repo_path = repo_path.resolve()
        self.git_dir = self._locate_git_dir(self.repo_path)

    @staticmethod
    def _locate_git_dir(path: Path) -> Path:
        """Accept either a working-tree root (containing `.git`) or `.git` itself."""
        if (path / "HEAD").is_file() and (path / "objects").is_dir():
            return path
        dot_git = path / ".git"
        if dot_git.is_dir():
            return dot_git
        if dot_git.is_file():
            # Support worktrees / submodules whose `.git` file contains `gitdir: <path>`
            content = dot_git.read_text(encoding="utf-8").strip()
            if content.startswith("gitdir:"):
                target = Path(content.split(":", 1)[1].strip())
                return target if target.is_absolute() else (path / target).resolve()
        raise GitObjectError(f"Not a valid Git repository: {path}")

    def read_head(self) -> Tuple[str, Optional[str], str]:
        """Parse `.git/HEAD`.

        Returns:
            (mode, ref_name_or_none, resolved_sha1)
            where `mode` is `"symbolic"` or `"detached"`.
        """
        head_file = self.git_dir / "HEAD"
        if not head_file.is_file():
            raise ObjectNotFoundError(f"Missing HEAD file at {head_file}")
        raw_head = head_file.read_text(encoding="utf-8").strip()
        if raw_head.startswith("ref: "):
            ref_path = raw_head[5:].strip()
            sha1 = self.resolve_ref(ref_path)
            return "symbolic", ref_path, sha1
        if len(raw_head) == 40 and all(c in "0123456789abcdef" for c in raw_head.lower()):
            return "detached", None, raw_head.lower()
        raise GitObjectError(f"Malformed HEAD contents: {raw_head!r}")

    def list_branches(self) -> Dict[str, str]:
        """Return `{branch_name: sha1}` from `.git/refs/heads/` and `packed-refs`."""
        branches: Dict[str, str] = {}
        packed = self._read_packed_refs()
        for ref, sha1 in packed.items():
            if ref.startswith("refs/heads/"):
                branches[ref[len("refs/heads/"):]] = sha1

        heads_dir = self.git_dir / "refs" / "heads"
        if heads_dir.is_dir():
            for path in sorted(heads_dir.rglob("*")):
                if path.is_file():
                    branch_name = path.relative_to(heads_dir).as_posix()
                    branches[branch_name] = path.read_text(encoding="utf-8").strip()
        return branches

    def list_tags(self) -> Dict[str, str]:
        """Return `{tag_name: sha1}` from `.git/refs/tags/` and `packed-refs`."""
        tags: Dict[str, str] = {}
        packed = self._read_packed_refs()
        for ref, sha1 in packed.items():
            if ref.startswith("refs/tags/"):
                tags[ref[len("refs/tags/"):]] = sha1

        tags_dir = self.git_dir / "refs" / "tags"
        if tags_dir.is_dir():
            for path in sorted(tags_dir.rglob("*")):
                if path.is_file():
                    tag_name = path.relative_to(tags_dir).as_posix()
                    tags[tag_name] = path.read_text(encoding="utf-8").strip()
        return tags

    def _read_packed_refs(self) -> Dict[str, str]:
        """Parse `.git/packed-refs` if present."""
        packed_file = self.git_dir / "packed-refs"
        refs: Dict[str, str] = {}
        if not packed_file.is_file():
            return refs
        for line in packed_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("^"):
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2:
                sha1, ref = parts
                refs[ref] = sha1
        return refs

    def resolve_ref(self, target: str) -> str:
        """Resolve `HEAD`, `refs/...`, a branch/tag shortname, or a full/prefix SHA-1."""
        if target == "HEAD":
            _, _, sha1 = self.read_head()
            return sha1

        # Exact loose ref path (e.g., refs/heads/main)
        candidate = self.git_dir / target
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()

        # Short branch or tag name
        for prefix in ("refs/heads/", "refs/tags/", "refs/remotes/"):
            p = self.git_dir / f"{prefix}{target}"
            if p.is_file():
                return p.read_text(encoding="utf-8").strip()

        packed = self._read_packed_refs()
        if target in packed:
            return packed[target]
        for prefix in ("refs/heads/", "refs/tags/", "refs/remotes/"):
            if f"{prefix}{target}" in packed:
                return packed[f"{prefix}{target}"]

        # Full 40-hex SHA-1
        lowered = target.lower()
        if len(lowered) == 40 and all(c in "0123456789abcdef" for c in lowered):
            return lowered

        # Abbreviated SHA-1 prefix (>= 4 chars)
        if 4 <= len(lowered) < 40 and all(c in "0123456789abcdef" for c in lowered):
            obj_dir = self.git_dir / "objects" / lowered[:2]
            if obj_dir.is_dir():
                matches = [
                    lowered[:2] + p.name
                    for p in obj_dir.iterdir()
                    if p.name.startswith(lowered[2:])
                ]
                if len(matches) == 1:
                    return matches[0]
                if len(matches) > 1:
                    raise GitObjectError(f"Ambiguous SHA-1 prefix {target!r}: {matches}")

        raise ObjectNotFoundError(f"Could not resolve target {target!r}")

    def read_object(self, sha1: str, verify_sha1: bool = True) -> RawGitObject:
        """Load, zlib-decompress, parse header, and verify SHA-1 of a loose object."""
        sha1 = sha1.lower()
        obj_path = self.git_dir / "objects" / sha1[:2] / sha1[2:]
        if not obj_path.is_file():
            raise ObjectNotFoundError(
                f"Loose object {sha1} not found at {obj_path}. "
                "(Note: packed objects require reading .pack/.idx files.)"
            )

        compressed = obj_path.read_bytes()
        try:
            raw = zlib.decompress(compressed)
        except zlib.error as exc:
            raise GitObjectError(f"zlib decompression failed for {sha1}: {exc}") from exc

        if verify_sha1:
            actual_sha1 = hashlib.sha1(raw).hexdigest()
            if actual_sha1 != sha1:
                raise Sha1MismatchError(
                    f"SHA-1 integrity check failed! Expected {sha1}, computed {actual_sha1}"
                )

        nul_idx = raw.find(b"\x00")
        if nul_idx == -1:
            raise GitObjectError(f"Malformed object {sha1}: missing NUL byte after header")

        header_bytes = raw[:nul_idx]
        payload = raw[nul_idx + 1:]
        try:
            obj_type, size_str = header_bytes.decode("ascii").split(" ", 1)
            declared_size = int(size_str)
        except ValueError as exc:
            raise GitObjectError(f"Malformed header in {sha1}: {header_bytes!r}") from exc

        if declared_size != len(payload):
            raise GitObjectError(
                f"Size mismatch in {sha1}: header says {declared_size}, actual {len(payload)}"
            )

        return RawGitObject(
            sha1=sha1,
            obj_type=obj_type,
            size=declared_size,
            payload=payload,
        )

    def parse_tree(self, sha1: str) -> List[TreeEntry]:
        """Parse a `tree` object's binary `[mode] [name]\\0[20-byte SHA]` records."""
        obj = self.read_object(sha1)
        if obj.obj_type != "tree":
            raise GitObjectError(f"Expected 'tree' for {sha1}, got {obj.obj_type!r}")

        data = obj.payload
        idx = 0
        entries: List[TreeEntry] = []
        while idx < len(data):
            space_idx = data.find(b" ", idx)
            if space_idx == -1:
                raise GitObjectError(f"Malformed tree {sha1}: missing space before filename")
            mode = data[idx:space_idx].decode("ascii")

            nul_idx = data.find(b"\x00", space_idx + 1)
            if nul_idx == -1:
                raise GitObjectError(f"Malformed tree {sha1}: missing NUL after filename")
            name = data[space_idx + 1:nul_idx].decode("utf-8", errors="replace")

            sha_start = nul_idx + 1
            sha_end = sha_start + 20
            if sha_end > len(data):
                raise GitObjectError(f"Malformed tree {sha1}: truncated 20-byte SHA-1")
            entry_sha1 = data[sha_start:sha_end].hex()
            entries.append(TreeEntry(mode=mode, name=name, sha1=entry_sha1))
            idx = sha_end
        return entries

    def parse_commit(self, sha1: str) -> CommitObject:
        """Parse a `commit` object's headers and commit message."""
        obj = self.read_object(sha1)
        if obj.obj_type != "commit":
            raise GitObjectError(f"Expected 'commit' for {sha1}, got {obj.obj_type!r}")

        text = obj.payload.decode("utf-8", errors="replace")
        header_block, _, message = text.partition("\n\n")

        tree_sha1 = ""
        parents: List[str] = []
        author = ""
        committer = ""
        extra: List[Tuple[str, str]] = []

        for line in header_block.splitlines():
            key, _, val = line.partition(" ")
            if key == "tree":
                tree_sha1 = val.strip()
            elif key == "parent":
                parents.append(val.strip())
            elif key == "author":
                author = val.strip()
            elif key == "committer":
                committer = val.strip()
            else:
                extra.append((key, val))

        return CommitObject(
            sha1=sha1,
            tree_sha1=tree_sha1,
            parents=tuple(parents),
            author=author,
            committer=committer,
            message=message.rstrip("\n"),
            extra_headers=tuple(extra),
        )

    def parse_tag(self, sha1: str) -> TagObject:
        """Parse an annotated `tag` object."""
        obj = self.read_object(sha1)
        if obj.obj_type != "tag":
            raise GitObjectError(f"Expected 'tag' for {sha1}, got {obj.obj_type!r}")

        text = obj.payload.decode("utf-8", errors="replace")
        header_block, _, message = text.partition("\n\n")

        target_sha1 = ""
        target_type = ""
        tag_name = ""
        tagger = ""

        for line in header_block.splitlines():
            key, _, val = line.partition(" ")
            if key == "object":
                target_sha1 = val.strip()
            elif key == "type":
                target_type = val.strip()
            elif key == "tag":
                tag_name = val.strip()
            elif key == "tagger":
                tagger = val.strip()

        return TagObject(
            sha1=sha1,
            target_sha1=target_sha1,
            target_type=target_type,
            tag_name=tag_name,
            tagger=tagger,
            message=message.rstrip("\n"),
        )

    def walk_commits(self, start_sha1: str, limit: int = 10) -> List[CommitObject]:
        """Follow first-parent pointers from `start_sha1` up to `limit` commits."""
        commits: List[CommitObject] = []
        current: Optional[str] = start_sha1
        seen = set()
        while current and len(commits) < limit and current not in seen:
            seen.add(current)
            obj = self.read_object(current)
            if obj.obj_type == "tag":
                tag = self.parse_tag(current)
                current = tag.target_sha1
                continue
            commit = self.parse_commit(current)
            commits.append(commit)
            current = commit.parents[0] if commit.parents else None
        return commits

    def dump_tree_recursive(self, tree_sha1: str, prefix: str = "") -> List[Tuple[str, TreeEntry]]:
        """Recursively list `(relative_path, TreeEntry)` for a tree object."""
        results: List[Tuple[str, TreeEntry]] = []
        for entry in self.parse_tree(tree_sha1):
            full_path = f"{prefix}{entry.name}"
            results.append((full_path, entry))
            if entry.entry_type == "tree":
                results.extend(self.dump_tree_recursive(entry.sha1, prefix=f"{full_path}/"))
        return results


def create_sample_git_repo(root: Path) -> Dict[str, str]:
    """Create a complete, valid `.git` repository fixture in pure Python.

    No `git` binary is invoked: this directly writes zlib-compressed `blob`,
    `tree`, `commit`, and `tag` objects plus `HEAD` and `refs/` files.
    """
    git_dir = root / ".git"
    for sub in ("objects", "refs/heads", "refs/tags", "hooks", "info"):
        (git_dir / sub).mkdir(parents=True, exist_ok=True)
    (git_dir / "info" / "exclude").write_text("*.pyc\n__pycache__/\n", encoding="utf-8")

    # Commit 1: README.md + src/app.py
    readme_v1 = b"# Agentic AI Lab\nVersion 1\n"
    app_v1 = b"def run() -> str:\n    return 'hello v1'\n"

    blob_readme_1 = write_loose_object(git_dir, "blob", readme_v1)
    blob_app_1 = write_loose_object(git_dir, "blob", app_v1)

    src_tree_1 = write_loose_object(
        git_dir,
        "tree",
        build_tree_payload([TreeEntry(mode="100644", name="app.py", sha1=blob_app_1)]),
    )
    root_tree_1 = write_loose_object(
        git_dir,
        "tree",
        build_tree_payload(
            [
                TreeEntry(mode="100644", name="README.md", sha1=blob_readme_1),
                TreeEntry(mode="40000", name="src", sha1=src_tree_1),
            ]
        ),
    )

    author_1 = "Ada Lovelace <ada@example.com> 1733400000 +0000"
    commit_1 = write_loose_object(
        git_dir,
        "commit",
        build_commit_payload(
            tree_sha1=root_tree_1,
            parents=[],
            author=author_1,
            committer=author_1,
            message="feat: initial project skeleton",
        ),
    )

    # Commit 2: update src/app.py (README.md blob is deduplicated / reused!)
    app_v2 = b"def run() -> str:\n    return 'hello v2'\n"
    blob_app_2 = write_loose_object(git_dir, "blob", app_v2)
    src_tree_2 = write_loose_object(
        git_dir,
        "tree",
        build_tree_payload([TreeEntry(mode="100644", name="app.py", sha1=blob_app_2)]),
    )
    root_tree_2 = write_loose_object(
        git_dir,
        "tree",
        build_tree_payload(
            [
                TreeEntry(mode="100644", name="README.md", sha1=blob_readme_1),
                TreeEntry(mode="40000", name="src", sha1=src_tree_2),
            ]
        ),
    )

    author_2 = "Ada Lovelace <ada@example.com> 1733403600 +0000"
    commit_2 = write_loose_object(
        git_dir,
        "commit",
        build_commit_payload(
            tree_sha1=root_tree_2,
            parents=[commit_1],
            author=author_2,
            committer=author_2,
            message="feat: upgrade app.py to v2",
        ),
    )

    # Annotated tag pointing to commit_2
    tag_v1 = write_loose_object(
        git_dir,
        "tag",
        build_tag_payload(
            target_sha1=commit_2,
            target_type="commit",
            tag_name="v1.0.0",
            tagger=author_2,
            message="Release v1.0.0",
        ),
    )

    # Write refs and HEAD (branch names with `/` map to nested directories under refs/heads/)
    (git_dir / "refs" / "heads" / "main").write_text(commit_2 + "\n", encoding="utf-8")
    feature_ref = git_dir / "refs" / "heads" / "feature" / "demo"
    feature_ref.parent.mkdir(parents=True, exist_ok=True)
    feature_ref.write_text(commit_1 + "\n", encoding="utf-8")
    (git_dir / "refs" / "tags" / "v1.0.0").write_text(tag_v1 + "\n", encoding="utf-8")
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    return {
        "blob_readme_1": blob_readme_1,
        "blob_app_1": blob_app_1,
        "blob_app_2": blob_app_2,
        "src_tree_1": src_tree_1,
        "root_tree_1": root_tree_1,
        "src_tree_2": src_tree_2,
        "root_tree_2": root_tree_2,
        "commit_1": commit_1,
        "commit_2": commit_2,
        "tag_v1": tag_v1,
    }


def run_self_tests() -> None:
    """Execute end-to-end self-tests in an isolated temporary directory."""
    print("Running inspect_git_internals.py self-tests...")

    with tempfile.TemporaryDirectory(prefix="git_internals_test_") as tmp_dir:
        repo_root = Path(tmp_dir)
        expected = create_sample_git_repo(repo_root)
        inspector = GitRepositoryInspector(repo_root)

        # 1. Verify HEAD & symbolic ref resolution
        mode, ref_name, head_sha = inspector.read_head()
        assert mode == "symbolic", f"Expected symbolic HEAD, got {mode}"
        assert ref_name == "refs/heads/main", f"Unexpected ref_name: {ref_name}"
        assert head_sha == expected["commit_2"], "HEAD did not resolve to commit_2"

        # 2. Verify branch & tag listing
        branches = inspector.list_branches()
        assert branches == {
            "feature/demo": expected["commit_1"],
            "main": expected["commit_2"],
        }, f"Unexpected branches: {branches}"

        tags = inspector.list_tags()
        assert tags == {"v1.0.0": expected["tag_v1"]}, f"Unexpected tags: {tags}"

        # 3. Verify abbreviated SHA-1 resolution
        short_sha = expected["blob_readme_1"][:7]
        assert inspector.resolve_ref(short_sha) == expected["blob_readme_1"]

        # 4. Verify blob hashing & zlib decompression
        blob_obj = inspector.read_object(expected["blob_app_2"])
        assert blob_obj.obj_type == "blob"
        assert blob_obj.payload == b"def run() -> str:\n    return 'hello v2'\n"
        recomputed_sha, _ = hash_git_object("blob", blob_obj.payload)
        assert recomputed_sha == expected["blob_app_2"]

        # 5. Verify commit DAG traversal & content-addressed deduplication
        history = inspector.walk_commits(head_sha, limit=10)
        assert [c.sha1 for c in history] == [expected["commit_2"], expected["commit_1"]]
        assert history[0].message == "feat: upgrade app.py to v2"
        assert history[1].parents == ()

        # Verify README.md blob SHA is identical across commit 1 and commit 2
        tree_1_entries = dict((p, e.sha1) for p, e in inspector.dump_tree_recursive(history[1].tree_sha1))
        tree_2_entries = dict((p, e.sha1) for p, e in inspector.dump_tree_recursive(history[0].tree_sha1))
        assert tree_1_entries["README.md"] == tree_2_entries["README.md"]
        assert tree_1_entries["src/app.py"] == expected["blob_app_1"]
        assert tree_2_entries["src/app.py"] == expected["blob_app_2"]

        # 6. Verify annotated tag parsing
        tag_obj = inspector.parse_tag(expected["tag_v1"])
        assert tag_obj.target_sha1 == expected["commit_2"]
        assert tag_obj.target_type == "commit"
        assert tag_obj.tag_name == "v1.0.0"

        # 7. Verify detached HEAD mode
        (repo_root / ".git" / "HEAD").write_text(expected["commit_1"] + "\n", encoding="utf-8")
        d_mode, d_ref, d_sha = inspector.read_head()
        assert d_mode == "detached" and d_ref is None and d_sha == expected["commit_1"]

        # 8. Verify SHA-1 tampering detection
        corrupt_path = (
            repo_root / ".git" / "objects" / expected["blob_app_1"][:2] / expected["blob_app_1"][2:]
        )
        tampered_raw = b"blob 7\x00corrupt"
        corrupt_path.write_bytes(zlib.compress(tampered_raw))
        try:
            inspector.read_object(expected["blob_app_1"], verify_sha1=True)
            raise AssertionError("Expected Sha1MismatchError on tampered object!")
        except Sha1MismatchError:
            pass

    print("ALL TESTS PASSED: HEAD, refs, zlib, SHA-1 integrity, tree binary, commit DAG, tag, tamper detection.")


def print_inspection_report(repo_path: Path, target: str, log_limit: int) -> None:
    """Print a human-readable inspection summary for a Git repository."""
    inspector = GitRepositoryInspector(repo_path)
    mode, ref_name, head_sha = inspector.read_head()

    print(f"Repository : {inspector.repo_path}")
    print(f"Git Dir    : {inspector.git_dir}")
    print(f"HEAD       : {mode} -> {ref_name or '(none)'} ({head_sha})")
    print("Branches   :")
    for name, sha in inspector.list_branches().items():
        print(f"  - {name}: {sha}")

    tags = inspector.list_tags()
    if tags:
        print("Tags       :")
        for name, sha in tags.items():
            print(f"  - {name}: {sha}")

    target_sha = inspector.resolve_ref(target)
    raw_obj = inspector.read_object(target_sha)
    print(f"\nTarget {target!r} -> {raw_obj.obj_type} {raw_obj.sha1} ({raw_obj.size} bytes)")

    if raw_obj.obj_type == "blob":
        preview = raw_obj.payload[:400].decode("utf-8", errors="replace")
        print("--- Blob Preview ---")
        print(preview)
    elif raw_obj.obj_type == "tree":
        print("--- Tree Entries ---")
        for path, entry in inspector.dump_tree_recursive(raw_obj.sha1):
            print(f"  {entry.mode:>6} {entry.entry_type:<6} {entry.sha1}  {path}")
    elif raw_obj.obj_type in {"commit", "tag"}:
        if raw_obj.obj_type == "tag":
            tag = inspector.parse_tag(raw_obj.sha1)
            print(f"Tag {tag.tag_name} -> {tag.target_type} {tag.target_sha1}: {tag.message}")
        commits = inspector.walk_commits(raw_obj.sha1, limit=log_limit)
        print(f"--- Commit Log (top {len(commits)}) ---")
        for c in commits:
            parents_str = ", ".join(p[:7] for p in c.parents) or "ROOT"
            first_line = c.message.splitlines()[0] if c.message else ""
            print(f"  * {c.sha1[:7]} (parents: {parents_str}) tree={c.tree_sha1[:7]} | {first_line}")
        if commits:
            print("--- Root Tree of Latest Commit ---")
            for path, entry in inspector.dump_tree_recursive(commits[0].tree_sha1):
                print(f"  {entry.mode:>6} {entry.entry_type:<6} {entry.sha1[:10]}  {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect low-level Git objects in pure Python.")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Path to Git repository")
    parser.add_argument("--target", type=str, default="HEAD", help="Ref or SHA-1 to inspect")
    parser.add_argument("--log", type=int, default=5, help="Max commits to walk")
    parser.add_argument("--test", action="store_true", help="Run built-in pure-Python self-tests")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return 0

    try:
        print_inspection_report(args.repo, args.target, args.log)
    except GitObjectError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
