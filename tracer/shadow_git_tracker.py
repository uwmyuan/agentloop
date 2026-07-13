"""
Shadow Git Tracker — lightweight file change tracking for agent workspaces.

Tracks every file change in a working directory using an invisible git repo
(similar to AgentLens's shadow_git module), enabling per-step changelog
generation without the agent knowing.

Usage:
    shadow = ShadowGit(work_dir="./workspaces/lp_trivial_D")
    shadow.snapshot("after_intent_parsing")
    shadow.snapshot("after_code_generation")
    changelog = shadow.per_step_changelog()
    diff = shadow.diff_since("abc123")
"""

from __future__ import annotations

import subprocess
import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


@dataclass
class FileChange:
    """A single file change in a snapshot."""
    commit: str
    action: str  # A=added, M=modified, D=deleted, R=renamed
    file: str
    message: str = ""


class ShadowGit:
    """
    Track file changes in a working directory using an invisible bare git repo.

    The shadow repo (.shadow_git/) lives inside the work directory but is
    configured as a bare repo with GIT_WORK_TREE pointing to the parent,
    making it completely invisible to normal git operations.

    Key features:
        - Snapshot: save current state of all files
        - diff_since: get unified diff between any two snapshots
        - per_step_changelog: list all file changes in chronological order
        - No agent knowledge: the agent's code never sees the shadow git
    """

    def __init__(
        self,
        work_dir: str,
        shadow_dir_name: str = ".shadow_git",
    ):
        self.work_dir = Path(work_dir).resolve()
        self.shadow_dir = self.work_dir / shadow_dir_name
        self._env = {
            **os.environ,
            "GIT_DIR": str(self.shadow_dir),
            "GIT_WORK_TREE": str(self.work_dir),
            "GIT_AUTHOR_NAME": "Shadow Git",
            "GIT_AUTHOR_EMAIL": "shadow@agentloop.local",
            "GIT_COMMITTER_NAME": "Shadow Git",
            "GIT_COMMITTER_EMAIL": "shadow@agentloop.local",
        }
        self._init_shadow_git()

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        """Run a git command in the shadow repo context."""
        return subprocess.run(
            ["git", *args],
            cwd=str(self.work_dir),
            env=self._env,
            capture_output=True,
            text=True,
            check=check,
        )

    def _init_shadow_git(self) -> None:
        """Initialize a bare git repo that tracks work_dir invisibly."""
        self.shadow_dir.mkdir(parents=True, exist_ok=True)
        if not (self.shadow_dir / "HEAD").exists():
            self._run("init", "--bare", str(self.shadow_dir))

    def snapshot(self, message: str = "auto-snapshot") -> bool:
        """
        Take a snapshot of the current work_dir state.

        All new/modified files are added and committed.
        Deleted files are also committed.

        Args:
            message: Commit message describing this snapshot

        Returns:
            True if a new commit was created, False if nothing changed
        """
        # Stage all changes (new + modified)
        self._run("add", "-A", check=False)

        # Check if there are staged changes
        status = self._run("status", "--porcelain", check=False)
        if not status.stdout.strip():
            return False  # Nothing to commit

        # Commit with timestamp-based unique message
        import time
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        full_message = f"{message} | {timestamp}"

        result = self._run(
            "commit",
            "--allow-empty",
            "-m", full_message,
            check=False,
        )
        if result.returncode != 0 and "nothing to commit" not in result.stderr.lower():
            # Non-empty failure — log but don't crash
            import warnings
            warnings.warn(f"Shadow git commit failed: {result.stderr}")

        return True

    def diff_since(self, commit_hash: str) -> str:
        """
        Get unified diff between a previous commit and current state.

        Args:
            commit_hash: The starting commit hash (not inclusive)

        Returns:
            Unified diff string, or empty string if no changes
        """
        result = self._run(
            "diff", commit_hash, "HEAD",
            check=False,
        )
        return result.stdout

    def diff_between(self, from_commit: str, to_commit: str) -> str:
        """Get unified diff between two specific commits."""
        result = self._run(
            "diff", from_commit, to_commit,
            check=False,
        )
        return result.stdout

    def per_step_changelog(self) -> list[FileChange]:
        """
        Get a chronological list of all file changes across all commits.

        Returns:
            List of FileChange objects ordered oldest to newest
        """
        result = self._run(
            "log",
            "--name-status",
            "--oneline",
            "--reverse",
            check=False,
        )
        if not result.stdout:
            return []

        changes: list[FileChange] = []
        current_commit = ""

        for line in result.stdout.strip().split("\n"):
            line = line.strip()
            if not line:
                continue

            # Detect commit lines (contain hash and message)
            if line and line.split()[0] not in ("A", "M", "D", "R", "T"):
                parts = line.split()
                if len(parts) >= 2:
                    current_commit = parts[0]
                    continue

            # Parse status lines
            if "\t" in line:
                parts = line.split("\t")
                if len(parts) >= 2:
                    action_raw = parts[0]
                    # Normalize action codes
                    action_map = {
                        "A": "added",
                        "M": "modified",
                        "D": "deleted",
                        "R": "renamed",
                        "T": "type_changed",
                    }
                    action = action_map.get(action_raw, action_raw)
                    file_path = parts[-1].strip()
                    changes.append(FileChange(
                        commit=current_commit,
                        action=action,
                        file=file_path,
                    ))

        return changes

    def last_commit(self) -> Optional[str]:
        """Get the hash of the most recent commit, or None if empty."""
        result = self._run("rev-parse", "HEAD", check=False)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return None

    def commit_count(self) -> int:
        """Count total number of snapshots taken."""
        result = self._run("rev-list", "--count", "HEAD", check=False)
        try:
            return int(result.stdout.strip())
        except ValueError:
            return 0

    def file_list_at_commit(self, commit_hash: str = "HEAD") -> list[str]:
        """List all files tracked at a given commit."""
        result = self._run(
            "ls-tree", "-r", "--name-only", commit_hash,
            check=False,
        )
        return [f for f in result.stdout.strip().split("\n") if f]
