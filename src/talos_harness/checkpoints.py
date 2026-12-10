import os
import subprocess
import threading
from pathlib import Path
from typing import Any

_LOCKS_GUARD = threading.Lock()
_WORKSPACE_LOCKS: dict[str, threading.RLock] = {}


def _get_workspace_lock(workspace_dir: Path) -> threading.RLock:
    key = str(workspace_dir.resolve())
    with _LOCKS_GUARD:
        lock = _WORKSPACE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _WORKSPACE_LOCKS[key] = lock
        return lock

EXCLUDE_PATTERNS = """.git/
.talos/
.venv/
venv/
node_modules/
__pycache__/
dist/
build/
target/
*.pyc
.env
.env.*
"""


class CheckpointManager:
    def __init__(
        self,
        workspace_dir: Path,
        store_dir: Path | None = None,
        session_id: str | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.store_dir = (store_dir or (self.workspace_dir / ".talos" / "checkpoints.git")).resolve()
        self._lock = _get_workspace_lock(self.workspace_dir)
        self._index_file = (
            self.store_dir / f"index.{session_id}" if session_id else self.store_dir / "index"
        )

    def _git(self, *args: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
        cmd = [
            "git",
            "-c", "core.autocrlf=false",
            "-c", "core.safecrlf=false",
            "-c", "core.longpaths=true",
            "-c", "gc.auto=0",
            f"--git-dir={self.store_dir}",
            f"--work-tree={self.workspace_dir}",
            *args,
        ]
        env = {**os.environ, "GIT_INDEX_FILE": str(self._index_file)}
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr="git command timed out")

    def ensure_init(self) -> None:
        talos_dir = self.workspace_dir / ".talos"
        talos_dir.mkdir(parents=True, exist_ok=True)
        gi = talos_dir / ".gitignore"
        if not gi.exists():
            gi.write_text("*\n", encoding="utf-8")
        if not self.store_dir.exists():
            self.store_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "init", "--bare", str(self.store_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        exclude_file = self.store_dir / "info" / "exclude"
        exclude_file.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude_file.read_text(encoding="utf-8") if exclude_file.exists() else ""
        if ".talos/" not in existing:
            exclude_file.write_text(existing + "\n" + EXCLUDE_PATTERNS, encoding="utf-8")

    def is_safe_workspace(self) -> bool:
        home = Path.home().resolve()
        root = Path(self.workspace_dir.anchor)
        return self.workspace_dir != home and self.workspace_dir != root

    def snapshot(self) -> str:
        if not self.is_safe_workspace():
            return ""
        with self._lock:
            self.ensure_init()
            add_res = self._git("add", "-A")
            if add_res.returncode != 0:
                return ""
            wt_res = self._git("write-tree")
            if wt_res.returncode != 0:
                return ""
            return wt_res.stdout.strip()

    def restore(self, target_tree: str) -> dict[str, Any]:
        with self._lock:
            current_tree = self.snapshot()
            if not current_tree:
                return {
                    "restored": [],
                    "deleted": [],
                    "backup_sha": "",
                    "errors": ["Failed to snapshot current workspace before restore."],
                }
            if current_tree == target_tree:
                return {"restored": [], "deleted": [], "backup_sha": current_tree, "errors": []}

            diff = self._git(
                "diff", "--no-renames", "--name-status", "-z", target_tree, current_tree
            ).stdout

            parts = diff.split("\x00")
            deleted: list[str] = []
            to_restore: list[str] = []
            errors: list[str] = []

            i = 0
            while i + 1 < len(parts):
                status = parts[i]
                rel_path = parts[i + 1]
                i += 2
                if not status or not rel_path:
                    continue

                if status == "A":
                    target = self.workspace_dir / rel_path
                    if target.is_dir() and not target.is_symlink():
                        errors.append(f"Skipped non-empty/directory path during restore: {rel_path}")
                        continue
                    try:
                        target.unlink(missing_ok=True)
                    except OSError as e:
                        errors.append(f"Failed removing {rel_path}: {e}")
                        continue
                    parent = target.parent
                    while parent != self.workspace_dir and parent.is_dir():
                        try:
                            parent.rmdir()
                        except OSError:
                            break
                        parent = parent.parent
                    deleted.append(rel_path)
                else:
                    to_restore.append(rel_path)

            if to_restore:
                for start in range(0, len(to_restore), 50):
                    chunk = to_restore[start : start + 50]
                    res = self._git("checkout", target_tree, "--", *chunk)
                    if res.returncode != 0 and res.stderr.strip():
                        errors.append(res.stderr.strip())
            rt_res = self._git("read-tree", target_tree)
            if rt_res.returncode != 0 and rt_res.stderr.strip():
                errors.append(rt_res.stderr.strip())

            return {"restored": to_restore, "deleted": deleted, "backup_sha": current_tree, "errors": errors}

    def diff_stat(self, target_tree: str) -> str:
        current_tree = self.snapshot()
        if current_tree == target_tree:
            return "No file changes."
        return self._git("diff", "--stat", target_tree, current_tree).stdout.strip()
