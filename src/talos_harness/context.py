import subprocess
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path


class ContextManager:
    def __init__(
        self,
        workspace_dir: Path,
        extra_providers: list[Callable[[], str | None]] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.seen_files: dict[Path, float] = {}
        self.extra_providers = extra_providers or []
        self._lock = threading.Lock()
        self._git_cache: tuple[float, str | None] | None = None

    def reset(self) -> None:
        with self._lock:
            self.seen_files.clear()
            self._git_cache = None

    def record_file(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved.is_file():
            mtime = resolved.stat().st_mtime
            with self._lock:
                self.seen_files[resolved] = mtime

    def check_stale_files(self) -> list[str]:
        stale: list[str] = []
        base = self.workspace_dir.resolve()

        with self._lock:
            items = list(self.seen_files.items())

        removed: list[Path] = []
        updated: dict[Path, float] = {}
        for path, recorded_mtime in items:
            if not path.is_file():
                removed.append(path)
                rel = path.relative_to(base) if path.is_relative_to(base) else path
                stale.append(str(rel))
                continue

            try:
                current_mtime = path.stat().st_mtime
            except OSError:
                continue
            if current_mtime != recorded_mtime:
                updated[path] = current_mtime
                rel = path.relative_to(base) if path.is_relative_to(base) else path
                stale.append(str(rel))

        if removed or updated:
            with self._lock:
                for p in removed:
                    self.seen_files.pop(p, None)
                self.seen_files.update(updated)

        return stale

    def assert_fresh(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        resolved = path.resolve()
        with self._lock:
            recorded = self.seen_files.get(resolved)
        if recorded is None:
            return f"Error: read {path.name} with read_file before editing it."
        try:
            if path.stat().st_mtime != recorded:
                return f"Error: {path.name} changed on disk since last read. Re-read {path.name} before editing."
        except OSError:
            pass
        return None

    def _get_git_info(self) -> str | None:
        now = time.monotonic()
        with self._lock:
            if self._git_cache is not None and (now - self._git_cache[0]) < 5.0:
                return self._git_cache[1]

        branch_info: str | None = None
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=self.workspace_dir,
                capture_output=True,
                text=True,
                timeout=3,
            )
            if result.returncode == 0:
                branch = result.stdout.strip()
                if branch:
                    branch_info = f"Git branch: {branch}"
        except (subprocess.SubprocessError, FileNotFoundError):
            branch_info = None

        with self._lock:
            self._git_cache = (now, branch_info)
        return branch_info

    def build_reminder(self) -> dict[str, str] | None:
        parts: list[str] = [f"Current date: {date.today().isoformat()}"]

        git_info = self._get_git_info()
        if git_info:
            parts.append(git_info)

        stale = self.check_stale_files()
        if stale:
            parts.append(
                "These files changed on disk since you last read them (re-read before editing): "
                + ", ".join(stale)
            )

        for provider in self.extra_providers:
            extra = provider()
            if extra:
                parts.append(extra)

        body = "\n".join(parts)
        return {"role": "user", "content": f"<system-reminder>\n{body}\n</system-reminder>"}


INSTRUCTION_CANDIDATES = (
    "TALOS.override.md",
    "TALOS.md",
    "AGENTS.override.md",
    "AGENTS.md",
    "CLAUDE.md",
)


def load_project_instructions(workspace_dir: Path, max_bytes: int = 16_384) -> str:
    ws = workspace_dir.resolve()
    chain: list[Path] = []
    cur = ws
    for _ in range(8):
        chain.append(cur)
        if (cur / ".git").exists():
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent

    chain.reverse()
    parts: list[str] = []
    used_bytes = 0

    for global_name in ("TALOS.md", "AGENTS.md"):
        gp = Path.home() / ".talos" / global_name
        try:
            if gp.is_file():
                txt = gp.read_text(encoding="utf-8", errors="replace").strip()
                if txt and used_bytes + len(txt.encode("utf-8")) <= max_bytes:
                    parts.append(f"# {gp}\n{txt}")
                    used_bytes += len(txt.encode("utf-8"))
        except OSError:
            pass

    for folder in chain:
        for fname in INSTRUCTION_CANDIDATES:
            cand = folder / fname
            if cand.is_file():
                try:
                    txt = cand.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    continue
                if not txt:
                    continue
                b_len = len(txt.encode("utf-8"))
                if used_bytes + b_len > max_bytes:
                    remaining = max(0, max_bytes - used_bytes)
                    if remaining > 100:
                        snippet = txt.encode("utf-8")[:remaining].decode("utf-8", errors="ignore")
                        parts.append(f"# {cand}\n{snippet}\n... [truncated]")
                    return "\n\n".join(parts)
                parts.append(f"# {cand}\n{txt}")
                used_bytes += b_len
                break

    return "\n\n".join(parts)
