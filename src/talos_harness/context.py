import subprocess
import threading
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

    def reset(self) -> None:
        with self._lock:
            self.seen_files.clear()

    def record_file(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved.is_file():
            mtime = resolved.stat().st_mtime
            with self._lock:
                self.seen_files[resolved] = mtime

    def check_stale_files(self) -> list[str]:
        stale: list[str] = []
        base = self.workspace_dir.resolve()

        for path, recorded_mtime in list(self.seen_files.items()):
            if not path.is_file():
                del self.seen_files[path]
                rel = path.relative_to(base) if path.is_relative_to(base) else path
                stale.append(str(rel))
                continue

            current_mtime = path.stat().st_mtime
            if current_mtime != recorded_mtime:
                self.seen_files[path] = current_mtime
                rel = path.relative_to(base) if path.is_relative_to(base) else path
                stale.append(str(rel))

        return stale

    def _get_git_info(self) -> str | None:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=self.workspace_dir,
                capture_output=True,
                text=True,
                timeout=3,
            )
        except (subprocess.SubprocessError, FileNotFoundError):
            return None

        if result.returncode == 0:
            branch = result.stdout.strip()
            if branch:
                return f"Git branch: {branch}"
        return None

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
