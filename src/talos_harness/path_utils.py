import difflib
from pathlib import Path


def _resolve_path(path: str, cwd: Path, for_write: bool = False) -> Path:
    base = cwd.resolve()
    target = (base / path).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Path '{path}' is outside the workspace directory")
    if for_write:
        rel_parts = target.relative_to(base).parts
        if rel_parts and rel_parts[0] in (".git", ".talos"):
            raise ValueError(f"Refusing to write inside protected {rel_parts[0]} directory: '{path}'")
    return target


def _format_diff_snippet(path: str, before: str, after: str, max_lines: int = 35) -> str:
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return ""
    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + [f"... ({len(diff_lines) - max_lines} more diff lines)"]
    return "\n" + "\n".join(diff_lines)
