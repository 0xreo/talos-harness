import base64
import fnmatch
import mimetypes
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from talos_harness.context import ContextManager
from talos_harness.diagnostics import check_file_diagnostics
from talos_harness.patch_tools import (
    apply_patch,
    extract_patch_paths,
    str_replace,
)
from talos_harness.path_utils import _format_diff_snippet, _resolve_path
from talos_harness.sandbox import BackgroundJobRegistry, ShellInfo, run_sandboxed, scrubbed_env
from talos_harness.skills import SkillManager
from talos_harness.todos import TodoItem, TodoManager
from talos_harness.web_tools import web_fetch, web_search

__all__ = [
    "IGNORE_DIRS",
    "Tool",
    "apply_patch",
    "create_default_tools",
    "create_read_skill_tool",
    "create_task_tool",
    "create_todo_tool",
    "extract_patch_paths",
    "glob_files",
    "grep_files",
    "read_file",
    "run_shell",
    "str_replace",
    "web_fetch",
    "web_search",
    "write_file",
]

IGNORE_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".talos", ".pytest_cache", ".mypy_cache", "dist", "build", ".next",
}


def _is_binary(path: Path) -> bool:
    with path.open("rb") as f:
        chunk = f.read(1024)
    return b"\x00" in chunk


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., str]
    read_only: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def run_shell(
    command: str,
    cwd: Path,
    timeout: int = 30,
    sandbox_enabled: bool = True,
    shell: ShellInfo | None = None,
    cancel_event: threading.Event | None = None,
    job_registry: BackgroundJobRegistry | None = None,
    background: bool = False,
) -> str:
    if sandbox_enabled:
        return run_sandboxed(
            command,
            cwd,
            timeout=timeout,
            shell=shell,
            cancel_event=cancel_event,
            job_registry=job_registry,
            background=background,
        )

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=scrubbed_env(),
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s"

    output = result.stdout
    if result.stderr:
        output = f"{output}\n{result.stderr}" if output else result.stderr

    if result.returncode != 0:
        return f"{output}\nExit code: {result.returncode}".strip()

    return output or "(no output)"


def write_file(
    path: str,
    content: str,
    cwd: Path,
    context: ContextManager | None = None,
) -> str:
    target = _resolve_path(path, cwd, for_write=True)
    if context is not None and target.is_file():
        if err := context.assert_fresh(target):
            return err
    raw_before = target.read_bytes() if target.is_file() else b""
    before = raw_before.decode("utf-8", errors="replace") if raw_before else ""
    nl = "\r\n" if b"\r\n" in raw_before else "\n"
    normalized = content.replace("\r\n", "\n").replace("\n", nl)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(normalized.encode("utf-8"))
    if context is not None:
        context.record_file(target)
    msg = f"Wrote {len(content)} characters to {path}"
    diff = _format_diff_snippet(path, before, content)
    diag = check_file_diagnostics(target)
    if diff:
        msg += diff
    if diag:
        msg += f"\n{diag}"
    return msg


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024


def read_file(
    path: str,
    cwd: Path,
    offset: int = 1,
    limit: int = 200,
    context: ContextManager | None = None,
) -> str:
    target = _resolve_path(path, cwd)
    if not target.is_file():
        return f"Error: file not found: {path}"
    if target.suffix.lower() in IMAGE_EXTS:
        size = target.stat().st_size
        if size > MAX_IMAGE_BYTES:
            return f"Error: image '{path}' exceeds {MAX_IMAGE_BYTES // (1024 * 1024)}MB limit."
        mime, _ = mimetypes.guess_type(target.name)
        mime = mime or "image/png"
        b64 = base64.b64encode(target.read_bytes()).decode("ascii")
        return f"__TALOS_IMAGE__:{mime}:{b64}:{path}"
    if _is_binary(target):
        return f"Error: {path} appears to be a binary file."

    text = target.read_text(encoding="utf-8", errors="replace")
    if context is not None:
        context.record_file(target)

    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return f"[{path}: empty file]"

    start = max(1, offset)
    chunk = lines[start - 1 : start - 1 + limit]
    end = start + len(chunk) - 1

    header = f"[{path}: lines {start}-{end} of {total}]"
    body = "\n".join(f"{lineno:4d} | {line}" for lineno, line in enumerate(chunk, start=start))
    footer = (
        f"\n... ({total - end} more lines. Call read_file with offset={end + 1} to continue.)"
        if end < total
        else ""
    )
    return f"{header}\n{body}{footer}"


def _compile_glob_regex(pat: str) -> re.Pattern[str]:
    parts: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        if pat[i : i + 3] == "**/":
            parts.append("(?:.+/)?")
            i += 3
        elif pat[i : i + 2] == "**":
            parts.append(".*")
            i += 2
        elif pat[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pat[i]))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def glob_files(
    pattern: str,
    cwd: Path,
    path: str = ".",
    max_results: int = 100,
) -> str:
    base = _resolve_path(path, cwd)
    if not base.is_dir():
        return f"Error: directory not found: {path}"

    root = cwd.resolve()
    pat = pattern.replace("\\", "/")
    while pat.startswith("./"):
        pat = pat[2:]
    pat_re = _compile_glob_regex(pat)
    top_only = "/" not in pat and "**" not in pat
    matches: list[Path] = []
    for dp, dns, fns in os.walk(base):
        if top_only:
            dns.clear()
        else:
            dns[:] = [d for d in dns if d not in IGNORE_DIRS]
        dp_path = Path(dp)
        for fn in fns:
            p = dp_path / fn
            rel_base = p.relative_to(base).as_posix()
            if pat_re.match(rel_base):
                matches.append(p)

    if not matches:
        return "No matching files found."

    def _safe_mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    matches.sort(key=_safe_mtime, reverse=True)
    extra = max(0, len(matches) - max_results)
    shown = [
        (p.relative_to(root) if p.is_relative_to(root) else p).as_posix()
        for p in matches[:max_results]
    ]
    if extra:
        shown.append(f"... and {extra} more files")
    return "\n".join(shown)


def grep_files(
    pattern: str,
    cwd: Path,
    path: str = ".",
    include: str | None = None,
    case_insensitive: bool = False,
    max_matches: int = 100,
) -> str:
    base = _resolve_path(path, cwd)
    if not base.exists():
        return f"Error: path not found: {path}"

    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [rg_bin, "--line-number", "--no-heading", "--color=never"]
        for d in sorted(IGNORE_DIRS):
            cmd += ["--glob", f"!{d}/**"]
        if case_insensitive:
            cmd.append("-i")
        if include:
            cmd += ["--glob", include]
        cmd += ["--", pattern, str(base)]

        try:
            res = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            return "Error: grep timed out after 15s"

        if res.returncode == 1:
            return "No matches found."
        if res.returncode not in (0, 1):
            return f"Error: {res.stderr.strip() or 'grep failed'}"

        lines = res.stdout.splitlines()
        if len(lines) > max_matches:
            return "\n".join(lines[:max_matches]) + f"\n... ({len(lines) - max_matches} more matches)"
        return "\n".join(lines) or "No matches found."

    flags = re.IGNORECASE if case_insensitive else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as e:
        return f"Error: invalid regex '{pattern}': {e}"

    root = cwd.resolve()
    files: list[Path] = []
    if base.is_file():
        files = [base]
    else:
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in IGNORE_DIRS]
            for fn in fns:
                files.append(Path(dp) / fn)
    hits: list[str] = []

    for f in files:
        if not f.is_file():
            continue
        if include and not fnmatch.fnmatch(f.name, include):
            continue
        if _is_binary(f):
            continue

        rel_str = (f.relative_to(root) if f.is_relative_to(root) else f).as_posix()
        for lineno, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if regex.search(line):
                hits.append(f"{rel_str}:{lineno}:{line}")
                if len(hits) >= max_matches:
                    return "\n".join(hits) + "\n... (match limit reached)"

    return "\n".join(hits) or "No matches found."


# Patching & web helpers live in patch_tools.py and web_tools.py (re-exported above).


def create_default_tools(
    workspace_dir: Path,
    context: ContextManager | None = None,
    sandbox_enabled: bool = True,
    shell: ShellInfo | None = None,
    job_registry: BackgroundJobRegistry | None = None,
    get_cancel_event: Callable[[], threading.Event | None] | None = None,
) -> list[Tool]:
    bash_tool = Tool(
        name="bash",
        description="Run a shell command in the workspace directory.",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                },
                "background": {
                    "type": "boolean",
                    "description": "Run command in the background and return a job_id immediately.",
                },
            },
            "required": ["command"],
        },
        fn=lambda command, background=False: run_shell(
            command,
            cwd=workspace_dir,
            sandbox_enabled=sandbox_enabled,
            shell=shell,
            cancel_event=get_cancel_event() if get_cancel_event else None,
            job_registry=job_registry,
            background=background,
        ),
    )

    read_file_tool = Tool(
        name="read_file",
        description="Read the contents of a file in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the workspace.",
                },
                "offset": {
                    "type": "integer",
                    "description": "1-based start line (default 1).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max lines to return (default 200).",
                },
            },
            "required": ["path"],
        },
        fn=lambda path, offset=1, limit=200: read_file(
            path, cwd=workspace_dir, offset=offset, limit=limit, context=context
        ),
        read_only=True,
    )

    glob_tool = Tool(
        name="glob",
        description="Find files matching a glob pattern, sorted by most recently modified.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern, e.g. '**/*.py'.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory to search in, relative to workspace (default '.').",
                },
            },
            "required": ["pattern"],
        },
        fn=lambda pattern, path=".": glob_files(pattern, cwd=workspace_dir, path=path),
        read_only=True,
    )

    grep_tool = Tool(
        name="grep",
        description="Search file contents using a regular expression.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression pattern to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory to search in (default '.').",
                },
                "include": {
                    "type": "string",
                    "description": "Optional glob filter, e.g. '*.py'.",
                },
                "case_insensitive": {
                    "type": "boolean",
                    "description": "Case-insensitive search (default false).",
                },
            },
            "required": ["pattern"],
        },
        fn=lambda pattern, path=".", include=None, case_insensitive=False: grep_files(
            pattern,
            cwd=workspace_dir,
            path=path,
            include=include,
            case_insensitive=case_insensitive,
        ),
        read_only=True,
    )

    write_file_tool = Tool(
        name="write_file",
        description="Write content to a file in the workspace, creating parent directories if needed.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the workspace.",
                },
                "content": {
                    "type": "string",
                    "description": "The full content to write to the file.",
                },
            },
            "required": ["path", "content"],
        },
        fn=lambda path, content: write_file(path, content, cwd=workspace_dir, context=context),
    )

    str_replace_tool = Tool(
        name="str_replace",
        description="Replace an exact string in a file in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the workspace.",
                },
                "old_str": {
                    "type": "string",
                    "description": "The exact text to replace.",
                },
                "new_str": {
                    "type": "string",
                    "description": "The replacement text.",
                },
                "allow_multi_edit": {
                    "type": "boolean",
                    "description": "Allow replacing multiple occurrences if old_str appears more than once.",
                },
            },
            "required": ["path", "old_str", "new_str"],
        },
        fn=lambda path, old_str, new_str, allow_multi_edit=False: str_replace(
            path,
            old_str,
            new_str,
            cwd=workspace_dir,
            allow_multi_edit=allow_multi_edit,
            context=context,
        ),
    )

    apply_patch_tool = Tool(
        name="apply_patch",
        description=(
            "Apply an atomic multi-file patch using '*** Begin Patch' / "
            "'*** Update File:' / '*** Add File:' / '*** Delete File:' / '*** End Patch'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "patch_text": {
                    "type": "string",
                    "description": "The full patch text.",
                },
            },
            "required": ["patch_text"],
        },
        fn=lambda patch_text: apply_patch(patch_text, cwd=workspace_dir, context=context),
    )

    web_fetch_tool = Tool(
        name="web_fetch",
        description="Fetch and extract readable text from an http/https URL.",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Target http/https URL."},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 12000)."},
            },
            "required": ["url"],
        },
        fn=lambda url, max_chars=12_000: web_fetch(url, max_chars=max_chars),
        read_only=True,
    )

    web_search_tool = Tool(
        name="web_search",
        description="Search the web and return matching titles and URLs.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
                "max_results": {"type": "integer", "description": "Max results (default 5)."},
            },
            "required": ["query"],
        },
        fn=lambda query, max_results=5: web_search(query, max_results=max_results),
        read_only=True,
    )

    tools = [
        bash_tool,
        read_file_tool,
        glob_tool,
        grep_tool,
        write_file_tool,
        str_replace_tool,
        apply_patch_tool,
        web_fetch_tool,
        web_search_tool,
    ]
    if job_registry is not None:
        tools.append(
            Tool(
                name="job_output",
                description="Inspect status and recent output of a background shell job.",
                parameters={
                    "type": "object",
                    "properties": {
                        "job_id": {
                            "type": "string",
                            "description": "The background job_id returned by bash.",
                        },
                    },
                    "required": ["job_id"],
                },
                fn=job_registry.get_output,
                read_only=True,
            )
        )
    return tools


def create_read_skill_tool(skill_manager: SkillManager) -> Tool:
    return Tool(
        name="read_skill",
        description=(
            "Load the full instructions and workflows for an available skill. "
            "Call this whenever a task matches one of the available skill descriptions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The exact name of the skill to load.",
                },
            },
            "required": ["name"],
        },
        fn=skill_manager.read_skill,
        read_only=True,
    )


def create_todo_tool(
    todo_manager: TodoManager,
    on_update: Callable[[list[TodoItem]], None] | None = None,
) -> Tool:
    def _write_todos(items: list[dict[str, Any]]) -> str:
        result = todo_manager.update(items)
        if not result.startswith("Error:") and on_update is not None:
            on_update(todo_manager.items)
        return result

    return Tool(
        name="write_todos",
        description="Replace the current task list. Use this for multi-step tasks to track progress.",
        parameters={
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "done"],
                            },
                        },
                        "required": ["content", "status"],
                    },
                },
            },
            "required": ["items"],
        },
        fn=_write_todos,
    )


def create_task_tool(runner_fn: Callable[[str], str]) -> Tool:
    return Tool(
        name="task",
        description=(
            "Delegate a self-contained codebase exploration or research question "
            "to an isolated read-only sub-agent. Returns only the final summary."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The exploration or research task for the sub-agent.",
                },
                "description": {
                    "type": "string",
                    "description": "Short 3-5 word label for the task.",
                },
            },
            "required": ["prompt"],
        },
        fn=lambda prompt, description="": runner_fn(prompt),
        read_only=True,
    )
