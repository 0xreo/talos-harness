import fnmatch
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from talos_harness.context import ContextManager
from talos_harness.sandbox import ShellInfo, run_sandboxed
from talos_harness.skills import Skill, SkillManager, read_skill
from talos_harness.todos import TodoItem, TodoManager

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
) -> str:
    if sandbox_enabled:
        return run_sandboxed(command, cwd, timeout=timeout, shell=shell)

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s"

    output = result.stdout
    if result.stderr:
        output = f"{output}\n{result.stderr}" if output else result.stderr

    if result.returncode != 0:
        return f"{output}\nExit code: {result.returncode}".strip()

    return output or "(no output)"


def _resolve_path(path: str, cwd: Path) -> Path:
    base = cwd.resolve()
    target = (base / path).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Path '{path}' is outside the workspace directory")
    return target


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
    matches: list[Path] = []
    for p in base.glob(pattern):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts if p.is_relative_to(root) else p.parts
        if any(part in IGNORE_DIRS for part in rel_parts):
            continue
        matches.append(p)

    if not matches:
        return "No matching files found."

    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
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
    files = [base] if base.is_file() else list(base.rglob("*"))
    hits: list[str] = []

    for f in files:
        if not f.is_file():
            continue
        rel_parts = f.relative_to(root).parts if f.is_relative_to(root) else f.parts
        if any(part in IGNORE_DIRS for part in rel_parts):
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


def write_file(
    path: str,
    content: str,
    cwd: Path,
    context: ContextManager | None = None,
) -> str:
    target = _resolve_path(path, cwd)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    if context is not None:
        context.record_file(target)
    return f"Wrote {len(content)} characters to {path}"


def str_replace(
    path: str,
    old_str: str,
    new_str: str,
    cwd: Path,
    allow_multi_edit: bool = False,
    context: ContextManager | None = None,
) -> str:
    target = _resolve_path(path, cwd)
    if not target.is_file():
        return f"Error: file not found: {path}"

    content = target.read_text(encoding="utf-8")
    count = content.count(old_str)

    if count == 0:
        return f"Error: old_str not found in {path}."
    if count > 1 and not allow_multi_edit:
        return (
            f"Error: old_str matched {count} times in {path}. "
            "Include more surrounding lines to make it unique, or set allow_multi_edit=True."
        )

    updated = content.replace(old_str, new_str)
    target.write_text(updated, encoding="utf-8")
    if context is not None:
        context.record_file(target)
    return f"Replaced {count} occurrence(s) in {path}."


def create_default_tools(
    workspace_dir: Path,
    context: ContextManager | None = None,
    sandbox_enabled: bool = True,
    shell: ShellInfo | None = None,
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
            },
            "required": ["command"],
        },
        fn=lambda command: run_shell(
            command,
            cwd=workspace_dir,
            sandbox_enabled=sandbox_enabled,
            shell=shell,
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

    return [bash_tool, read_file_tool, glob_tool, grep_tool, write_file_tool, str_replace_tool]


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


def create_skill_tool(skills: dict[str, Skill]) -> Tool:
    return Tool(
        name="read_skill",
        description="Load the full instructions for an available skill by name.",
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the skill to load.",
                },
            },
            "required": ["name"],
        },
        fn=lambda name: read_skill(name, skills),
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
