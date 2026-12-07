import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from talos_harness.context import ContextManager
from talos_harness.sandbox import run_sandboxed
from talos_harness.skills import Skill, read_skill
from talos_harness.todos import TodoItem, TodoManager


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., str]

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
) -> str:
    if sandbox_enabled:
        return run_sandboxed(command, cwd, timeout=timeout)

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


def read_file(path: str, cwd: Path, context: ContextManager | None = None) -> str:
    target = _resolve_path(path, cwd)
    if not target.is_file():
        return f"Error: file not found: {path}"

    text = target.read_text(encoding="utf-8", errors="replace")
    if context is not None:
        context.record_file(target)
    lines = text.splitlines()
    return "\n".join(f"{i}: {line}" for i, line in enumerate(lines, start=1))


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
        fn=lambda command: run_shell(command, cwd=workspace_dir, sandbox_enabled=sandbox_enabled),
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
            },
            "required": ["path"],
        },
        fn=lambda path: read_file(path, cwd=workspace_dir, context=context),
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

    return [bash_tool, read_file_tool, write_file_tool, str_replace_tool]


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
    )
