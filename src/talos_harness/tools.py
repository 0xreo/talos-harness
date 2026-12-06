import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from talos_harness.skills import Skill, read_skill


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


def run_shell(command: str, cwd: Path, timeout: int = 30) -> str:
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


def read_file(path: str, cwd: Path) -> str:
    target = (cwd / path).resolve()
    if not target.is_file():
        return f"Error: file not found: {path}"

    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    return "\n".join(f"{i}: {line}" for i, line in enumerate(lines, start=1))


def create_default_tools(workspace_dir: Path) -> list[Tool]:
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
        fn=lambda command: run_shell(command, cwd=workspace_dir),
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
        fn=lambda path: read_file(path, cwd=workspace_dir),
    )

    return [bash_tool, read_file_tool]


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
