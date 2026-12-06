import os
import shutil
import subprocess
import sys
from pathlib import Path

SENSITIVE_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


def _scrubbed_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if not k.upper().endswith(SENSITIVE_SUFFIXES) and not k.upper().startswith("LLM_")
    }


def detect_backend() -> str:
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "bwrap"
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "seatbelt"
    return "windows-env-only"


def _build_bwrap_cmd(
    command: str,
    workspace_dir: Path,
    allow_network: bool = False,
) -> list[str]:
    ws = str(workspace_dir.resolve())
    cmd = [
        "bwrap",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--bind", ws, ws,
        "--chdir", ws,
        "--die-with-parent",
    ]
    if (workspace_dir / ".git").exists():
        git_dir = str((workspace_dir / ".git").resolve())
        cmd += ["--ro-bind", git_dir, git_dir]
    if not allow_network:
        cmd.append("--unshare-net")
    cmd += ["bash", "-c", command]
    return cmd


def run_sandboxed(
    command: str,
    workspace_dir: Path,
    timeout: int = 30,
    allow_network: bool = False,
) -> str:
    env = _scrubbed_env()
    backend = detect_backend()

    try:
        if backend == "bwrap":
            result = subprocess.run(
                _build_bwrap_cmd(command, workspace_dir, allow_network=allow_network),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        else:
            result = subprocess.run(
                command,
                shell=True,
                cwd=workspace_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s"

    output = result.stdout
    if result.stderr:
        output = f"{output}\n{result.stderr}" if output else result.stderr

    if result.returncode != 0:
        return f"{output}\nExit code: {result.returncode}".strip()

    return output or "(no output)"
