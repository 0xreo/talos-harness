import os
import platform
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SENSITIVE_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


@dataclass
class ShellInfo:
    name: str
    executable: str
    kind: str  # "posix", "powershell", or "cmd"


def _find_git_bash() -> str | None:
    git_exe = shutil.which("git")
    if git_exe:
        git_root = Path(git_exe).resolve().parent.parent
        for rel in ("bin/bash.exe", "usr/bin/bash.exe"):
            candidate = git_root / rel
            if candidate.is_file():
                return str(candidate)
    for fallback in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ):
        if Path(fallback).is_file():
            return fallback
    return None


def detect_shell(preferred: str = "auto") -> ShellInfo:
    if sys.platform != "win32":
        return ShellInfo("bash", shutil.which("bash") or "/bin/sh", "posix")

    if preferred == "git-bash":
        exe = _find_git_bash()
        if exe:
            return ShellInfo("git-bash", exe, "posix")
    elif preferred == "pwsh":
        exe = shutil.which("pwsh")
        if exe:
            return ShellInfo("pwsh", exe, "powershell")
    elif preferred == "powershell":
        exe = shutil.which("powershell")
        if exe:
            return ShellInfo("powershell", exe, "powershell")
    elif preferred == "cmd":
        return ShellInfo("cmd", shutil.which("cmd.exe") or "cmd.exe", "cmd")

    if git_bash := _find_git_bash():
        return ShellInfo("git-bash", git_bash, "posix")
    if pwsh := shutil.which("pwsh"):
        return ShellInfo("pwsh", pwsh, "powershell")
    if ps := shutil.which("powershell"):
        return ShellInfo("powershell", ps, "powershell")
    return ShellInfo("cmd", shutil.which("cmd.exe") or "cmd.exe", "cmd")


def _build_shell_argv(command: str, shell: ShellInfo) -> list[str]:
    if shell.kind == "posix":
        return [shell.executable, "-c", command]
    if shell.kind == "powershell":
        wrapped = f"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; {command}"
        return [shell.executable, "-NoProfile", "-NonInteractive", "-Command", wrapped]
    return [shell.executable, "/c", command]


def format_env_context(workspace_dir: Path, shell: ShellInfo) -> str:
    os_name = f"{platform.system()} {platform.release()}"
    hint = (
        "Use standard POSIX/bash syntax (note: paths are on Windows, forward slashes work)."
        if shell.kind == "posix" and sys.platform == "win32"
        else "Use PowerShell syntax (use `;` instead of `&&` if on Windows PowerShell 5.1)."
        if shell.kind == "powershell"
        else "Use standard POSIX/bash syntax."
    )
    return (
        f"Environment:\n"
        f"- OS: {os_name}\n"
        f"- Shell: {shell.name} ({shell.executable})\n"
        f"- Workspace: {workspace_dir.resolve().as_posix()}\n"
        f"- Shell guidance: {hint}"
    )


def _scrubbed_env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().endswith(SENSITIVE_SUFFIXES) and not k.upper().startswith("LLM_")
    }
    env["PYTHONUTF8"] = "1"
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    env["GIT_PAGER"] = "cat"
    env["MSYS_NO_PATHCONV"] = "1"
    return env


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
    shell: ShellInfo | None = None,
) -> str:
    env = _scrubbed_env()
    backend = detect_backend()
    active_shell = shell or detect_shell()

    if backend == "bwrap":
        argv = _build_bwrap_cmd(command, workspace_dir, allow_network=allow_network)
    else:
        argv = _build_shell_argv(command, active_shell)

    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(
        argv,
        cwd=workspace_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        **popen_kwargs,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.communicate()
        return f"Error: command timed out after {timeout}s and was terminated."

    output = stdout
    if stderr:
        output = f"{output}\n{stderr}" if output else stderr

    if proc.returncode != 0:
        return f"{output}\nExit code: {proc.returncode}".strip()

    return output or "(no output)"
