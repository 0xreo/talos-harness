import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from talos_harness.logs import get_logger

_log = get_logger("sandbox")
SENSITIVE_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PAT", "_CREDENTIALS")
SENSITIVE_EXACT_ENV = {
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "PGPASSWORD",
    "DATABASE_URL",
    "SSH_AUTH_SOCK",
    "GOOGLE_APPLICATION_CREDENTIALS",
}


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


def build_shell_argv(command: str, shell: ShellInfo) -> list[str]:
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


def scrubbed_env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().endswith(SENSITIVE_SUFFIXES)
        and not k.upper().startswith("LLM_")
        and k.upper() not in SENSITIVE_EXACT_ENV
    }
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    env["GIT_PAGER"] = "cat"
    env["MSYS_NO_PATHCONV"] = "1"
    env["RIPGREP_CONFIG_PATH"] = ""
    return env


def detect_backend() -> str:
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "bwrap"
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "seatbelt"
    if sys.platform == "win32":
        return "windows-job-env-only"
    return "env-only"


def _build_bwrap_cmd(
    command: str,
    workspace_dir: Path,
    allow_network: bool = False,
) -> list[str]:
    ws = str(workspace_dir.resolve())
    home = Path.home()
    cmd = [
        "bwrap",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--new-session",
        "--cap-drop", "ALL",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--bind", ws, ws,
        "--chdir", ws,
        "--die-with-parent",
    ]
    for secret_dir in (".ssh", ".aws", ".gnupg", ".config/gh", ".talos"):
        candidate = home / secret_dir
        if candidate.is_dir():
            cmd += ["--tmpfs", str(candidate)]
    auth_json = home / ".talos" / "auth.json"
    if auth_json.is_file():
        cmd += ["--ro-bind", "/dev/null", str(auth_json)]
    if (workspace_dir / ".git").exists():
        git_dir = str((workspace_dir / ".git").resolve())
        cmd += ["--ro-bind", git_dir, git_dir]
    if not allow_network:
        cmd.append("--unshare-net")
    cmd += ["bash", "-c", command]
    return cmd


def _build_seatbelt_cmd(
    command: str,
    workspace_dir: Path,
    allow_network: bool = False,
) -> list[str]:
    ws = str(workspace_dir.resolve()).replace('"', '\\"')
    home = Path.home()
    deny_rules = []
    for secret_dir in (".ssh", ".aws", ".gnupg", ".talos"):
        cand = str((home / secret_dir).resolve()).replace('"', '\\"')
        deny_rules.append(f'(deny file-read* (subpath "{cand}"))')
    net_rule = "(allow network*)" if allow_network else "(deny network*)"
    profile = (
        "(version 1) "
        "(deny default) "
        "(allow process*) "
        "(allow sysctl-read) "
        "(allow mach-lookup) "
        '(allow file-read* (subpath "/")) '
        f"{' '.join(deny_rules)} "
        f'(allow file-write* (subpath "{ws}") (subpath "/tmp") (subpath "/private/tmp") '
        '(literal "/dev/null") (regex #"^/dev/tty") (regex #"^/dev/fd/")) '
        f"{net_rule}"
    )
    return ["sandbox-exec", "-p", profile, "/bin/bash", "-c", command]


def _attach_win_job_object(pid: int) -> int | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        proc_handle = kernel32.OpenProcess(0x1F0FFF, False, pid)
        if proc_handle:
            kernel32.AssignProcessToJobObject(job, proc_handle)
            kernel32.CloseHandle(proc_handle)
        return int(job)
    except Exception as e:
        _log.debug("Job object attach failed: %s", e)
        return None


def _close_win_handle(handle: int | None) -> None:
    if handle is None or sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.kernel32.CloseHandle(handle)
    except Exception as e:
        _log.debug("Closing Windows handle failed: %s", e)


@dataclass
class BackgroundJob:
    job_id: str
    command: str
    pid: int
    proc: subprocess.Popen[str]
    log_path: Path
    started_at: float
    done: bool = False
    returncode: int | None = None
    announced: bool = False
    job_handle: int | None = None


class BackgroundJobRegistry:
    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self._jobs: dict[str, BackgroundJob] = {}
        self._lock = threading.Lock()

    def register(
        self,
        command: str,
        proc: subprocess.Popen[str],
        log_path: Path,
        job_handle: int | None = None,
    ) -> BackgroundJob:
        job_id = uuid.uuid4().hex[:6]
        job = BackgroundJob(
            job_id=job_id,
            command=command,
            pid=proc.pid,
            proc=proc,
            log_path=log_path,
            started_at=time.monotonic(),
            job_handle=job_handle,
        )
        with self._lock:
            self._jobs[job_id] = job

        def _watch() -> None:
            rc = proc.wait()
            with self._lock:
                job.done = True
                job.returncode = rc
                handle = job.job_handle
                job.job_handle = None
            _close_win_handle(handle)

        threading.Thread(target=_watch, daemon=True).start()
        return job

    def get_output(self, job_id: str, tail_chars: int = 4000) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return f"Error: unknown background job '{job_id}'."
        status = f"exited ({job.returncode})" if job.done else "running"
        text = ""
        truncated = False
        if job.log_path.exists():
            try:
                max_bytes = max(4096, tail_chars * 4)
                with job.log_path.open("rb") as lf:
                    lf.seek(0, os.SEEK_END)
                    size = lf.tell()
                    if size > max_bytes:
                        lf.seek(size - max_bytes)
                        truncated = True
                    else:
                        lf.seek(0)
                    text = lf.read().decode("utf-8", errors="replace")
            except OSError as e:
                _log.debug("Failed reading job log %s: %s", job.log_path, e)
        if len(text) > tail_chars:
            text = text[-tail_chars:]
            truncated = True
        if truncated and text:
            text = "...\n" + text
        return f"[job {job_id} | pid={job.pid} | {status}]\n{text or '(no output yet)'}"

    def format_completed_for_context(self) -> str | None:
        finished: list[BackgroundJob] = []
        with self._lock:
            for job in self._jobs.values():
                if job.done and not job.announced:
                    job.announced = True
                    finished.append(job)
        if not finished:
            return None
        lines = ["Background shell job(s) completed:"]
        for job in finished:
            lines.append(f"- job_id={job.job_id} exit={job.returncode} cmd={job.command!r} (log: {job.log_path})")
        return "\n".join(lines)

    def kill_all(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if not job.done and job.proc.poll() is None:
                kill_proc_tree(job.proc)
            with self._lock:
                handle = job.job_handle
                job.job_handle = None
            _close_win_handle(handle)


def kill_proc_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception as e:
        _log.debug("Process tree kill fallback for pid=%s: %s", proc.pid, e)
        try:
            proc.kill()
        except Exception as e2:
            _log.debug("Fallback proc.kill() failed for pid=%s: %s", proc.pid, e2)


def wrap_argv(
    command: str,
    workspace_dir: Path,
    shell: ShellInfo | None = None,
    allow_network: bool = False,
) -> list[str]:
    backend = detect_backend()
    active_shell = shell or detect_shell()
    if backend == "bwrap":
        return _build_bwrap_cmd(command, workspace_dir, allow_network=allow_network)
    if backend == "seatbelt":
        return _build_seatbelt_cmd(command, workspace_dir, allow_network=allow_network)
    return build_shell_argv(command, active_shell)


def run_sandboxed(
    command: str,
    workspace_dir: Path,
    timeout: int = 30,
    allow_network: bool = False,
    shell: ShellInfo | None = None,
    cancel_event: threading.Event | None = None,
    promote_on_timeout: bool = True,
    job_registry: BackgroundJobRegistry | None = None,
    background: bool = False,
) -> str:
    env = scrubbed_env()
    argv = wrap_argv(command, workspace_dir, shell=shell, allow_network=allow_network)

    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    log_dir = job_registry.log_dir if job_registry else workspace_dir / ".talos" / "tmp"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"shell_{uuid.uuid4().hex[:6]}.log"

    proc = subprocess.Popen(
        argv,
        cwd=workspace_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        **popen_kwargs,
    )
    job_handle = _attach_win_job_object(proc.pid) if sys.platform == "win32" else None

    chunks: deque[str] = deque(maxlen=200 if background else 50_000)
    chunks_lock = threading.Lock()

    def _pump() -> None:
        assert proc.stdout is not None
        with log_path.open("w", encoding="utf-8", errors="replace") as logf:
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                with chunks_lock:
                    chunks.append(line)

    pump_thread = threading.Thread(target=_pump, daemon=True)
    pump_thread.start()

    try:
        if background and job_registry is not None:
            time.sleep(0.15)
            job = job_registry.register(command, proc, log_path, job_handle=job_handle)
            job_handle = None
            return (
                f"Started background job {job.job_id} (pid={job.pid}). "
                f"Log: {log_path}. Use job_output(job_id='{job.job_id}') to inspect."
            )

        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                kill_proc_tree(proc)
                pump_thread.join(timeout=1.0)
                log_path.unlink(missing_ok=True)
                return "Command cancelled by user."
            if time.monotonic() >= deadline:
                if promote_on_timeout and job_registry is not None:
                    job = job_registry.register(command, proc, log_path, job_handle=job_handle)
                    job_handle = None
                    with chunks_lock:
                        preview = "".join(chunks)[-1500:]
                    return (
                        f"Command exceeded {timeout}s and moved to background "
                        f"(job_id={job.job_id}, pid={job.pid}). "
                        f"You will be notified when it completes.\nLog: {log_path}\n{preview}"
                    ).strip()
                kill_proc_tree(proc)
                pump_thread.join(timeout=1.0)
                log_path.unlink(missing_ok=True)
                return f"Error: command timed out after {timeout}s and was terminated."
            time.sleep(0.05)

        pump_thread.join(timeout=2.0)
        with chunks_lock:
            output = "".join(chunks).strip()
        log_path.unlink(missing_ok=True)

        if proc.returncode != 0:
            return f"{output}\nExit code: {proc.returncode}".strip()

        return output or "(no output)"
    finally:
        _close_win_handle(job_handle)
