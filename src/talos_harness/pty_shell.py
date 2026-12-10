import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from talos_harness.sandbox import build_shell_argv, detect_shell, kill_proc_tree, scrubbed_env


@dataclass
class InteractiveShell:
    shell_id: str
    command: str
    proc: subprocess.Popen[bytes]
    buffer: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    read_cursor: int = 0
    master_fd: int | None = None
    closed: bool = False


class InteractiveShellManager:
    def __init__(self, workspace_dir: Path, shell_pref: str = "auto") -> None:
        self.workspace_dir = workspace_dir
        self.shell_pref = shell_pref
        self._sessions: dict[str, InteractiveShell] = {}
        self._lock = threading.Lock()

    def start(self, command: str, yield_ms: int = 1500) -> str:
        shell_info = detect_shell(self.shell_pref)
        argv = build_shell_argv(command, shell_info)
        env = scrubbed_env()
        shell_id = uuid.uuid4().hex[:6]

        master_fd: int | None = None
        if sys.platform != "win32":
            import pty

            master_fd, slave_fd = pty.openpty()
            proc = subprocess.Popen(
                argv,
                cwd=self.workspace_dir,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env,
                start_new_session=True,
            )
            os.close(slave_fd)
        else:
            proc = subprocess.Popen(
                argv,
                cwd=self.workspace_dir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )

        sess = InteractiveShell(shell_id=shell_id, command=command, proc=proc, master_fd=master_fd)
        with self._lock:
            self._sessions[shell_id] = sess

        def _append_chunk(text: str) -> None:
            with sess.lock:
                sess.buffer.append(text)
                total = sum(len(x) for x in sess.buffer)
                while total > 512_000 and len(sess.buffer) > 1:
                    dropped = sess.buffer.pop(0)
                    total -= len(dropped)
                    sess.read_cursor = max(0, sess.read_cursor - len(dropped))

        def _reader() -> None:
            try:
                if master_fd is not None:
                    while True:
                        try:
                            chunk = os.read(master_fd, 4096)
                        except OSError:
                            break
                        if not chunk:
                            break
                        _append_chunk(chunk.decode("utf-8", errors="replace"))
                elif proc.stdout is not None:
                    read_fn = getattr(proc.stdout, "read1", proc.stdout.read)
                    while True:
                        chunk = read_fn(4096)
                        if not chunk:
                            break
                        _append_chunk(chunk.decode("utf-8", errors="replace"))
            finally:
                sess.closed = True

        threading.Thread(target=_reader, daemon=True).start()
        time.sleep(max(0.05, min(10.0, yield_ms / 1000.0)))
        return self._format_delta(sess)

    def send_input(self, shell_id: str, chars: str = "", yield_ms: int = 1000, close: bool = False) -> str:
        with self._lock:
            sess = self._sessions.get(shell_id)
        if sess is None:
            return f"Error: unknown interactive shell '{shell_id}'."

        if close:
            with self._lock:
                self._sessions.pop(shell_id, None)
            self._terminate(sess)
            return f"[shell {shell_id} closed]"

        if chars and sess.proc.poll() is None:
            data = chars.encode("utf-8")
            try:
                if sess.master_fd is not None:
                    os.write(sess.master_fd, data)
                elif sess.proc.stdin is not None:
                    sess.proc.stdin.write(data)
                    sess.proc.stdin.flush()
            except OSError as e:
                return f"Error writing to shell '{shell_id}': {e}"

        time.sleep(max(0.05, min(10.0, yield_ms / 1000.0)))
        return self._format_delta(sess)

    def _format_delta(self, sess: InteractiveShell) -> str:
        with sess.lock:
            full = "".join(sess.buffer)
            delta = full[sess.read_cursor :]
            sess.read_cursor = len(full)
        rc = sess.proc.poll()
        status = f"exited ({rc})" if rc is not None else "running"
        return f"[shell {sess.shell_id} | {status}]\n{delta or '(no new output)'}"

    def _terminate(self, sess: InteractiveShell) -> None:
        if sess.proc.poll() is None:
            kill_proc_tree(sess.proc)  # type: ignore[arg-type]
        if sess.master_fd is not None:
            try:
                os.close(sess.master_fd)
            except OSError:
                pass
            sess.master_fd = None

    def kill_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for s in sessions:
            self._terminate(s)
