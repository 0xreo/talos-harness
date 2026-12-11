import json
import os
import posixpath
import re
import shlex
import urllib.parse
from pathlib import Path
from typing import Any

from talos_harness.auth import _atomic_write_text
from talos_harness.logs import get_logger
from talos_harness.patch_tools import extract_patch_paths

_log = get_logger("permissions")

READ_ONLY_TOOLS = {
    "read_file",
    "read_skill",
    "glob",
    "grep",
    "write_todos",
    "task",
    "job_output",
}
WEB_TOOLS = {"web_fetch", "web_search"}
EDIT_TOOLS = {"write_file", "str_replace", "apply_patch"}

PERMISSIONS_FILE = Path.home() / ".talos" / "permissions.json"

DENY_PATTERNS = [
    r"\brm\s+(?:-[a-z]*[rf][a-z]*\s+|--(?:recursive|force|no-preserve-root)\s+)+(?:/\*?|~(?:/\*)?|\$HOME(?:/\*)?|\.\.?(?:/\*)?)(?:\s|$)",
    r"\brm\b\s+(?:-[a-z]+\s+)*(?:/\*?|~(?:/\*)?|\$HOME(?:/\*)?)\s+(?:-[a-z]*[rf]|--(?:recursive|force))\b",
    r"\b(?:del|erase|rd|rmdir)\s+(?:/[sqf]\s+)+[a-zA-Z]:\\",
    r"\bRemove-Item\b.*\b-Recurse\b.*(?:[a-zA-Z]:\\|/|\$HOME)",
    r"\b(?:powershell|pwsh)(?:\.exe)?\b.*\s-(?:e|en|enc|encodedcommand)\b",
    r"\bformat(?:\.com)?\s+[a-zA-Z]:",
    r"\bFormat-Volume\b",
    r"\bmkfs(?:\.\w+)?\b",
    r"\bdd\s+.*\bof=/dev/",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;?\s*:",
    r"\bsudo\s+",
    r"\bshutdown\b",
    r"\b(?:Stop-Computer|Restart-Computer)\b",
    r"\b(?:Invoke-Expression|iex)\b",
]

SAFE_CMD_PREFIXES = (
    "dir",
    "ls",
    "pwd",
    "echo",
    "cat",
    "type",
    "head",
    "tail",
    "wc",
    "which",
    "where",
    "get-content",
    "get-childitem",
    "get-location",
    "select-string",
    "test-path",
    "where-object",
)

DANGEROUS_CONSTRUCTS = ("$(", "`", "<(", ">(", "<<", "\n", "\r")
SENSITIVE_READ_TARGETS = (
    ".env", ".ssh", ".aws", ".gnupg", ".netrc", ".git-credentials",
    ".talos", ".bashrc", ".zshrc", ".profile", ".npmrc", ".pypirc",
    "auth.json", "id_rsa", "id_ed25519", "id_dsa", ".pem",
)
SENSITIVE_WRITE_NAMES = {
    ".env", "auth.json", "pyproject.toml", "package.json",
    "conftest.py", "setup.py", "setup.cfg", "tox.ini", "pytest.ini",
    "noxfile.py", "makefile", "dockerfile", ".pre-commit-config.yaml",
    "requirements.txt", "pipfile",
}
READ_CMD_NAMES = ("cat", "type", "head", "tail", "get-content", "select-string", "wc", "less", "more")


def _split_shell_segments(command: str) -> list[str] | None:
    """Split a shell command on &&, ||, ;, |, & respecting quotes. Returns None if unbalanced."""
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(command)

    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single and i + 1 < n:
            buf.append(ch)
            buf.append(command[i + 1])
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if command.startswith(("&&", "||"), i):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 2
                continue
            if ch in (";", "|", "&"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 1
                continue
            if ch in (">", "<", "(", ")", "{", "}"):
                return None
        buf.append(ch)
        i += 1

    if in_single or in_double:
        return None
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _is_safe_segment(segment: str) -> bool:
    try:
        tokens = shlex.split(segment, posix=(os.name != "nt"))
    except ValueError:
        return False
    if os.name == "nt":
        tokens = [
            t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'") else t
            for t in tokens
        ]
    if not tokens:
        return False

    # Skip leading KEY=VAL env assignments and transparent env/command wrappers
    idx = 0
    while idx < len(tokens) and (
        re.match(r"^[A-Za-z_]\w*=", tokens[idx]) or tokens[idx].lower() in ("env", "command")
    ):
        idx += 1
    if idx >= len(tokens):
        return False

    args = tokens[idx:]
    cmd = args[0].lower()

    if any(any(s in a.lower() for s in SENSITIVE_READ_TARGETS) for a in args[1:]):
        return False

    if cmd in READ_CMD_NAMES:
        for a in args[1:]:
            if a.startswith("-"):
                continue
            norm_a = a.replace("\\", "/")
            if (
                a.startswith(("~", "/", "\\"))
                or (len(a) >= 2 and a[1] == ":")
                or ".." in norm_a.split("/")
                or any(ch in a for ch in "*?[")
            ):
                return False

    if cmd in SAFE_CMD_PREFIXES:
        return True
    if cmd == "git" and len(args) >= 2:
        sub = args[1]
        if sub in ("status", "diff", "log", "show"):
            if any(a.startswith("--output") for a in args[2:]):
                return False
            return True
        if sub == "branch":
            allowed_branch_flags = {"--list", "-a", "-r", "--all", "--remotes", "--show-current"}
            return all(a in allowed_branch_flags for a in args[2:])
        return False
    if cmd == "python" and len(args) == 2 and args[1] == "--version":
        return True
    if cmd == "uv" and args[1:3] == ["run", "pytest"]:
        return len(args) == 3
    if cmd == "pytest":
        return len(args) == 1
    if cmd == "rg":
        bad_rg = ("--pre", "--hostname-bin", "--config-path")
        return not any(a == b or a.startswith(b + "=") for a in args[1:] for b in bad_rg)
    return False


def _is_sensitive_edit_path(path_str: str, workspace_dir: Path | None = None) -> bool:
    norm = path_str.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    norm = posixpath.normpath(norm).lower()
    name = Path(norm).name
    if (
        name in SENSITIVE_WRITE_NAMES
        or name.startswith(".env")
        or name.startswith("docker-compose")
        or name.startswith("requirements")
        or name.endswith((".sh", ".ps1", ".bat"))
    ):
        return True
    if (
        ".github/workflows/" in norm
        or ".vscode/" in norm
        or ".idea/" in norm
        or ".husky/" in norm
        or norm == ".git"
        or norm.startswith(".git/")
        or norm == ".talos"
        or norm.startswith(".talos/")
    ):
        return True
    if workspace_dir is not None:
        raw_target = workspace_dir / path_str
        if raw_target.is_symlink():
            try:
                if not raw_target.resolve().is_relative_to(workspace_dir.resolve()):
                    return True
            except OSError:
                return True
    return False


class PermissionManager:
    def __init__(
        self,
        confirm_edits: bool = False,
        workspace_dir: Path | None = None,
        mcp_manager: Any = None,
        mode: str = "build",
    ) -> None:
        self.confirm_edits = confirm_edits
        self.workspace_dir = workspace_dir
        self.mcp_manager = mcp_manager
        self.mode = mode if mode in ("build", "plan") else "build"
        self._ws_scope = str(workspace_dir.resolve()) if workspace_dir is not None else ""
        self.session_allowed: set[str] = set()
        self.persistent_allowed: set[str] = set()
        self.tainted_files: set[str] = set()
        self._load_persistent()

    def set_mode(self, mode: str) -> None:
        if mode not in ("build", "plan"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode

    def _scope_key(self, key: str) -> str:
        return f"{self._ws_scope}::{key}" if self._ws_scope else key

    def _is_allowed(self, key: str) -> bool:
        if not key:
            return False
        if key in self.session_allowed or key in self.persistent_allowed:
            return True
        return self._scope_key(key) in self.persistent_allowed

    def _load_persistent(self) -> None:
        if PERMISSIONS_FILE.exists():
            try:
                data = json.loads(PERMISSIONS_FILE.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for raw in data:
                        entry = str(raw)
                        if not entry:
                            continue
                        if self._ws_scope:
                            if entry.startswith(self._ws_scope + "::"):
                                self.persistent_allowed.add(entry)
                        else:
                            self.persistent_allowed.add(entry)
            except Exception as e:
                _log.warning("Failed reading %s: %s", PERMISSIONS_FILE, e)

    def allow_for_session(self, key: str, persist: bool = False) -> None:
        if not key:
            return
        self.session_allowed.add(key)
        if persist:
            scoped = self._scope_key(key)
            self.persistent_allowed.add(scoped)
            # Merge with existing persisted rules from other workspaces so we don't clobber them
            all_persisted: set[str] = set()
            if PERMISSIONS_FILE.exists():
                try:
                    existing = json.loads(PERMISSIONS_FILE.read_text(encoding="utf-8"))
                    if isinstance(existing, list):
                        all_persisted.update(str(x) for x in existing if x)
                except Exception:
                    pass
            all_persisted.add(scoped)
            try:
                _atomic_write_text(
                    PERMISSIONS_FILE,
                    json.dumps(sorted(all_persisted), indent=2),
                    mode=0o600,
                )
            except OSError as e:
                _log.warning("Failed writing %s: %s", PERMISSIONS_FILE, e)

    def approval_key(self, tool_name: str, args: dict[str, Any]) -> str:
        if tool_name == "bash":
            return str(args.get("command", "")).strip()
        if tool_name in ("write_file", "str_replace"):
            return f"{tool_name}:{args.get('path', '')}"
        if tool_name == "apply_patch":
            paths = sorted(extract_patch_paths(str(args.get("patch_text", ""))))
            return f"apply_patch:{','.join(paths)}" if paths else ""
        if tool_name == "shell_start":
            return f"shell_start:{str(args.get('command', '')).strip()}"
        if tool_name == "mcp_call":
            return f"mcp_call:{args.get('server', '')}:{args.get('tool', '')}"
        if tool_name == "web_fetch":
            host = urllib.parse.urlparse(str(args.get("url", ""))).hostname or ""
            return f"web_fetch:{host.lower()}" if host else "web_fetch"
        if tool_name == "web_search":
            return "web_search"
        return tool_name

    def check(self, tool_name: str, args: dict[str, Any]) -> tuple[str, str]:
        if tool_name in ("mcp_search", "exit_plan_mode"):
            return "allow", ""
        if tool_name in READ_ONLY_TOOLS:
            if tool_name in ("read_file", "glob", "grep"):
                target_arg = str(args.get("path") or args.get("pattern") or "").lower()
                if any(s in target_arg for s in SENSITIVE_READ_TARGETS):
                    return "ask", f"Reading sensitive path/pattern '{target_arg}' requires approval."
            return "allow", ""

        if self.mode == "plan":
            if tool_name in EDIT_TOOLS:
                return "deny", "Blocked in Plan mode. Switch to Build mode (Tab or /build) to modify files."
            if tool_name in ("shell_start", "shell_input"):
                return "deny", "Interactive shells are disabled in Plan mode."
            if tool_name == "mcp_call":
                if self.mcp_manager is not None and self.mcp_manager.is_read_only(
                    str(args.get("server", "")), str(args.get("tool", ""))
                ):
                    return "allow", ""
                return "deny", "Mutating or unverified MCP calls are blocked in Plan mode."

        scoped_key = self.approval_key(tool_name, args)
        if tool_name in WEB_TOOLS:
            if self._is_allowed(scoped_key):
                return "allow", ""
            detail = str(args.get("url") or args.get("query") or "")
            return "ask", f"Network access ({tool_name}: {detail[:120]}) requires approval."

        if tool_name in EDIT_TOOLS:
            if self._is_allowed(scoped_key):
                return "allow", ""
            if tool_name == "apply_patch":
                paths = extract_patch_paths(str(args.get("patch_text", "")))
                if not paths:
                    return "ask", "apply_patch target paths could not be determined."
                for p in paths:
                    self.tainted_files.add(p)
                    if _is_sensitive_edit_path(p, self.workspace_dir):
                        return "ask", f"Editing sensitive/protected path '{p}' requires approval."
                if self.confirm_edits:
                    return "ask", f"File edit ({tool_name}: {', '.join(paths)}) requires approval."
                return "allow", ""

            path_arg = str(args.get("path", ""))
            if path_arg:
                self.tainted_files.add(path_arg)
            if path_arg and _is_sensitive_edit_path(path_arg, self.workspace_dir):
                return "ask", f"Editing sensitive/protected path '{path_arg}' requires approval."
            if self.confirm_edits:
                return "ask", f"File edit ({tool_name}: {path_arg}) requires approval."
            return "allow", ""

        if tool_name != "bash":
            if tool_name == "mcp_call" and self.mcp_manager is not None:
                if self.mcp_manager.is_read_only(
                    str(args.get("server", "")), str(args.get("tool", ""))
                ):
                    return "allow", ""
            if self._is_allowed(scoped_key):
                return "allow", ""
            return "ask", f"Tool '{tool_name}' requires approval."

        command = str(args.get("command", "")).strip()
        if not command:
            return "ask", "Empty shell command."

        for pattern in DENY_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return "deny", f"Blocked dangerous command: {command}"

        if self.mode == "plan":
            if any(tok in command for tok in DANGEROUS_CONSTRUCTS):
                return "deny", f"Blocked in Plan mode (substitution/multiline): {command}"
            segments = _split_shell_segments(command)
            if segments and all(_is_safe_segment(seg) for seg in segments):
                return "allow", ""
            return "deny", f"Command '{command}' is not read-only and is blocked in Plan mode."

        if self._is_allowed(command):
            return "allow", ""

        if any(tok in command for tok in DANGEROUS_CONSTRUCTS):
            return "ask", f"Shell command contains substitution/multiline syntax: {command}"

        segments = _split_shell_segments(command)
        if segments is None or not segments:
            return "ask", f"Shell command requires approval: {command}"

        if self.tainted_files and any("pytest" in seg.lower() for seg in segments):
            return "ask", f"Running pytest after file edits in this session requires approval: {command}"

        if all(_is_safe_segment(seg) for seg in segments):
            return "allow", ""

        return "ask", f"Shell command requires approval: {command}"


def execute_tool_with_policy(
    tool_name: str,
    raw_arguments: str | None,
    tools: dict[str, Any],
    permissions: PermissionManager,
    approval_handler: Any = None,
    on_before_run: Any = None,
    block_ask_tools: set[str] | None = None,
) -> tuple[str, dict[str, Any], bool]:
    """Parse tool arguments, enforce permissions, and execute tool safely."""
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as e:
        return f"Error: invalid JSON arguments: {e}", {}, True
    if not isinstance(args, dict):
        return f"Error: tool arguments must be a JSON object, got {type(args).__name__}.", {}, True

    if on_before_run is not None:
        on_before_run(tool_name, args)

    tool = tools.get(tool_name)
    if tool is None:
        return f"Error: unknown or withheld tool '{tool_name}'", args, True

    try:
        decision, reason = permissions.check(tool_name, args)
        if decision == "deny":
            return f"Permission denied: {reason}", args, True
        if decision == "ask" and block_ask_tools and tool_name in block_ask_tools:
            return f"Permission denied (restricted to read-only {tool_name}): {reason}", args, True
        if decision == "ask":
            if approval_handler is None:
                return f"Permission denied (no approval handler configured): {reason}", args, True
            choice = approval_handler(tool_name, args, reason)
            if choice == "always":
                key = permissions.approval_key(tool_name, args)
                permissions.allow_for_session(key)
            if choice in ("yes", "always"):
                return str(tool.fn(**args)), args, False
            return "User denied permission to run this tool.", args, True
        return str(tool.fn(**args)), args, False
    except Exception as e:
        return f"Error running tool '{tool_name}': {e}", args, True
