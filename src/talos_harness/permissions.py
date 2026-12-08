import re
from typing import Any

SAFE_TOOLS = {"read_file", "read_skill", "glob", "grep", "write_todos", "write_file", "str_replace", "task"}

DENY_PATTERNS = [
    r"\brm\s+-rf\s+/(?:\s|$)",
    r"\bdel\s+/s\s+/q\s+[a-zA-Z]:\\",
    r"\bformat\s+",
    r"\bsudo\s+",
    r"\bshutdown\b",
]

ALLOW_PATTERNS = [
    r"^(?:dir|ls|pwd|cd)\b",
    r"^(?:echo|cat|type|Get-Content)\s+",
    r"^git\s+(?:status|diff|log)\b",
    r"^python\s+--version\b",
    r"^uv\s+run\s+pytest\b",
]


class PermissionManager:
    def __init__(self) -> None:
        self.session_allowed: set[str] = set()

    def allow_for_session(self, key: str) -> None:
        if key:
            self.session_allowed.add(key)

    def check(self, tool_name: str, args: dict[str, Any]) -> tuple[str, str]:
        if tool_name in SAFE_TOOLS or tool_name in self.session_allowed:
            return "allow", ""

        if tool_name != "bash":
            return "ask", f"Tool '{tool_name}' requires approval."

        command = str(args.get("command", "")).strip()
        for pattern in DENY_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return "deny", f"Blocked dangerous command: {command}"

        if command in self.session_allowed:
            return "allow", ""

        for pattern in ALLOW_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return "allow", ""

        return "ask", f"Shell command requires approval: {command}"
