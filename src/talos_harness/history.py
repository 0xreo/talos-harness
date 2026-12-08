import threading
import uuid
from pathlib import Path
from typing import Any


class ToolOutputSpiller:
    def __init__(self, tmp_dir: Path, max_chars: int = 10_000) -> None:
        self.tmp_dir = tmp_dir
        self.max_chars = max_chars
        self.created_files: list[Path] = []
        self._lock = threading.Lock()

    def cap(self, text: str, tool_name: str) -> str:
        if len(text) <= self.max_chars:
            return text

        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.tmp_dir / f"{tool_name}_{uuid.uuid4().hex[:6]}.txt"
        out_path.write_text(text, encoding="utf-8")
        with self._lock:
            self.created_files.append(out_path)

        return (
            f"{text[:self.max_chars]}\n\n"
            f"... [Output truncated at {self.max_chars} chars. Full output ({len(text)} chars) "
            f"saved to: {out_path}. "
            f"Use read_file or bash to inspect specific parts before this turn ends.]"
        )

    def cleanup(self) -> None:
        for path in self.created_files:
            path.unlink(missing_ok=True)
        self.created_files.clear()


def strip_old_tool_outputs(messages: list[dict[str, Any]], stub_chars: int = 300) -> None:
    user_idxs = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not user_idxs:
        return

    cutoff = user_idxs[-1]
    for msg in messages[:cutoff]:
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            if len(content) > stub_chars:
                msg["content"] = content[:stub_chars] + "\n... [stripped from earlier turn]"
