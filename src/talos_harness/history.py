import re
import time
import uuid
from pathlib import Path
from typing import Any


class ToolOutputSpiller:
    def __init__(self, tmp_dir: Path, max_chars: int = 10_000) -> None:
        self.tmp_dir = tmp_dir
        self.max_chars = max_chars

    def cap(self, text: str, tool_name: str) -> str:
        if len(text) <= self.max_chars:
            return text

        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.tmp_dir / f"{tool_name}_{uuid.uuid4().hex[:6]}.txt"
        out_path.write_text(text, encoding="utf-8")

        head_n = max(1, int(self.max_chars * 0.6))
        tail_n = max(0, self.max_chars - head_n)
        omitted = len(text) - (head_n + tail_n)
        snippet = (
            f"{text[:head_n]}\n\n... [{omitted} chars omitted] ...\n\n{text[-tail_n:]}"
            if tail_n > 0
            else text[:head_n]
        )
        return (
            f"{snippet}\n\n"
            f"... [Output truncated at {self.max_chars} chars. Full output ({len(text)} chars) "
            f"saved to: {out_path}. "
            f"Use read_file or bash to inspect specific parts before this turn ends.]"
        )


def sweep_expired_spills(tmp_dir: Path, max_age_days: int = 7) -> None:
    if not tmp_dir.is_dir():
        return
    cutoff = time.time() - max_age_days * 86400
    for p in tmp_dir.iterdir():
        if p.is_file():
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
            except OSError:
                pass


def strip_old_tool_outputs(messages: list[dict[str, Any]], stub_chars: int = 300) -> None:
    user_idxs = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not user_idxs:
        return

    cutoff = user_idxs[-1]
    for msg in messages[:cutoff]:
        role = msg.get("role")
        if role == "tool":
            content = msg.get("content", "")
            if len(content) > stub_chars:
                saved_match = re.search(r"saved to:\s*(.+?\.txt)(?=\s|\.)", content)
                saved_note = f"\n[Full output retained at: {saved_match.group(1).strip()}]" if saved_match else ""
                msg["content"] = content[:stub_chars] + saved_note + "\n... [stripped from earlier turn]"
        elif role == "user" and isinstance(msg.get("content"), list):
            cleaned_parts = []
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    cleaned_parts.append({"type": "text", "text": "[image omitted from earlier turn]"})
                else:
                    cleaned_parts.append(part)
            msg["content"] = cleaned_parts
