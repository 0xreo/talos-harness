from dataclasses import dataclass
from typing import Any

VALID_STATUSES = {"pending", "in_progress", "done"}


@dataclass
class TodoItem:
    content: str
    status: str


class TodoManager:
    def __init__(self) -> None:
        self.items: list[TodoItem] = []

    def update(self, items: list[dict[str, Any]]) -> str:
        parsed: list[TodoItem] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                return f"Error: todo item {idx} must be an object."
            content = str(item.get("content", "")).strip()
            status = item.get("status", "")
            if not content:
                return f"Error: todo item {idx} has empty content."
            if not isinstance(status, str) or status not in VALID_STATUSES:
                return (
                    f"Error: invalid status '{status}' for '{content}'. "
                    "Must be 'pending', 'in_progress', or 'done'."
                )
            parsed.append(TodoItem(content=content, status=status))

        in_progress = sum(1 for t in parsed if t.status == "in_progress")
        if in_progress > 1:
            return "Error: at most one todo may be 'in_progress' at a time."

        self.items = parsed
        done = sum(1 for t in parsed if t.status == "done")
        pending = sum(1 for t in parsed if t.status == "pending")
        return (
            f"Updated {len(parsed)} todos "
            f"({done} done, {in_progress} in_progress, {pending} pending)."
        )

    def format_for_context(self) -> str | None:
        if not self.items:
            return None

        icons = {"done": "[x]", "in_progress": "[>]", "pending": "[ ]"}
        lines = [f"{icons[t.status]} {t.content}" for t in self.items]
        return "Current TODO list:\n" + "\n".join(lines)

    def clear(self) -> None:
        self.items.clear()
