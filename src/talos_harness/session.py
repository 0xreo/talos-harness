import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def rewind(
    messages: list[dict[str, Any]],
    steps: int = 1,
    checkpoints: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    ckpts = list(checkpoints or [])
    if steps <= 0:
        return messages, ckpts, None
    user_idxs = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not user_idxs:
        return messages, ckpts, None

    drop_count = min(steps, len(user_idxs))
    cut_idx = user_idxs[-drop_count]
    target_tree_sha: str | None = None
    if len(ckpts) >= drop_count:
        target_tree_sha = ckpts[-drop_count].get("tree_sha")
        ckpts = ckpts[:-drop_count]

    return messages[:cut_idx], ckpts, target_tree_sha


class SessionStore:
    def __init__(self, sessions_dir: Path) -> None:
        self.sessions_dir = sessions_dir

    def _path(self, session_id: str) -> Path:
        return self.sessions_dir / f"{session_id}.json"

    def save(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        model: str,
        checkpoints: list[dict[str, Any]] | None = None,
    ) -> Path:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(session_id)
        now = datetime.now(timezone.utc).isoformat()

        created_at = now
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                created_at = existing.get("created_at", now)
            except (json.JSONDecodeError, OSError):
                pass

        data = {
            "id": session_id,
            "created_at": created_at,
            "updated_at": now,
            "model": model,
            "messages": messages,
            "checkpoints": checkpoints if checkpoints is not None else [],
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def load(self, session_id: str) -> dict[str, Any]:
        path = self._path(session_id)
        if not path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("checkpoints", [])
        return data

    def list_sessions(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.sessions_dir.is_dir():
            return []

        summaries: list[dict[str, Any]] = []
        for path in self.sessions_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue

            msgs = data.get("messages", [])
            user_msgs = [m for m in msgs if m.get("role") == "user"]
            preview = ""
            if user_msgs:
                preview = str(user_msgs[0].get("content", "")).splitlines()[0][:60]

            summaries.append({
                "id": data.get("id", path.stem),
                "updated_at": data.get("updated_at", ""),
                "turns": len(user_msgs),
                "preview": preview,
            })

        summaries.sort(key=lambda s: s["updated_at"], reverse=True)
        return summaries[:limit]

    def is_stale(self, session_data: dict[str, Any], max_age_minutes: int = 60) -> bool:
        updated_raw = session_data.get("updated_at")
        if not updated_raw:
            return True
        updated_at = datetime.fromisoformat(updated_raw)
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - updated_at > timedelta(minutes=max_age_minutes)
