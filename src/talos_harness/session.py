import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from talos_harness.auth import _atomic_write_text

PROJECTS_INDEX_FILE = Path.home() / ".talos" / "projects.json"


def _register_project_sessions_dir(sessions_dir: Path) -> None:
    """Record a project's .talos/sessions dir in the global index for ctrl+a all-projects."""
    try:
        resolved = str(sessions_dir.resolve())
        existing: list[str] = []
        if PROJECTS_INDEX_FILE.is_file():
            data = json.loads(PROJECTS_INDEX_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                existing = [str(p) for p in data if isinstance(p, str)]
        if resolved not in existing:
            existing.append(resolved)
            PROJECTS_INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(PROJECTS_INDEX_FILE, json.dumps(existing, indent=2))
    except Exception:
        pass


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def rewind_step(
    messages: list[dict[str, Any]],
    checkpoints: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    ckpts = list(checkpoints or [])
    if ckpts:
        last_ckpt = dict(ckpts[-1])
        step_shas = list(last_ckpt.get("steps") or [])
        if step_shas:
            target_sha = step_shas.pop()
            if step_shas:
                last_ckpt["steps"] = step_shas
                ckpts[-1] = last_ckpt
            else:
                ckpts.pop()
            return messages, ckpts, target_sha
    return messages, ckpts, None


def _is_synthetic_image_msg(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and str(first.get("text", "")).startswith("Attached image from read_file("):
            return True
    return False


def rewind_turns(
    messages: list[dict[str, Any]],
    steps: int = 1,
    checkpoints: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    ckpts = list(checkpoints or [])
    if steps <= 0:
        return messages, ckpts, None
    user_idxs = [
        i for i, m in enumerate(messages)
        if m.get("role") == "user" and not _is_synthetic_image_msg(m)
    ]
    if not user_idxs:
        return messages, ckpts, None

    drop_count = min(steps, len(user_idxs))
    cut_idx = user_idxs[-drop_count]
    target_tree_sha: str | None = None
    if any("user_idx" in c for c in ckpts):
        kept = [c for c in ckpts if c.get("user_idx", 0) < cut_idx]
        dropped = [c for c in ckpts if c.get("user_idx", 0) >= cut_idx]
        if dropped:
            target_tree_sha = dropped[0].get("tree_sha")
        ckpts = kept
    elif len(ckpts) >= drop_count:
        target_tree_sha = ckpts[-drop_count].get("tree_sha")
        ckpts = ckpts[:-drop_count]

    return messages[:cut_idx], ckpts, target_tree_sha


def rewind(
    messages: list[dict[str, Any]],
    steps: int = 1,
    checkpoints: list[dict[str, Any]] | None = None,
    step_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    if step_only:
        res_msgs, res_ckpts, sha = rewind_step(messages, checkpoints)
        if sha is not None:
            return res_msgs, res_ckpts, sha
    return rewind_turns(messages, steps=steps, checkpoints=checkpoints)


def rebase_checkpoints(
    old_len: int,
    new_messages: list[dict[str, Any]],
    checkpoints: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    ckpts = list(checkpoints or [])
    if not ckpts:
        return ckpts
    new_len = len(new_messages)
    shift = old_len - new_len
    has_handoff = (
        len(new_messages) > 1
        and "<session-handoff>" in str(new_messages[1].get("content", ""))
    )
    if shift <= 0 and not has_handoff:
        return ckpts
    min_idx = 2 if has_handoff else 1
    rebased: list[dict[str, Any]] = []
    for c in ckpts:
        if "user_idx" not in c:
            rebased.append(c)
            continue
        new_idx = c["user_idx"] - max(0, shift)
        if new_idx >= min_idx:
            updated_c = dict(c)
            updated_c["user_idx"] = new_idx
            rebased.append(updated_c)
    return rebased


class SessionStore:
    def __init__(self, sessions_dir: Path) -> None:
        self.sessions_dir = sessions_dir

    def _path(self, session_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id).lstrip(".") or "default"
        return self.sessions_dir / f"{safe}.json"

    def save(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        model: str,
        checkpoints: list[dict[str, Any]] | None = None,
        turn_telemetry: list[dict[str, Any]] | None = None,
        title: str | None = None,
        mode: str | None = None,
    ) -> Path:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        talos_dir = self.sessions_dir.parent
        if talos_dir.name == ".talos":
            gi = talos_dir / ".gitignore"
            if not gi.exists():
                gi.write_text("*\n", encoding="utf-8")
        _register_project_sessions_dir(self.sessions_dir)
        path = self._path(session_id)
        now = datetime.now(UTC).isoformat()

        created_at = now
        existing_telemetry: list[dict[str, Any]] = []
        existing_title = ""
        existing_mode = "build"
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                created_at = existing.get("created_at", now)
                if isinstance(existing.get("turn_telemetry"), list):
                    existing_telemetry = existing["turn_telemetry"]
                if isinstance(existing.get("title"), str):
                    existing_title = existing["title"]
                if existing.get("mode") in ("build", "plan"):
                    existing_mode = str(existing["mode"])
            except (json.JSONDecodeError, OSError):
                pass

        data = {
            "id": session_id,
            "title": title if title is not None else existing_title,
            "mode": mode if mode in ("build", "plan") else existing_mode,
            "created_at": created_at,
            "updated_at": now,
            "model": model,
            "messages": messages,
            "checkpoints": checkpoints if checkpoints is not None else [],
            "turn_telemetry": turn_telemetry if turn_telemetry is not None else existing_telemetry,
        }
        _atomic_write_text(path, json.dumps(data, indent=2))
        return path

    def rename_session(self, session_id: str, new_title: str) -> None:
        path = self._path(session_id)
        if not path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["title"] = new_title.strip()
        _atomic_write_text(path, json.dumps(data, indent=2))

    def delete_session(self, session_id: str) -> bool:
        path = self._path(session_id)
        if not path.is_file():
            return False
        path.unlink()
        return True

    def load(self, session_id: str) -> dict[str, Any]:
        path = self._path(session_id)
        if not path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("checkpoints", [])
        data.setdefault("turn_telemetry", [])
        data.setdefault("mode", "build")
        return data

    def _scan_dir(self, sdir: Path, limit: int) -> list[dict[str, Any]]:
        if not sdir.is_dir():
            return []
        candidates: list[tuple[float, Path]] = []
        for path in sdir.glob("*.json"):
            try:
                candidates.append((path.stat().st_mtime, path))
            except OSError:
                continue
        candidates.sort(key=lambda item: item[0], reverse=True)

        proj_name = sdir.parent.parent.name if sdir.parent.name == ".talos" else sdir.parent.name
        summaries: list[dict[str, Any]] = []
        for _, path in candidates[: max(limit * 2, limit)]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue

            msgs = data.get("messages", [])
            user_msgs = [m for m in msgs if m.get("role") == "user"]
            preview = ""
            if user_msgs:
                content = user_msgs[0].get("content", "")
                if isinstance(content, list):
                    content = next(
                        (str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"),
                        "",
                    )
                preview = str(content).splitlines()[0][:80] if content else ""

            words = preview.split()
            short_preview = (
                " ".join(words[:6]) + "..."
                if len(words) > 6
                else " ".join(words)
            )
            if len(short_preview) > 52:
                short_preview = short_preview[:49].rstrip() + "..."
            title = str(data.get("title") or "").strip() or short_preview or f"Session {data.get('id', path.stem)}"
            summaries.append({
                "id": data.get("id", path.stem),
                "title": title,
                "updated_at": data.get("updated_at", ""),
                "turns": len(user_msgs),
                "preview": preview,
                "project": proj_name,
                "sessions_dir": str(sdir),
            })
        return summaries

    def list_sessions(self, limit: int = 10, all_projects: bool = False) -> list[dict[str, Any]]:
        dirs: list[Path] = [self.sessions_dir]
        if all_projects and PROJECTS_INDEX_FILE.is_file():
            try:
                raw = json.loads(PROJECTS_INDEX_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    seen = {str(self.sessions_dir.resolve())}
                    for item in raw:
                        if isinstance(item, str) and item not in seen:
                            seen.add(item)
                            dirs.append(Path(item))
            except Exception:
                pass

        summaries: list[dict[str, Any]] = []
        for sdir in dirs:
            summaries.extend(self._scan_dir(sdir, limit))

        summaries.sort(key=lambda s: s["updated_at"], reverse=True)
        return summaries[:limit]
