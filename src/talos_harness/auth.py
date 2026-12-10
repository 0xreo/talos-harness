import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from talos_harness.logs import get_logger
from talos_harness.providers import PROVIDERS, detect_provider_from_base_url

_log = get_logger("auth")

AUTH_FILE = Path.home() / ".talos" / "auth.json"
STATE_FILE = Path.home() / ".talos" / "state.json"


def _atomic_write_text(path: Path, text: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        if mode is not None and os.name != "nt":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def save_last_model(provider_id: str, model_id: str) -> None:
    if not provider_id or not model_id:
        return
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, str] = {}
        if STATE_FILE.exists():
            try:
                loaded = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception as e:
                _log.debug("Failed reading %s: %s", STATE_FILE, e)
        data["last_provider"] = provider_id
        data["last_model"] = model_id
        _atomic_write_text(STATE_FILE, json.dumps(data, indent=2))
    except OSError as e:
        _log.warning("Failed saving last model state: %s", e)


def load_last_model() -> tuple[str, str] | None:
    try:
        if not STATE_FILE.exists():
            return None
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            pid = str(data.get("last_provider", "")).strip()
            mid = str(data.get("last_model", "")).strip()
            if pid and mid:
                return pid, mid
    except Exception as e:
        _log.debug("Failed loading last model from %s: %s", STATE_FILE, e)
    return None


def load_auth() -> dict[str, str | list[str]]:
    if not AUTH_FILE.exists():
        return {}
    try:
        data = json.loads(AUTH_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        _log.warning("Failed reading %s: %s", AUTH_FILE, e)
        return {}


def save_credential(provider_id: str, api_key: str) -> None:
    creds = load_auth()
    parts = split_keys(api_key)
    creds[provider_id] = parts[0] if len(parts) == 1 else parts
    _atomic_write_text(AUTH_FILE, json.dumps(creds, indent=2), mode=0o600)


def split_keys(raw: str) -> list[str]:
    return [chunk.strip() for chunk in raw.replace("\n", ",").split(",") if chunk.strip()]


def get_credentials(provider_id: str) -> list[str]:
    keys: list[str] = []
    spec = PROVIDERS.get(provider_id)
    if spec:
        multi_env = os.getenv(f"{spec.env_var}S", "")
        if multi_env:
            keys.extend(split_keys(multi_env))
        single_env = os.getenv(spec.env_var, "")
        if single_env:
            keys.extend(split_keys(single_env))

    env_key = os.getenv("LLM_API_KEY", "")
    if env_key:
        if provider_id == os.getenv("TALOS_PROVIDER", ""):
            keys.extend(split_keys(env_key))
        elif detect_provider_from_base_url(os.getenv("LLM_BASE_URL", "")) == provider_id:
            keys.extend(split_keys(env_key))

    creds = load_auth()
    stored = creds.get(provider_id)
    if isinstance(stored, list):
        keys.extend(str(k).strip() for k in stored if str(k).strip())
    elif isinstance(stored, str) and stored.strip():
        keys.extend(split_keys(stored))

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    return unique


def get_credential(provider_id: str) -> str | None:
    creds = get_credentials(provider_id)
    return creds[0] if creds else None


def is_provider_connected(provider_id: str) -> bool:
    return bool(get_credentials(provider_id))


def resolve_default_route() -> tuple[str, str, str, dict[str, str]] | None:
    for pid, spec in PROVIDERS.items():
        key = get_credential(pid)
        if key:
            return pid, key, spec.base_url, dict(spec.default_headers)
    return None


@dataclass
class _KeyState:
    value: str
    disabled: bool = False
    cooldown_until: float = 0.0
    last_failure_at: float = 0.0


class CredentialPool:
    def __init__(self) -> None:
        self._pools: dict[str, list[_KeyState]] = {}
        self._cursors: dict[str, int] = {}
        self._lock = threading.Lock()

    def _ensure_loaded(self, provider_id: str) -> list[_KeyState]:
        if provider_id not in self._pools:
            self._pools[provider_id] = [_KeyState(v) for v in get_credentials(provider_id)]
            self._cursors[provider_id] = 0
        return self._pools[provider_id]

    def reload(self, provider_id: str) -> None:
        with self._lock:
            self._pools.pop(provider_id, None)

    def next(self, provider_id: str) -> str | None:
        with self._lock:
            states = self._ensure_loaded(provider_id)
            if not states:
                return None
            now = time.monotonic()
            n = len(states)
            cursor = self._cursors.get(provider_id, 0)
            for off in range(n):
                idx = (cursor + off) % n
                st = states[idx]
                if not st.disabled and st.cooldown_until <= now:
                    self._cursors[provider_id] = (idx + 1) % n
                    return st.value

            # Fallback to least recently failed enabled key
            enabled = [(i, st) for i, st in enumerate(states) if not st.disabled]
            if not enabled:
                return None
            idx, best = min(enabled, key=lambda pair: pair[1].last_failure_at)
            self._cursors[provider_id] = (idx + 1) % n
            return best.value

    def report_rate_limit(self, provider_id: str, key: str, retry_after_s: float = 30.0) -> None:
        with self._lock:
            now = time.monotonic()
            for st in self._ensure_loaded(provider_id):
                if st.value == key:
                    st.cooldown_until = now + max(1.0, retry_after_s)
                    st.last_failure_at = now
                    break

    def report_auth_error(self, provider_id: str, key: str) -> None:
        with self._lock:
            for st in self._ensure_loaded(provider_id):
                if st.value == key:
                    st.disabled = True
                    st.last_failure_at = time.monotonic()
                    break

    def report_success(self, provider_id: str, key: str) -> None:
        with self._lock:
            for st in self._ensure_loaded(provider_id):
                if st.value == key:
                    st.cooldown_until = 0.0
                    st.last_failure_at = 0.0
                    break
