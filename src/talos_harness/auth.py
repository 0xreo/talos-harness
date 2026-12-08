import json
import os
from pathlib import Path

from talos_harness.providers import PROVIDERS, detect_provider_from_base_url

AUTH_FILE = Path.home() / ".talos" / "auth.json"


def load_auth() -> dict[str, str]:
    if not AUTH_FILE.exists():
        return {}
    try:
        return json.loads(AUTH_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_credential(provider_id: str, api_key: str) -> None:
    AUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    creds = load_auth()
    creds[provider_id] = api_key.strip()
    AUTH_FILE.write_text(json.dumps(creds, indent=2), encoding="utf-8")


def get_credential(provider_id: str) -> str | None:
    spec = PROVIDERS.get(provider_id)
    if spec and os.getenv(spec.env_var):
        return os.getenv(spec.env_var)

    env_key = os.getenv("LLM_API_KEY")
    if env_key:
        if provider_id == os.getenv("TALOS_PROVIDER", ""):
            return env_key
        detected = detect_provider_from_base_url(os.getenv("LLM_BASE_URL", ""))
        if detected == provider_id:
            return env_key

    creds = load_auth()
    return creds.get(provider_id)


def is_provider_connected(provider_id: str) -> bool:
    return bool(get_credential(provider_id))
