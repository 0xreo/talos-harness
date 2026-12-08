import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODELS_DEV_URL = "https://models.dev/api.json"
MODELS_CACHE_FILE = Path.home() / ".talos" / "models_cache.json"
DISCOVERED_CACHE_FILE = Path.home() / ".talos" / "discovered_cache.json"
CACHE_TTL_SECONDS = 86400
DISCOVERED_TTL_SECONDS = 3600

_DISCOVERED_CACHE: list[tuple[str, list["ModelSpec"]]] | None = None


@dataclass
class ModelSpec:
    id: str
    name: str
    provider_id: str
    context_window: str = ""
    capabilities: list[str] = field(default_factory=list)
    is_free: bool = False


@dataclass
class ProviderSpec:
    id: str
    name: str
    base_url: str
    env_var: str
    default_headers: dict[str, str] = field(default_factory=dict)


PROVIDERS: dict[str, ProviderSpec] = {
    "openrouter": ProviderSpec(
        id="openrouter",
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        env_var="OPENROUTER_API_KEY",
        default_headers={
            "HTTP-Referer": "https://github.com/talos-harness",
            "X-Title": "Talos Harness",
        },
    ),
    "google": ProviderSpec(
        id="google",
        name="Google AI Studio",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        env_var="GEMINI_API_KEY",
    ),
    "cerebras": ProviderSpec(
        id="cerebras",
        name="Cerebras",
        base_url="https://api.cerebras.ai/v1",
        env_var="CEREBRAS_API_KEY",
    ),
    "groq": ProviderSpec(
        id="groq",
        name="Groq",
        base_url="https://api.groq.com/openai/v1",
        env_var="GROQ_API_KEY",
    ),
    "github": ProviderSpec(
        id="github",
        name="GitHub Models",
        base_url="https://models.inference.ai.azure.com",
        env_var="GITHUB_TOKEN",
    ),
}


def detect_provider_from_base_url(base_url: str) -> str | None:
    norm = base_url.rstrip("/").lower()
    if not norm:
        return None
    for pid, spec in PROVIDERS.items():
        if spec.base_url.rstrip("/").lower() in norm or norm in spec.base_url.rstrip("/").lower():
            return pid
    return None


def _fmt_ctx(tokens: int | None) -> str:
    if not tokens or tokens <= 0:
        return ""
    if tokens >= 1_000_000:
        val = round(tokens / 1_000_000, 1)
        return f"{val:g}M"
    if tokens >= 1_000:
        return f"{tokens // 1000}K"
    return str(tokens)


def load_models_dev_registry() -> dict[str, Any]:
    if MODELS_CACHE_FILE.exists():
        try:
            age = time.time() - MODELS_CACHE_FILE.stat().st_mtime
            if age < CACHE_TTL_SECONDS:
                return json.loads(MODELS_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass

    try:
        req = urllib.request.Request(MODELS_DEV_URL, headers={"User-Agent": "talos-harness"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(data, dict):
            MODELS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            MODELS_CACHE_FILE.write_text(json.dumps(data), encoding="utf-8")
            return data
    except Exception:
        if MODELS_CACHE_FILE.exists():
            try:
                return json.loads(MODELS_CACHE_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


def _lookup_registry_meta(
    registry: dict[str, Any],
    provider_id: str,
    model_id: str,
) -> dict[str, Any]:
    provider_data = registry.get(provider_id, {})
    models_map = provider_data.get("models", {}) if isinstance(provider_data, dict) else {}
    if model_id in models_map:
        return models_map[model_id]
    short_id = model_id.split("/")[-1]
    for k, v in models_map.items():
        if k == short_id or k.endswith("/" + short_id):
            return v
    return {}


def _build_spec_from_item(
    item: dict[str, Any],
    provider_id: str,
    registry: dict[str, Any],
) -> ModelSpec | None:
    model_id = str(item.get("id", "")).strip()
    if not model_id:
        return None

    # Skip non-chat/audio/embedding models when obvious
    lower_id = model_id.lower()
    if any(skip in lower_id for skip in ("whisper", "tts", "embedding", "moderation", "guard", "dall-e")):
        return None

    reg = _lookup_registry_meta(registry, provider_id, model_id)
    name = str(item.get("name") or reg.get("name") or model_id)

    ctx_tokens = (
        item.get("context_length")
        or item.get("context_window")
        or (reg.get("limit", {}) or {}).get("context")
    )
    ctx_str = _fmt_ctx(int(ctx_tokens)) if isinstance(ctx_tokens, (int, float)) and ctx_tokens > 0 else ""

    caps: list[str] = []
    supported_params = item.get("supported_parameters") or []
    if item.get("tool_call") or reg.get("tool_call") or "tools" in supported_params:
        caps.append("Tools")
    if item.get("reasoning") or reg.get("reasoning") or "reasoning" in supported_params:
        caps.append("Reasoning")

    is_free = False
    pricing = item.get("pricing")
    if isinstance(pricing, dict):
        try:
            is_free = float(pricing.get("prompt", 1)) == 0 and float(pricing.get("completion", 1)) == 0
        except (TypeError, ValueError):
            pass
    elif model_id.endswith(":free"):
        is_free = True

    return ModelSpec(
        id=model_id,
        name=name,
        provider_id=provider_id,
        context_window=ctx_str,
        capabilities=caps,
        is_free=is_free,
    )


def discover_provider_models(
    provider_id: str,
    api_key: str,
    base_url: str | None = None,
    registry: dict[str, Any] | None = None,
) -> list[ModelSpec]:
    spec = PROVIDERS.get(provider_id)
    url_base = (base_url or (spec.base_url if spec else "")).rstrip("/")
    if not url_base:
        return []

    headers = {"Authorization": f"Bearer {api_key}", "User-Agent": "talos-harness"}
    if spec and spec.default_headers:
        headers.update(spec.default_headers)

    try:
        req = urllib.request.Request(f"{url_base}/models", headers=headers)
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return []

    raw_items = payload.get("data", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        return []

    reg = registry if registry is not None else load_models_dev_registry()
    models: list[ModelSpec] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        if item.get("active") is False:
            continue
        ms = _build_spec_from_item(item, provider_id, reg)
        if ms is not None:
            models.append(ms)

    models.sort(key=lambda m: m.name.lower())
    return models


def invalidate_model_cache() -> None:
    global _DISCOVERED_CACHE
    _DISCOVERED_CACHE = None
    DISCOVERED_CACHE_FILE.unlink(missing_ok=True)


def get_cached_models() -> list[tuple[str, list[ModelSpec]]] | None:
    global _DISCOVERED_CACHE
    if _DISCOVERED_CACHE is not None:
        return _DISCOVERED_CACHE

    if DISCOVERED_CACHE_FILE.exists():
        try:
            age = time.time() - DISCOVERED_CACHE_FILE.stat().st_mtime
            if age < DISCOVERED_TTL_SECONDS:
                raw = json.loads(DISCOVERED_CACHE_FILE.read_text(encoding="utf-8"))
                parsed = [
                    (group["provider"], [ModelSpec(**m) for m in group["models"]])
                    for group in raw
                ]
                _DISCOVERED_CACHE = parsed
                return parsed
        except Exception:
            pass
    return None


def discover_all_connected_models(force: bool = False) -> list[tuple[str, list[ModelSpec]]]:
    global _DISCOVERED_CACHE
    if not force:
        cached = get_cached_models()
        if cached is not None:
            return cached

    from talos_harness.auth import get_credential

    registry = load_models_dev_registry()
    tasks: list[tuple[str, str, str, str | None]] = []

    for p in PROVIDERS.values():
        key = get_credential(p.id)
        if key:
            tasks.append((p.name, p.id, key, None))

    env_base = os.getenv("LLM_BASE_URL", "")
    env_key = os.getenv("LLM_API_KEY", "")
    if env_base and env_key and detect_provider_from_base_url(env_base) is None:
        tasks.append(("Configured (.env)", "custom", env_key, env_base))

    grouped: list[tuple[str, list[ModelSpec]]] = []
    if tasks:
        with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as pool:
            futures = [
                (label, pool.submit(discover_provider_models, pid, key, base_url, registry))
                for label, pid, key, base_url in tasks
            ]
            for label, fut in futures:
                models = fut.result()
                if models:
                    grouped.append((label, models))

    _DISCOVERED_CACHE = grouped
    try:
        DISCOVERED_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        serialized = [
            {
                "provider": label,
                "models": [
                    {
                        "id": m.id,
                        "name": m.name,
                        "provider_id": m.provider_id,
                        "context_window": m.context_window,
                        "capabilities": m.capabilities,
                        "is_free": m.is_free,
                    }
                    for m in models
                ],
            }
            for label, models in grouped
        ]
        DISCOVERED_CACHE_FILE.write_text(json.dumps(serialized), encoding="utf-8")
    except Exception:
        pass

    return grouped
