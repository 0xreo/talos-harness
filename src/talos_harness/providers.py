import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from talos_harness.logs import get_logger

_log = get_logger("providers")

MODELS_DEV_URL = "https://models.dev/api.json"
MODELS_CACHE_FILE = Path.home() / ".talos" / "models_cache.json"
DISCOVERED_CACHE_FILE = Path.home() / ".talos" / "discovered_cache.json"
CUSTOM_PROVIDERS_FILE = Path.home() / ".talos" / "providers.json"
CACHE_TTL_SECONDS = 86400
DISCOVERED_TTL_SECONDS = 3600

_CACHE_LOCK = threading.Lock()
_DISCOVERED_CACHE: list[tuple[str, list["ModelSpec"]]] | None = None
_DISCOVERED_FINGERPRINT: str = ""
_REGISTRY_CACHE: dict[str, Any] | None = None
_CUSTOM_MODELS: dict[str, list["ModelSpec"]] = {}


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


BUILTIN_PROVIDERS: dict[str, ProviderSpec] = {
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
    "anthropic": ProviderSpec(
        id="anthropic",
        name="Anthropic",
        base_url="https://api.anthropic.com/v1",
        env_var="ANTHROPIC_API_KEY",
    ),
}

PROVIDERS: dict[str, ProviderSpec] = dict(BUILTIN_PROVIDERS)


def reload_custom_providers() -> dict[str, ProviderSpec]:
    """Load user-defined OpenAI-compatible providers from ~/.talos/providers.json."""
    PROVIDERS.clear()
    PROVIDERS.update(BUILTIN_PROVIDERS)
    _CUSTOM_MODELS.clear()
    if not CUSTOM_PROVIDERS_FILE.is_file():
        return PROVIDERS
    try:
        raw = json.loads(CUSTOM_PROVIDERS_FILE.read_text(encoding="utf-8"))
        entries = raw.get("providers", raw) if isinstance(raw, dict) else {}
        if not isinstance(entries, dict):
            return PROVIDERS
        for pid, cfg in entries.items():
            if not isinstance(pid, str) or not isinstance(cfg, dict):
                continue
            base_url = str(cfg.get("base_url") or "").strip()
            if not base_url:
                continue
            name = str(cfg.get("name") or pid).strip()
            env_var = str(cfg.get("env_var") or f"{pid.upper()}_API_KEY").strip()
            headers = cfg.get("default_headers")
            default_headers = {str(k): str(v) for k, v in headers.items()} if isinstance(headers, dict) else {}
            PROVIDERS[pid] = ProviderSpec(
                id=pid,
                name=name,
                base_url=base_url.rstrip("/"),
                env_var=env_var,
                default_headers=default_headers,
            )
            models_raw = cfg.get("models")
            if isinstance(models_raw, list):
                custom_specs: list[ModelSpec] = []
                for item in models_raw:
                    if isinstance(item, str) and item.strip():
                        custom_specs.append(ModelSpec(id=item.strip(), name=item.strip(), provider_id=pid))
                    elif isinstance(item, dict) and item.get("id"):
                        mid = str(item["id"]).strip()
                        custom_specs.append(
                            ModelSpec(
                                id=mid,
                                name=str(item.get("name") or mid),
                                provider_id=pid,
                                context_window=str(item.get("context_window") or ""),
                                capabilities=list(item.get("capabilities") or ["Text", "Tools"]),
                                is_free=bool(item.get("is_free", False)),
                            )
                        )
                if custom_specs:
                    _CUSTOM_MODELS[pid] = custom_specs
    except Exception as e:
        _log.warning("Failed reading custom providers from %s: %s", CUSTOM_PROVIDERS_FILE, e)
    return PROVIDERS


reload_custom_providers()


def detect_provider_from_base_url(base_url: str) -> str | None:
    norm = base_url.rstrip("/").lower()
    if not norm:
        return None
    for pid, spec in PROVIDERS.items():
        spec_base = spec.base_url.rstrip("/").lower()
        if norm == spec_base or norm.startswith(spec_base + "/"):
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
    global _REGISTRY_CACHE
    with _CACHE_LOCK:
        if _REGISTRY_CACHE is not None:
            return _REGISTRY_CACHE

    if MODELS_CACHE_FILE.exists():
        try:
            age = time.time() - MODELS_CACHE_FILE.stat().st_mtime
            if age < CACHE_TTL_SECONDS:
                data = json.loads(MODELS_CACHE_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    with _CACHE_LOCK:
                        _REGISTRY_CACHE = data
                    return data
        except Exception as e:
            _log.warning("Failed reading models cache: %s", e)

    try:
        with httpx.Client(timeout=6.0, headers={"User-Agent": "talos-harness"}) as hc:
            resp = hc.get(MODELS_DEV_URL)
            resp.raise_for_status()
            data = resp.json()
        if isinstance(data, dict):
            MODELS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            MODELS_CACHE_FILE.write_text(json.dumps(data), encoding="utf-8")
            with _CACHE_LOCK:
                _REGISTRY_CACHE = data
            return data
    except Exception as e:
        _log.warning("Failed fetching models.dev registry: %s", e)
        if MODELS_CACHE_FILE.exists():
            try:
                data = json.loads(MODELS_CACHE_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    with _CACHE_LOCK:
                        _REGISTRY_CACHE = data
                    return data
            except Exception as e2:
                _log.warning("Failed reading stale models cache: %s", e2)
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
    name = str(item.get("name") or item.get("display_name") or reg.get("name") or model_id)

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

    if provider_id == "anthropic":
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "User-Agent": "talos-harness",
        }
    else:
        headers = {"Authorization": f"Bearer {api_key}", "User-Agent": "talos-harness"}
    if spec and spec.default_headers:
        headers.update(spec.default_headers)

    try:
        with httpx.Client(timeout=8.0, headers=headers) as hc:
            resp = hc.get(f"{url_base}/models")
            resp.raise_for_status()
            payload = resp.json()
    except Exception as e:
        _log.warning("Model discovery failed for %s: %s", provider_id, e)
        return list(_CUSTOM_MODELS.get(provider_id, []))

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
    if not models and provider_id in _CUSTOM_MODELS:
        return list(_CUSTOM_MODELS[provider_id])
    return models


def _connected_fingerprint() -> str:
    reload_custom_providers()
    from talos_harness.auth import load_auth

    auth_data = load_auth()
    parts = [
        p.id
        for p in PROVIDERS.values()
        if os.getenv(p.env_var) or auth_data.get(p.id)
    ]
    env_base = os.getenv("LLM_BASE_URL", "")
    env_key = os.getenv("LLM_API_KEY", "")
    if env_base and env_key and detect_provider_from_base_url(env_base) is None:
        parts.append(f"custom:{env_base}")
    return hashlib.sha256("|".join(sorted(parts)).encode("utf-8")).hexdigest()[:16]


def invalidate_model_cache() -> None:
    global _DISCOVERED_CACHE, _DISCOVERED_FINGERPRINT
    with _CACHE_LOCK:
        _DISCOVERED_CACHE = None
        _DISCOVERED_FINGERPRINT = ""
    DISCOVERED_CACHE_FILE.unlink(missing_ok=True)


def get_cached_models() -> list[tuple[str, list[ModelSpec]]] | None:
    global _DISCOVERED_CACHE, _DISCOVERED_FINGERPRINT
    fp = _connected_fingerprint()
    with _CACHE_LOCK:
        if _DISCOVERED_CACHE is not None and _DISCOVERED_FINGERPRINT == fp:
            return _DISCOVERED_CACHE

    if DISCOVERED_CACHE_FILE.exists():
        try:
            age = time.time() - DISCOVERED_CACHE_FILE.stat().st_mtime
            if age < DISCOVERED_TTL_SECONDS:
                raw = json.loads(DISCOVERED_CACHE_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    if raw.get("fingerprint") != fp:
                        return None
                    groups_raw = raw.get("groups", [])
                elif isinstance(raw, list):
                    groups_raw = raw
                else:
                    return None
                parsed = [
                    (group["provider"], [ModelSpec(**m) for m in group["models"]])
                    for group in groups_raw
                ]
                with _CACHE_LOCK:
                    _DISCOVERED_CACHE = parsed
                    _DISCOVERED_FINGERPRINT = fp
                return parsed
        except Exception as e:
            _log.warning("Failed reading discovered model cache: %s", e)
    return None


def discover_all_connected_models(force: bool = False) -> list[tuple[str, list[ModelSpec]]]:
    global _DISCOVERED_CACHE, _DISCOVERED_FINGERPRINT
    if not force:
        cached = get_cached_models()
        if cached is not None:
            return cached

    reload_custom_providers()
    from talos_harness.auth import get_credential

    fp = _connected_fingerprint()
    registry = load_models_dev_registry()
    tasks: list[tuple[str, str, str, str | None]] = []

    for p in PROVIDERS.values():
        key = get_credential(p.id)
        if key:
            tasks.append((p.name, p.id, key, None))

    env_base = os.getenv("LLM_BASE_URL", "")
    env_key = os.getenv("LLM_API_KEY", "")
    if env_base and env_key and detect_provider_from_base_url(env_base) is None:
        tasks.append(("Configured (env)", "custom", env_key, env_base))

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

    if grouped or not tasks:
        with _CACHE_LOCK:
            _DISCOVERED_CACHE = grouped
            _DISCOVERED_FINGERPRINT = fp
        try:
            DISCOVERED_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            serialized = {
                "fingerprint": fp,
                "groups": [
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
                ],
            }
            DISCOVERED_CACHE_FILE.write_text(json.dumps(serialized), encoding="utf-8")
        except Exception as e:
            _log.warning("Failed writing discovered model cache: %s", e)

    return grouped


def _parse_ctx_str(ctx_str: str) -> int | None:
    s = ctx_str.strip().upper()
    if not s:
        return None
    try:
        if s.endswith("M"):
            return int(float(s[:-1]) * 1_000_000)
        if s.endswith("K"):
            return int(float(s[:-1]) * 1_000)
        return int(s)
    except ValueError:
        return None


def lookup_context_window(provider_id: str, model_id: str) -> int | None:
    global _REGISTRY_CACHE
    cached = get_cached_models()
    if cached:
        for _, specs in cached:
            for s in specs:
                if s.provider_id == provider_id and s.id == model_id and s.context_window:
                    parsed = _parse_ctx_str(s.context_window)
                    if parsed:
                        return parsed

    with _CACHE_LOCK:
        reg = _REGISTRY_CACHE
    if reg is None and MODELS_CACHE_FILE.exists():
        try:
            reg = json.loads(MODELS_CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(reg, dict):
                with _CACHE_LOCK:
                    _REGISTRY_CACHE = reg
        except Exception as e:
            _log.warning("Failed reading models cache for context lookup: %s", e)
            reg = None
    if isinstance(reg, dict):
        meta = _lookup_registry_meta(reg, provider_id, model_id)
        ctx = (meta.get("limit", {}) or {}).get("context")
        if isinstance(ctx, (int, float)) and ctx > 0:
            return int(ctx)
    return None


def get_default_model(provider_id: str) -> str:
    cached = get_cached_models()
    if cached:
        for _, specs in cached:
            for s in specs:
                if s.provider_id == provider_id:
                    return s.id
    return ""


_REASONING_MODEL_PREFIXES = (
    "o1",
    "o3",
    "o4",
    "gpt-5",
    "codex",
    "claude-3-7",
    "claude-3.7",
    "claude-sonnet-4",
    "claude-opus-4",
    "claude-haiku-4",
    "gemini-2.5",
    "gemini-3",
    "deepseek-r1",
    "deepseek-reasoner",
    "qwq",
    "qwen3",
    "grok-3-mini",
    "grok-4",
)


def _is_known_reasoning_model(model_id: str) -> bool:
    low = model_id.lower().split("/")[-1]
    if "gpt-5-chat" in low:
        return False
    return any(low.startswith(p) or p in low for p in _REASONING_MODEL_PREFIXES)


def get_model_variants(provider_id: str, model_id: str) -> list[str]:
    """Return supported thinking variants for (provider_id, model_id), or [] if unsupported."""
    if not model_id:
        return []

    supports_reasoning: bool | None = None
    cached = get_cached_models()
    if cached:
        for _, specs in cached:
            for s in specs:
                if s.id == model_id and (not provider_id or s.provider_id == provider_id):
                    supports_reasoning = "Reasoning" in s.capabilities
                    break
            if supports_reasoning is not None:
                break

    if supports_reasoning is None:
        with _CACHE_LOCK:
            reg = _REGISTRY_CACHE
        if isinstance(reg, dict) and provider_id:
            meta = _lookup_registry_meta(reg, provider_id, model_id)
            if meta and "reasoning" in meta:
                supports_reasoning = bool(meta.get("reasoning"))

    if supports_reasoning is False:
        return []
    if supports_reasoning is None and not _is_known_reasoning_model(model_id):
        return []

    low = model_id.lower()
    if provider_id == "anthropic" or "claude" in low:
        return ["low", "medium", "high", "max"]
    if any(k in low for k in ("gpt-5.2", "gpt-5.3", "codex")):
        return ["low", "medium", "high", "xhigh"]
    return ["low", "medium", "high"]
