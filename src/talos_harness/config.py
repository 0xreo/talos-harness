import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AgentConfig:
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    workspace_dir: Path = field(default_factory=Path.cwd)
    context_window: int = 128_000
    compact_threshold: float = 0.85
    shell: str = "auto"
    provider: str = ""
    default_headers: dict[str, str] = field(default_factory=dict)
    confirm_edits: bool = False
    thinking_variant: str = ""
    mode: str = "build"

    @classmethod
    def from_env(cls, workspace_dir: Path | None = None) -> "AgentConfig":
        from talos_harness.auth import get_credential, load_last_model, resolve_default_route
        from talos_harness.providers import (
            PROVIDERS,
            detect_provider_from_base_url,
            get_default_model,
            lookup_context_window,
        )

        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        model = os.getenv("LLM_MODEL", "").strip()
        provider = os.getenv("TALOS_PROVIDER", "").strip()
        default_headers: dict[str, str] = {}

        if api_key:
            if not provider and base_url:
                provider = detect_provider_from_base_url(base_url) or "custom"
        else:
            last = load_last_model()
            if last is not None:
                last_pid, last_mid = last
                spec = PROVIDERS.get(last_pid)
                last_key = get_credential(last_pid) if spec else None
                if spec and last_key:
                    provider = last_pid
                    api_key = last_key
                    if not base_url:
                        base_url = spec.base_url
                    default_headers = dict(spec.default_headers)
                    if not model:
                        model = last_mid

            if not api_key:
                route = resolve_default_route()
                if route is not None:
                    provider, api_key, route_url, default_headers = route
                    if not base_url:
                        base_url = route_url
                    if not model:
                        model = get_default_model(provider)

        raw_ctx = os.getenv("LLM_CONTEXT_WINDOW", "").strip()
        context_window: int | None = None
        if raw_ctx:
            try:
                parsed_ctx = int(raw_ctx)
                if parsed_ctx > 0:
                    context_window = parsed_ctx
                else:
                    raise ValueError("must be > 0")
            except ValueError:
                from talos_harness.logs import get_logger

                get_logger("config").warning("Invalid LLM_CONTEXT_WINDOW=%r; ignoring.", raw_ctx)
        if not context_window:
            context_window = (
                lookup_context_window(provider, model) if provider and model else None
            ) or 128_000
        raw_thresh = os.getenv("LLM_COMPACT_THRESHOLD", "").strip()
        compact_threshold = 0.85
        if raw_thresh:
            try:
                parsed_t = float(raw_thresh)
                if 0.0 < parsed_t < 1.0:
                    compact_threshold = parsed_t
            except ValueError:
                pass
        shell = os.getenv("TALOS_SHELL", "auto")
        confirm_edits = os.getenv("TALOS_CONFIRM_EDITS", "").strip().lower() in ("1", "true", "yes")
        thinking_variant = os.getenv("TALOS_THINKING_VARIANT", "").strip().lower()
        raw_mode = os.getenv("TALOS_MODE", "build").strip().lower()
        mode = raw_mode if raw_mode in ("build", "plan") else "build"

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            workspace_dir=workspace_dir or Path.cwd(),
            context_window=context_window,
            compact_threshold=compact_threshold,
            shell=shell,
            provider=provider,
            default_headers=default_headers,
            confirm_edits=confirm_edits,
            thinking_variant=thinking_variant,
            mode=mode,
        )
