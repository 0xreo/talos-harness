import inspect
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import OpenAI

from talos_harness.config import AgentConfig
from talos_harness.history import ToolOutputSpiller
from talos_harness.llm import CancelledError, call_llm, create_client
from talos_harness.permissions import PermissionManager, execute_tool_with_policy
from talos_harness.sandbox import detect_shell, format_env_context
from talos_harness.tools import Tool

SUBAGENT_SYSTEM_PROMPT = (
    "You are an isolated codebase exploration sub-agent. "
    "Use read-only tools (glob, grep, read_file, bash) to thoroughly answer the prompt, "
    "then return a clear, structured summary with exact file paths and findings. "
    "Do not attempt to modify files. "
    "Be efficient: first use glob to find target files and grep to locate definitions. Never read entire files when read_file with offset/limit or grep will suffice. Summarize your findings as soon as you have the answer."
)


def run_subagent(
    prompt: str,
    config: AgentConfig,
    parent_tools: dict[str, Tool],
    permissions: PermissionManager,
    approval_handler: Callable[[str, dict[str, Any], str], str] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    max_steps: int = 15,
    model: str | None = None,
    client: OpenAI | None = None,
    cancel_event: threading.Event | None = None,
    rotate_key: Callable[[int], str | None] | None = None,
) -> str:
    def emit(event_type: str, data: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(event_type, data)

    sub_tools = {
        k: v for k, v in parent_tools.items()
        if v.read_only and k != "task"
    }
    tool_schemas = [t.to_openai_schema() for t in sub_tools.values()]

    active_client = client or create_client(config)
    active_model = model or config.model
    env_ctx = format_env_context(config.workspace_dir, detect_shell(config.shell))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{SUBAGENT_SYSTEM_PROMPT}\n\n{env_ctx}"},
        {"role": "user", "content": prompt},
    ]

    emit("subagent_start", {"prompt": prompt, "model": active_model})
    spiller = ToolOutputSpiller(config.workspace_dir / ".talos" / "tmp")

    for _ in range(max_steps):
        if cancel_event is not None and cancel_event.is_set():
            emit("subagent_done", {"content": "(sub-agent cancelled)"})
            return "(sub-agent cancelled)"
        llm_kwargs: dict[str, Any] = {"tools": tool_schemas}
        sig_params = inspect.signature(call_llm).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        if cancel_event is not None and (has_varkw or "cancel_event" in sig_params):
            llm_kwargs["cancel_event"] = cancel_event
        if rotate_key is not None and (has_varkw or "rotate_key" in sig_params):
            llm_kwargs["rotate_key"] = rotate_key
        if config.provider == "anthropic":
            llm_kwargs["provider"] = config.provider
        try:
            message, _ = call_llm(active_client, active_model, messages, **llm_kwargs)
        except CancelledError:
            emit("subagent_done", {"content": "(sub-agent cancelled)"})
            return "(sub-agent cancelled)"
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            content = message.content or "(sub-agent returned no content)"
            emit("subagent_done", {"content": content})
            return content

        def _run_tc(tc) -> dict[str, Any]:
            name = tc.function.name
            raw_str, _, _ = execute_tool_with_policy(
                tool_name=name,
                raw_arguments=tc.function.arguments,
                tools=sub_tools,
                permissions=permissions,
                approval_handler=approval_handler,
                on_before_run=lambda n, a: emit("subagent_tool", {"name": n, "arguments": a}),
                block_ask_tools={"bash"},
            )
            img_parts = raw_str.split(":", 3) if name == "read_file" and raw_str.startswith("__TALOS_IMAGE__:") else []
            if len(img_parts) == 4:
                _, mime, b64, img_path = img_parts
                approx_bytes = len(b64) * 3 // 4
                capped = (
                    f"[Image '{img_path}' ({mime}, ~{approx_bytes} bytes) — "
                    "binary image omitted in read-only sub-agent.]"
                )
            else:
                capped = spiller.cap(raw_str, name)
            return {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": capped,
            }

        def _can_parallel(tc) -> bool:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                return False
            if not isinstance(args, dict):
                return False
            decision, _ = permissions.check(tc.function.name, args)
            return decision == "allow"

        if cancel_event is not None and cancel_event.is_set():
            emit("subagent_done", {"content": "(sub-agent cancelled)"})
            return "(sub-agent cancelled)"

        if len(message.tool_calls) > 1 and all(_can_parallel(tc) for tc in message.tool_calls):
            with ThreadPoolExecutor(max_workers=min(8, len(message.tool_calls))) as pool:
                futures = [pool.submit(_run_tc, tc) for tc in message.tool_calls]
                messages.extend(f.result() for f in futures)
        else:
            for tc in message.tool_calls:
                if cancel_event is not None and cancel_event.is_set():
                    emit("subagent_done", {"content": "(sub-agent cancelled)"})
                    return "(sub-agent cancelled)"
                messages.append(_run_tc(tc))

    emit("subagent_done", {"content": "(sub-agent reached max steps)"})
    return "(sub-agent reached max steps)"
