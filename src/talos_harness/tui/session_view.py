import json
from types import SimpleNamespace
from typing import Any

from textual.containers import VerticalScroll
from textual.widgets import Static

from talos_harness.tui.widgets import (
    AssistantMessage,
    TelemetryCard,
    ToolCard,
    ToolGroup,
    UserMessage,
)


def format_tool_title(name: str, args: dict[str, Any]) -> str:
    if name == "glob":
        return f'glob({args.get("pattern", "")!r})'
    if name == "grep":
        pat = repr(args.get("pattern", ""))
        inc = args.get("include")
        return f"grep({pat}, include={inc!r})" if inc else f"grep({pat})"
    if name == "read_file":
        path = repr(args.get("path", ""))
        offset = args.get("offset")
        limit = args.get("limit")
        if offset or limit:
            start = offset or 1
            end = start + (limit or 200) - 1
            return f"read_file({path}, lines {start}..{end})"
        return f"read_file({path})"

    parts = []
    for k, v in args.items():
        val = repr(v)
        if len(val) > 50:
            val = val[:50] + "..."
        parts.append(f"{k}={val}")
    return f"{name}({', '.join(parts)})"


def repair_orphaned_tool_calls(messages: list[dict[str, Any]]) -> None:
    if not messages:
        return
    last = messages[-1]
    if last.get("role") == "assistant" and last.get("tool_calls"):
        for tc in last["tool_calls"]:
            tc_id = tc.get("id")
            if tc_id:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": "[Cancelled by user]",
                })


def _telemetry_ns(d: dict[str, Any]) -> SimpleNamespace:
    steps = [
        SimpleNamespace(
            step_idx=s.get("step_idx", 0),
            llm_ttft_s=s.get("llm_ttft_s", 0.0),
            llm_total_s=s.get("llm_total_s", 0.0),
            prompt_tokens=s.get("prompt_tokens", 0),
            completion_tokens=s.get("completion_tokens", 0),
            tools=[
                SimpleNamespace(
                    name=t.get("name", ""),
                    duration_ms=t.get("duration_ms", 0.0),
                    error=t.get("error", False),
                )
                for t in (s.get("tools") or [])
            ],
        )
        for s in (d.get("steps") or [])
    ]
    return SimpleNamespace(
        total_time_s=d.get("total_time_s", 0.0),
        llm_time_s=d.get("llm_time_s", 0.0),
        tool_time_s=d.get("tool_time_s", 0.0),
        total_llm_calls=d.get("total_llm_calls", 0),
        total_tool_calls=d.get("total_tool_calls", 0),
        final_prompt_tokens=d.get("final_prompt_tokens", 0),
        steps=steps,
    )


def render_session_messages(
    scroll: VerticalScroll,
    messages: list[dict[str, Any]],
    model_label: str,
    turn_telemetry: list[dict[str, Any]] | None = None,
) -> None:
    scroll.remove_children()
    tool_cards_by_id: dict[str, ToolCard] = {}
    active_group: ToolGroup | None = None
    tel_by_turn: dict[int, dict[str, Any]] = {}
    for entry in turn_telemetry or []:
        t_idx = entry.get("turn_idx")
        if isinstance(t_idx, int):
            tel_by_turn[t_idx] = entry
    current_turn = 0
    saw_assistant = False

    for msg in messages[1:]:
        role = msg.get("role")
        content = msg.get("content") or ""
        if role == "user" and content:
            active_group = None
            if isinstance(content, str):
                if saw_assistant and model_label:
                    scroll.mount(Static(f"[dim]{model_label}[/dim]", classes="assistant-footer"))
                    saw_assistant = False
                if current_turn in tel_by_turn:
                    scroll.mount(TelemetryCard({"telemetry": _telemetry_ns(tel_by_turn.pop(current_turn))}, classes="telemetry-card"))
                current_turn += 1
                scroll.mount(UserMessage(content))
            elif isinstance(content, list):
                text_bits = [
                    str(p.get("text", ""))
                    if isinstance(p, dict) and p.get("type") == "text"
                    else "[image]"
                    for p in content
                ]
                rendered = " ".join(b for b in text_bits if b)
                if rendered:
                    scroll.mount(UserMessage(rendered))
        elif role == "assistant":
            saw_assistant = True
            if content:
                active_group = None
                scroll.mount(AssistantMessage(str(content), model_label))
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                if name == "write_todos" or not name:
                    continue
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                title = format_tool_title(name, args)
                card = ToolCard(title=f"◇ {title}")
                tc_id = tc.get("id")
                if tc_id:
                    tool_cards_by_id[tc_id] = card
                if active_group is None:
                    active_group = ToolGroup()
                    scroll.mount(active_group)
                active_group.add_tool(card, pending=False)
        elif role == "tool":
            output = str(content)
            if len(output) > 2000:
                output = output[:2000] + f"\n... ({len(output) - 2000} more chars)"
            tc_id = msg.get("tool_call_id", "")
            card = tool_cards_by_id.get(tc_id)
            if card is not None:
                card.set_output(output)
            else:
                if active_group is None:
                    active_group = ToolGroup()
                    scroll.mount(active_group)
                active_group.add_tool(ToolCard(title="◇ tool", output=output), pending=False)
    if saw_assistant and model_label:
        scroll.mount(Static(f"[dim]{model_label}[/dim]", classes="assistant-footer"))
    if current_turn in tel_by_turn:
        scroll.mount(TelemetryCard({"telemetry": _telemetry_ns(tel_by_turn.pop(current_turn))}, classes="telemetry-card"))
    scroll.scroll_end(animate=False)
