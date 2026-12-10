from typing import Any

from openai import OpenAI

from talos_harness.llm import call_llm

COMPACT_SYSTEM_PROMPT = (
    "You are compacting the transcript of a coding session. "
    "Write a concise handoff note so a fresh agent can continue without re-reading everything. "
    "Use these sections: Goal, What Happened, Files Modified/Read, Current State, and Next Steps."
)


def _find_split_index(messages: list[dict[str, Any]], keep_ratio: float = 0.35) -> int:
    total = len(messages) - 1
    if total <= 1:
        return len(messages)

    target_idx = max(1, len(messages) - int(total * keep_ratio))
    user_idxs = [i for i in range(1, len(messages)) if messages[i].get("role") == "user"]
    best_user = min(user_idxs, key=lambda i: abs(i - target_idx)) if user_idxs else len(messages)

    # Single-turn long tool loops only have user_idxs == [1], which would summarize nothing.
    # Fall back to an assistant boundary so tool_calls stay paired with their tool responses.
    if best_user <= 1 and len(messages) > 3:
        assistant_idxs = [i for i in range(2, len(messages) - 1) if messages[i].get("role") == "assistant"]
        if assistant_idxs:
            return min(assistant_idxs, key=lambda i: abs(i - target_idx))

    return best_user


def _format_transcript(messages: list[dict[str, Any]], max_tool_chars: int = 1500) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content") or ""
        if msg.get("tool_calls"):
            names = [tc.get("function", {}).get("name", "?") for tc in msg["tool_calls"]]
            lines.append(f"[{role}] called tools: {', '.join(names)}")
        if isinstance(content, list):
            parts = [
                p.get("text", "") if isinstance(p, dict) and p.get("type") == "text" else "[image]"
                for p in content
            ]
            text = " ".join(p for p in parts if p)
        else:
            text = str(content)
        if role == "TOOL" and len(text) > max_tool_chars:
            text = text[:max_tool_chars] + " ...[truncated]"
        if text:
            lines.append(f"[{role}] {text}")
    return "\n".join(lines)


def compact_messages(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    keep_ratio: float = 0.35,
    provider: str = "",
) -> tuple[list[dict[str, Any]], str]:
    cut_idx = _find_split_index(messages, keep_ratio=keep_ratio)
    system_msg = messages[0]
    to_summarize = messages[1:cut_idx]
    recent = messages[cut_idx:]

    if not to_summarize:
        return messages, ""

    transcript = _format_transcript(to_summarize)
    llm_kwargs: dict[str, Any] = {}
    if provider == "anthropic":
        llm_kwargs["provider"] = provider
    summary_msg, _ = call_llm(
        client,
        model,
        [
            {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
        **llm_kwargs,
    )
    summary = summary_msg.content or ""

    handoff_msg = {
        "role": "user",
        "content": f"<session-handoff>\n{summary}\n</session-handoff>",
    }
    return [system_msg, handoff_msg, *recent], summary
