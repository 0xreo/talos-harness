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
    if not user_idxs:
        return len(messages)

    return min(user_idxs, key=lambda i: abs(i - target_idx))


def _format_transcript(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content") or ""
        if msg.get("tool_calls"):
            names = [tc.get("function", {}).get("name", "?") for tc in msg["tool_calls"]]
            lines.append(f"[{role}] called tools: {', '.join(names)}")
        if content:
            lines.append(f"[{role}] {content}")
    return "\n".join(lines)


def compact_messages(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    keep_ratio: float = 0.35,
) -> tuple[list[dict[str, Any]], str]:
    cut_idx = _find_split_index(messages, keep_ratio=keep_ratio)
    system_msg = messages[0]
    to_summarize = messages[1:cut_idx]
    recent = messages[cut_idx:]

    if not to_summarize:
        return messages, ""

    transcript = _format_transcript(to_summarize)
    summary_msg, _ = call_llm(
        client,
        model,
        [
            {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
    )
    summary = summary_msg.content or ""

    handoff_msg = {
        "role": "user",
        "content": f"<session-handoff>\n{summary}\n</session-handoff>",
    }
    return [system_msg, handoff_msg, *recent], summary
