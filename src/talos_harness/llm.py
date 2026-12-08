import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openai import APIStatusError, BadRequestError, OpenAI

from talos_harness.config import AgentConfig


class ContextOverflowError(Exception):
    pass


@dataclass
class UsageStats:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0

    @property
    def cache_hit_rate(self) -> float:
        return (self.cached_tokens / self.prompt_tokens * 100) if self.prompt_tokens > 0 else 0.0

    def format_summary(self) -> str:
        return (
            f"prompt: {self.prompt_tokens:,} "
            f"({self.cached_tokens:,} cached, {self.cache_hit_rate:.1f}%) "
            f"| completion: {self.completion_tokens:,}"
        )


def create_client(config: AgentConfig) -> OpenAI:
    return OpenAI(api_key=config.api_key, base_url=config.base_url)


def _extract_usage(usage_data: Any) -> UsageStats:
    details = getattr(usage_data, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    return UsageStats(
        prompt_tokens=getattr(usage_data, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage_data, "completion_tokens", 0) or 0,
        cached_tokens=cached,
    )


def _check_overflow(e: BadRequestError) -> None:
    msg = str(e).lower()
    if any(k in msg for k in ("context length", "too many tokens", "maximum context")):
        raise ContextOverflowError(str(e)) from e


def call_llm(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
):
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if tools:
        kwargs["tools"] = tools

    try:
        response = client.chat.completions.create(**kwargs)
    except BadRequestError as e:
        _check_overflow(e)
        raise

    message = response.choices[0].message
    return message, _extract_usage(response.usage)


def call_llm_stream(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    on_delta: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], UsageStats]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        kwargs["tools"] = tools

    for attempt in range(2):
        try:
            stream = client.chat.completions.create(**kwargs)
            break
        except BadRequestError as e:
            _check_overflow(e)
            if "stream_options" in str(e).lower():
                kwargs.pop("stream_options", None)
                stream = client.chat.completions.create(**kwargs)
                break
            raise
        except APIStatusError as e:
            if e.status_code in (502, 503, 504) and attempt == 0:
                time.sleep(1.5)
                continue
            raise

    content_parts: list[str] = []
    tool_calls_list: list[dict[str, Any]] = []
    id_to_index: dict[str, int] = {}
    current_idx: int = -1
    usage = UsageStats(prompt_tokens=0, completion_tokens=0, cached_tokens=0)

    for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            usage = _extract_usage(chunk.usage)
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        if delta.content:
            content_parts.append(delta.content)
            if on_delta is not None:
                on_delta(delta.content)

        if delta.tool_calls:
            for tc_delta in delta.tool_calls:
                tc_id = tc_delta.id
                explicit_idx = getattr(tc_delta, "index", None)

                if explicit_idx is not None and explicit_idx != 0:
                    target_idx = explicit_idx
                elif tc_id and tc_id in id_to_index:
                    target_idx = id_to_index[tc_id]
                elif tc_id:
                    target_idx = len(tool_calls_list)
                    id_to_index[tc_id] = target_idx
                elif explicit_idx is not None and explicit_idx == 0 and not tool_calls_list:
                    target_idx = 0
                elif current_idx >= 0:
                    target_idx = current_idx
                else:
                    target_idx = 0

                while len(tool_calls_list) <= target_idx:
                    tool_calls_list.append({
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })

                current_idx = target_idx
                entry = tool_calls_list[target_idx]

                if tc_id and not entry["id"]:
                    entry["id"] = tc_id
                elif tc_id and entry["id"] != tc_id:
                    entry["id"] = tc_id

                if tc_delta.function and tc_delta.function.name:
                    f_name = tc_delta.function.name
                    if not entry["function"]["name"]:
                        entry["function"]["name"] = f_name
                    elif entry["function"]["name"] != f_name:
                        if not entry["function"]["name"].endswith(f_name):
                            entry["function"]["name"] += f_name

                if tc_delta.function and tc_delta.function.arguments:
                    entry["function"]["arguments"] += tc_delta.function.arguments

    assembled_tool_calls = [tc for tc in tool_calls_list if tc["function"]["name"]]

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) or None,
    }
    if assembled_tool_calls:
        assistant_msg["tool_calls"] = assembled_tool_calls

    return assistant_msg, usage


if __name__ == "__main__":
    config = AgentConfig.from_env()
    client = create_client(config)
    SYSTEM_PROMPT = "You are a helpful coding assistant."

    user_input = input("You: ")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    message, usage = call_llm(client, config.model, messages)
    print(f"\nAssistant: {message.content}")
    print(f"\nUsage: {usage}")
