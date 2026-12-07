from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openai import BadRequestError, OpenAI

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

    try:
        stream = client.chat.completions.create(**kwargs)
    except BadRequestError as e:
        _check_overflow(e)
        if "stream_options" in str(e).lower():
            kwargs.pop("stream_options", None)
            stream = client.chat.completions.create(**kwargs)
        else:
            raise

    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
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

        for tc_delta in delta.tool_calls or []:
            idx = tc_delta.index
            entry = tool_calls_acc.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc_delta.id:
                entry["id"] += tc_delta.id
            if tc_delta.function:
                if tc_delta.function.name:
                    entry["function"]["name"] += tc_delta.function.name
                if tc_delta.function.arguments:
                    entry["function"]["arguments"] += tc_delta.function.arguments

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) or None,
    }
    if tool_calls_acc:
        assistant_msg["tool_calls"] = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]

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
