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
        msg = str(e).lower()
        if any(k in msg for k in ("context length", "too many tokens", "maximum context")):
            raise ContextOverflowError(str(e)) from e
        raise
    message = response.choices[0].message

    usage_data = response.usage
    details = getattr(usage_data, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0

    usage = UsageStats(
        prompt_tokens=getattr(usage_data, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage_data, "completion_tokens", 0) or 0,
        cached_tokens=cached,
    )
    return message, usage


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
