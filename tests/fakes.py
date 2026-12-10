from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeFunctionDelta:
    name: str | None = None
    arguments: str | None = None


@dataclass
class FakeToolCallDelta:
    id: str | None = None
    index: int | None = None
    function: FakeFunctionDelta | None = None


@dataclass
class FakeDelta:
    content: str | None = None
    tool_calls: list[FakeToolCallDelta] | None = None


@dataclass
class FakeChoice:
    delta: FakeDelta
    finish_reason: str | None = None


@dataclass
class FakePromptTokensDetails:
    cached_tokens: int = 0


@dataclass
class FakeUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_tokens_details: FakePromptTokensDetails | None = None


@dataclass
class FakeChunk:
    choices: list[FakeChoice] = field(default_factory=list)
    usage: FakeUsage | None = None


@dataclass
class FakeMessage:
    content: str | None = None
    tool_calls: list[Any] | None = None

    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        if exclude_none:
            return {k: v for k, v in data.items() if v is not None}
        return data


@dataclass
class FakeCompletionChoice:
    message: FakeMessage


@dataclass
class FakeCompletionResponse:
    choices: list[FakeCompletionChoice]
    usage: FakeUsage


class FakeStream:
    def __init__(self, chunks: list[FakeChunk]) -> None:
        self._chunks = iter(chunks)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self) -> FakeChunk:
        if self.closed:
            raise StopIteration
        return next(self._chunks)

    def close(self) -> None:
        self.closed = True


class ScriptedCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise RuntimeError("No more scripted responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(kwargs)
        return item


class FakeOpenAIClient:
    def __init__(self, responses: list[Any], api_key: str = "fake-key", base_url: str = "https://fake.local/v1") -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.completions = ScriptedCompletions(responses)
        self.chat = type("Chat", (), {"completions": self.completions})()
