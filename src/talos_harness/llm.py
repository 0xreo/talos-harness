import atexit
import json
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI

from talos_harness.config import AgentConfig
from talos_harness.logs import get_logger

_log = get_logger("llm")
_REAL_HTTPX_CLIENT = httpx.Client
_ANTHROPIC_CLIENT: httpx.Client | None = None
_ANTHROPIC_CLIENT_LOCK = threading.Lock()


def _get_anthropic_client() -> httpx.Client | None:
    """Return a shared pooled httpx.Client when httpx.Client is not monkeypatched."""
    if httpx.Client is not _REAL_HTTPX_CLIENT:
        return None
    global _ANTHROPIC_CLIENT
    with _ANTHROPIC_CLIENT_LOCK:
        if _ANTHROPIC_CLIENT is None or _ANTHROPIC_CLIENT.is_closed:
            _ANTHROPIC_CLIENT = _REAL_HTTPX_CLIENT(timeout=60.0)
        return _ANTHROPIC_CLIENT


def _close_anthropic_client() -> None:
    global _ANTHROPIC_CLIENT
    with _ANTHROPIC_CLIENT_LOCK:
        if _ANTHROPIC_CLIENT is not None and not _ANTHROPIC_CLIENT.is_closed:
            _ANTHROPIC_CLIENT.close()
        _ANTHROPIC_CLIENT = None


atexit.register(_close_anthropic_client)


class ContextOverflowError(Exception):
    pass


class CancelledError(Exception):
    pass


class AnthropicAPIError(RuntimeError):
    def __init__(self, status_code: int, body: str, response: httpx.Response | None = None) -> None:
        self.status_code = status_code
        self.body = body
        self.response = response
        super().__init__(f"Anthropic API error {status_code}: {body}")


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
    return OpenAI(
        api_key=config.api_key or "unconfigured",
        base_url=config.base_url or None,
        default_headers=config.default_headers or None,
        timeout=60.0,
        max_retries=0,
    )


def _extract_usage(usage_data: Any) -> UsageStats:
    details = getattr(usage_data, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    return UsageStats(
        prompt_tokens=getattr(usage_data, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage_data, "completion_tokens", 0) or 0,
        cached_tokens=cached,
    )


_OVERFLOW_RE = re.compile(
    r"(?i)(context length|too many tokens|maximum context|prompt is too long|exceeds?.*token|too long|reduce the length|input token count)"
)


def _check_overflow(e: BadRequestError) -> None:
    if getattr(e, "status_code", None) == 413 or _OVERFLOW_RE.search(str(e)):
        raise ContextOverflowError(str(e)) from e


@dataclass
class _CompatFunction:
    name: str
    arguments: str


@dataclass
class _CompatToolCall:
    id: str
    function: _CompatFunction
    type: str = "function"


@dataclass
class _CompatMessage:
    content: str | None = None
    tool_calls: list[_CompatToolCall] | None = None

    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in self.tool_calls
            ]
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


def _is_anthropic_target(client: Any, provider: str = "") -> bool:
    if provider == "anthropic":
        return True
    base = str(getattr(client, "base_url", "") or "").lower()
    return "api.anthropic.com" in base


def _extract_anthropic_error_overflow(status_code: int, err_txt: str) -> None:
    if status_code in (400, 413) and _OVERFLOW_RE.search(err_txt):
        raise ContextOverflowError(err_txt)


def _execute_with_retry(
    fn: Callable[[], Any],
    *,
    client: OpenAI | None = None,
    cancel_event: threading.Event | None = None,
    on_retry: Callable[[int, float, str], None] | None = None,
    rotate_key: Callable[[int], str | None] | None = None,
    max_retries: int = 5,
    has_partial_output: Callable[[], bool] | None = None,
) -> Any:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Cancelled before request")
    for attempt in range(max_retries):
        try:
            return fn()
        except BadRequestError as e:
            _check_overflow(e)
            raise
        except (APIConnectionError, APITimeoutError, httpx.TransportError, httpx.TimeoutException) as e:
            if (has_partial_output and has_partial_output()) or attempt >= max_retries - 1:
                raise
            delay = _compute_retry_delay(e, attempt)
            _log.warning("Transient error (attempt %d): %s; retrying in %.1fs", attempt + 1, e, delay)
            if on_retry is not None:
                on_retry(attempt + 1, delay, type(e).__name__)
            _sleep_cancellable(delay, cancel_event)
        except (APIStatusError, AnthropicAPIError) as e:
            status = e.status_code
            if status in (401, 429) and rotate_key is not None and client is not None:
                new_key = rotate_key(status)
                if new_key and new_key != client.api_key:
                    client.api_key = new_key
                    if on_retry is not None:
                        on_retry(attempt + 1, 0.0, f"HTTP {status} (rotated key)")
                    continue
            if status in (429, 500, 502, 503, 504, 529) and attempt < max_retries - 1:
                delay = _compute_retry_delay(e, attempt)
                _log.warning("HTTP %d (attempt %d); retrying in %.1fs", status, attempt + 1, delay)
                if on_retry is not None:
                    on_retry(attempt + 1, delay, f"HTTP {status}")
                _sleep_cancellable(delay, cancel_event)
                continue
            if status == 413:
                raise ContextOverflowError(str(e)) from e
            raise


_ANTHROPIC_THINKING_BUDGETS: dict[str, int] = {
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "max": 32768,
}


class _AnthropicTransport:
    """Single-attempt sync and streaming transport for Anthropic Messages API."""

    @staticmethod
    def _headers(api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def sync_once(
        self,
        api_key: str,
        base_url: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 8192,
        thinking_variant: str = "",
    ) -> tuple[_CompatMessage, UsageStats]:
        url = f"{base_url.rstrip('/')}/messages"
        body = _to_anthropic_payload(
            model, messages, tools, stream=False, max_tokens=max_tokens, thinking_variant=thinking_variant
        )
        shared = _get_anthropic_client()
        if shared is not None:
            resp = shared.post(url, headers=self._headers(api_key), json=body)
        else:
            with httpx.Client(timeout=60.0) as hc:
                resp = hc.post(url, headers=self._headers(api_key), json=body)
        if resp.status_code >= 400:
            _extract_anthropic_error_overflow(resp.status_code, resp.text)
            raise AnthropicAPIError(resp.status_code, resp.text, response=resp)
        data = resp.json()
        text_parts: list[str] = []
        tool_calls: list[_CompatToolCall] = []
        for blk in data.get("content") or []:
            btype = blk.get("type")
            if btype == "text" and blk.get("text"):
                text_parts.append(str(blk["text"]))
            elif btype == "tool_use":
                tool_calls.append(
                    _CompatToolCall(
                        id=str(blk.get("id", "")),
                        function=_CompatFunction(
                            name=str(blk.get("name", "")),
                            arguments=json.dumps(blk.get("input") or {}),
                        ),
                    )
                )
        u = data.get("usage") or {}
        cached = u.get("cache_read_input_tokens", 0) or 0
        prompt_tokens = (u.get("input_tokens", 0) or 0) + cached + (u.get("cache_creation_input_tokens", 0) or 0)
        usage = UsageStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=u.get("output_tokens", 0) or 0,
            cached_tokens=cached,
        )
        return _CompatMessage(content="".join(text_parts) or None, tool_calls=tool_calls or None), usage

    def stream_once(
        self,
        api_key: str,
        base_url: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        on_tool_call_ready: Callable[[dict[str, Any]], None] | None = None,
        max_tokens: int = 8192,
        content_parts: list[str] | None = None,
        tool_calls_list: list[dict[str, Any]] | None = None,
        thinking_variant: str = "",
    ) -> tuple[dict[str, Any], UsageStats]:
        url = f"{base_url.rstrip('/')}/messages"
        body = _to_anthropic_payload(
            model, messages, tools, stream=True, max_tokens=max_tokens, thinking_variant=thinking_variant
        )
        c_parts = content_parts if content_parts is not None else []
        tc_list = tool_calls_list if tool_calls_list is not None else []
        block_idx_to_tc: dict[int, int] = {}
        usage = UsageStats(prompt_tokens=0, completion_tokens=0, cached_tokens=0)

        with httpx.Client(timeout=60.0) as hc:
            with hc.stream("POST", url, headers=self._headers(api_key), json=body) as resp:
                if resp.status_code >= 400:
                    err_txt = resp.read().decode("utf-8", errors="replace")
                    _extract_anthropic_error_overflow(resp.status_code, err_txt)
                    raise AnthropicAPIError(resp.status_code, err_txt, response=resp)

                for raw_line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise CancelledError("Cancelled by user")
                    if not raw_line.startswith("data: "):
                        continue
                    data_str = raw_line[6:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        ev = json.loads(data_str)
                    except json.JSONDecodeError as je:
                        _log.warning("Skipping malformed Anthropic SSE chunk: %s", je)
                        continue
                    etype = ev.get("type")
                    if etype == "message_start":
                        u = (ev.get("message") or {}).get("usage") or {}
                        usage.prompt_tokens = (
                            u.get("input_tokens", 0)
                            + u.get("cache_read_input_tokens", 0)
                            + u.get("cache_creation_input_tokens", 0)
                        )
                        usage.cached_tokens = u.get("cache_read_input_tokens", 0)
                    elif etype == "content_block_start":
                        b_idx = ev.get("index", 0)
                        blk = ev.get("content_block") or {}
                        if blk.get("type") == "tool_use":
                            tc_idx = len(tc_list)
                            block_idx_to_tc[b_idx] = tc_idx
                            tc_list.append({
                                "id": blk.get("id", ""),
                                "type": "function",
                                "function": {"name": blk.get("name", ""), "arguments": ""},
                            })
                    elif etype == "content_block_delta":
                        b_idx = ev.get("index", 0)
                        delta = ev.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            txt = delta["text"]
                            c_parts.append(txt)
                            if on_delta is not None:
                                on_delta(txt)
                        elif delta.get("type") == "input_json_delta" and b_idx in block_idx_to_tc:
                            tc_idx = block_idx_to_tc[b_idx]
                            tc_list[tc_idx]["function"]["arguments"] += delta.get("partial_json", "")
                    elif etype == "content_block_stop":
                        b_idx = ev.get("index", 0)
                        if b_idx in block_idx_to_tc and on_tool_call_ready is not None:
                            tc = tc_list[block_idx_to_tc[b_idx]]
                            if not tc["function"]["arguments"]:
                                tc["function"]["arguments"] = "{}"
                            on_tool_call_ready(dict(tc, function=dict(tc["function"])))
                    elif etype == "message_delta":
                        u = ev.get("usage") or {}
                        if "output_tokens" in u:
                            usage.completion_tokens = u["output_tokens"]

        for tc in tc_list:
            if not tc["function"]["arguments"]:
                tc["function"]["arguments"] = "{}"
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(c_parts) or None,
        }
        if tc_list:
            assistant_msg["tool_calls"] = tc_list
        return assistant_msg, usage


class _OpenAITransport:
    """Single-attempt sync and streaming transport for OpenAI-compatible Chat Completions."""

    def sync_once(
        self,
        client: OpenAI,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        thinking_variant: str = "",
    ) -> tuple[Any, UsageStats]:
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        if thinking_variant:
            kwargs["reasoning_effort"] = thinking_variant
        try:
            response = client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            _check_overflow(e)
            if "reasoning" in str(e).lower() and "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort", None)
                response = client.chat.completions.create(**kwargs)
            else:
                raise
        return response.choices[0].message, _extract_usage(response.usage)

    def stream_open_once(self, client: OpenAI, kwargs: dict[str, Any]) -> Any:
        try:
            return client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            _check_overflow(e)
            msg = str(e).lower()
            retried = False
            if "stream_options" in msg and "stream_options" in kwargs:
                kwargs.pop("stream_options", None)
                retried = True
            if "reasoning" in msg and "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort", None)
                retried = True
            if retried:
                return client.chat.completions.create(**kwargs)
            raise


def _call_anthropic_sync(
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    cancel_event: threading.Event | None = None,
    on_retry: Callable[[int, float, str], None] | None = None,
    rotate_key: Callable[[int], str | None] | None = None,
    max_retries: int = 5,
    max_tokens: int = 8192,
    client: OpenAI | None = None,
    thinking_variant: str = "",
) -> tuple[_CompatMessage, UsageStats]:
    transport = _AnthropicTransport()
    return _execute_with_retry(
        lambda: transport.sync_once(
            str(client.api_key) if client is not None else api_key,
            base_url,
            model,
            messages,
            tools,
            max_tokens=max_tokens,
            thinking_variant=thinking_variant,
        ),
        client=client,
        cancel_event=cancel_event,
        on_retry=on_retry,
        rotate_key=rotate_key,
        max_retries=max_retries,
    )


def call_llm(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    provider: str = "",
    cancel_event: threading.Event | None = None,
    on_retry: Callable[[int, float, str], None] | None = None,
    rotate_key: Callable[[int], str | None] | None = None,
    max_retries: int = 5,
    max_tokens: int = 8192,
    thinking_variant: str = "",
):
    if _is_anthropic_target(client, provider):
        return _call_anthropic_sync(
            api_key=str(client.api_key),
            base_url=str(client.base_url),
            model=model,
            messages=messages,
            tools=tools,
            cancel_event=cancel_event,
            on_retry=on_retry,
            rotate_key=rotate_key,
            max_retries=max_retries,
            max_tokens=max_tokens,
            client=client,
            thinking_variant=thinking_variant,
        )

    transport = _OpenAITransport()
    return _execute_with_retry(
        lambda: transport.sync_once(
            client, model, messages, tools, thinking_variant=thinking_variant
        ),
        client=client,
        cancel_event=cancel_event,
        on_retry=on_retry,
        rotate_key=rotate_key,
        max_retries=max_retries,
    )


def _compute_retry_delay(exc: Any, attempt: int) -> float:
    resp = getattr(exc, "response", exc)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw_after = headers.get("retry-after")
        if raw_after is not None:
            try:
                val = float(raw_after)
                return max(0.5, min(60.0, val))
            except ValueError:
                pass
    base = min(30.0, 1.0 * (2**attempt))
    return base * random.uniform(0.5, 1.0)


def _sleep_cancellable(seconds: float, cancel_event: threading.Event | None) -> None:
    if cancel_event is None:
        time.sleep(seconds)
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cancel_event.is_set():
            raise CancelledError("Cancelled during retry backoff")
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def _convert_anthropic_user_blocks(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return [{"type": "text", "text": str(content or "")}]
    blocks: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            blocks.append({"type": "text", "text": str(item)})
            continue
        if item.get("type") == "image_url":
            url = str((item.get("image_url") or {}).get("url", ""))
            if url.startswith("data:") and ";base64," in url:
                header, b64 = url.split(";base64,", 1)
                mime = header[5:] or "image/png"
                blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                })
            elif url:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
        else:
            blocks.append(item)
    return blocks


def _append_anthropic_user(anth_msgs: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
    if not blocks:
        return
    if anth_msgs and anth_msgs[-1]["role"] == "user":
        prev = anth_msgs[-1]["content"]
        if isinstance(prev, str):
            anth_msgs[-1]["content"] = [{"type": "text", "text": prev}, *blocks]
        else:
            prev.extend(blocks)
    else:
        anth_msgs.append({"role": "user", "content": blocks})


def _to_anthropic_payload(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    stream: bool,
    max_tokens: int = 8192,
    thinking_variant: str = "",
) -> dict[str, Any]:
    system_text = ""
    anth_msgs: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            system_text = str(m.get("content") or "")
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": str(m["content"])})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    inp = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    inp = {}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "input": inp,
                })
            if blocks:
                anth_msgs.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id", ""),
                "content": str(m.get("content") or ""),
            }
            _append_anthropic_user(anth_msgs, [block])
        elif role == "user":
            content = m.get("content")
            if isinstance(content, list):
                _append_anthropic_user(anth_msgs, _convert_anthropic_user_blocks(content))
            elif anth_msgs and anth_msgs[-1]["role"] == "user":
                _append_anthropic_user(anth_msgs, [{"type": "text", "text": str(content or "")}])
            else:
                anth_msgs.append({"role": "user", "content": str(content or "")})

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": anth_msgs,
        "stream": stream,
    }
    budget = _ANTHROPIC_THINKING_BUDGETS.get(thinking_variant)
    if budget:
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        if payload["max_tokens"] <= budget:
            payload["max_tokens"] = budget + 4096
    if system_text:
        payload["system"] = [
            {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}
        ]
    if tools:
        payload["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
    return payload


def _call_anthropic_stream(
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    on_delta: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    on_tool_call_ready: Callable[[dict[str, Any]], None] | None = None,
    on_retry: Callable[[int, float, str], None] | None = None,
    rotate_key: Callable[[int], str | None] | None = None,
    max_retries: int = 5,
    client: OpenAI | None = None,
    max_tokens: int = 8192,
    thinking_variant: str = "",
) -> tuple[dict[str, Any], UsageStats]:
    transport = _AnthropicTransport()
    content_parts: list[str] = []
    tool_calls_list: list[dict[str, Any]] = []
    return _execute_with_retry(
        lambda: transport.stream_once(
            str(client.api_key) if client is not None else api_key,
            base_url,
            model,
            messages,
            tools,
            on_delta=on_delta,
            cancel_event=cancel_event,
            on_tool_call_ready=on_tool_call_ready,
            max_tokens=max_tokens,
            content_parts=content_parts,
            tool_calls_list=tool_calls_list,
            thinking_variant=thinking_variant,
        ),
        client=client,
        cancel_event=cancel_event,
        on_retry=on_retry,
        rotate_key=rotate_key,
        max_retries=max_retries,
        has_partial_output=lambda: bool(content_parts or tool_calls_list),
    )


def call_llm_stream(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    on_delta: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    on_tool_call_ready: Callable[[dict[str, Any]], None] | None = None,
    provider: str = "",
    on_retry: Callable[[int, float, str], None] | None = None,
    rotate_key: Callable[[int], str | None] | None = None,
    max_retries: int = 5,
    max_tokens: int = 8192,
    thinking_variant: str = "",
) -> tuple[dict[str, Any], UsageStats]:
    if _is_anthropic_target(client, provider):
        return _call_anthropic_stream(
            api_key=str(client.api_key),
            base_url=str(client.base_url),
            model=model,
            messages=messages,
            tools=tools,
            on_delta=on_delta,
            cancel_event=cancel_event,
            on_tool_call_ready=on_tool_call_ready,
            on_retry=on_retry,
            rotate_key=rotate_key,
            max_retries=max_retries,
            client=client,
            max_tokens=max_tokens,
            thinking_variant=thinking_variant,
        )

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        kwargs["tools"] = tools
    if thinking_variant:
        kwargs["reasoning_effort"] = thinking_variant

    transport = _OpenAITransport()
    stream = _execute_with_retry(
        lambda: transport.stream_open_once(client, kwargs),
        client=client,
        cancel_event=cancel_event,
        on_retry=on_retry,
        rotate_key=rotate_key,
        max_retries=max_retries,
    )

    assert stream is not None

    content_parts: list[str] = []
    tool_calls_list: list[dict[str, Any]] = []
    id_to_index: dict[str, int] = {}
    emitted_indices: set[int] = set()
    current_idx: int = -1
    usage = UsageStats(prompt_tokens=0, completion_tokens=0, cached_tokens=0)

    def _emit_ready(idx: int) -> None:
        if on_tool_call_ready is None or idx in emitted_indices or idx < 0 or idx >= len(tool_calls_list):
            return
        tc = tool_calls_list[idx]
        if tc["function"]["name"]:
            emitted_indices.add(idx)
            on_tool_call_ready(dict(tc, function=dict(tc["function"])))

    try:
        for chunk in stream:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Cancelled by user")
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

                    if current_idx >= 0 and target_idx != current_idx:
                        _emit_ready(current_idx)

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

            if chunk.choices[0].finish_reason == "tool_calls" and current_idx >= 0:
                _emit_ready(current_idx)
    finally:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn) and cancel_event is not None and cancel_event.is_set():
            try:
                close_fn()
            except Exception:
                pass

    for idx in range(len(tool_calls_list)):
        _emit_ready(idx)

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
