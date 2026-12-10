from talos_harness.llm import UsageStats, call_llm_stream
from tests.fakes import (
    FakeChoice,
    FakeChunk,
    FakeDelta,
    FakeFunctionDelta,
    FakeOpenAIClient,
    FakePromptTokensDetails,
    FakeStream,
    FakeToolCallDelta,
    FakeUsage,
)


def test_usage_stats_cache_rate():
    stats = UsageStats(prompt_tokens=1000, completion_tokens=50, cached_tokens=750)
    assert stats.cache_hit_rate == 75.0
    assert "75.0%" in stats.format_summary()
    assert UsageStats(0, 0, 0).cache_hit_rate == 0.0


def test_stream_reassembly_openai_index_and_gemini_id():
    chunks = [
        FakeChunk(
            choices=[
                FakeChoice(
                    delta=FakeDelta(
                        tool_calls=[
                            FakeToolCallDelta(
                                id="call_1",
                                index=0,
                                function=FakeFunctionDelta(name="read_file", arguments='{"path":'),
                            )
                        ]
                    )
                )
            ]
        ),
        FakeChunk(
            choices=[
                FakeChoice(
                    delta=FakeDelta(
                        tool_calls=[
                            FakeToolCallDelta(
                                id=None,
                                index=0,
                                function=FakeFunctionDelta(name="read_file", arguments='"a.py"}'),
                            )
                        ]
                    )
                )
            ]
        ),
        FakeChunk(
            choices=[
                FakeChoice(
                    delta=FakeDelta(
                        tool_calls=[
                            FakeToolCallDelta(
                                id="call_2",
                                index=0,
                                function=FakeFunctionDelta(name="glob", arguments='{"pattern":"*.py"}'),
                            )
                        ]
                    )
                )
            ]
        ),
        FakeChunk(
            usage=FakeUsage(
                prompt_tokens=200,
                completion_tokens=30,
                prompt_tokens_details=FakePromptTokensDetails(cached_tokens=100),
            )
        ),
    ]
    client = FakeOpenAIClient([FakeStream(chunks)])
    msg, usage = call_llm_stream(client, "test-model", [{"role": "user", "content": "hi"}])

    assert len(msg["tool_calls"]) == 2
    assert msg["tool_calls"][0]["function"]["name"] == "read_file"
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"path":"a.py"}'
    assert msg["tool_calls"][1]["id"] == "call_2"
    assert msg["tool_calls"][1]["function"]["name"] == "glob"
    assert usage.cached_tokens == 100


def test_anthropic_payload_images_and_discovery_headers(monkeypatch):
    from talos_harness.llm import _to_anthropic_payload
    from talos_harness.providers import discover_provider_models

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.png"}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "Loaded image"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Attached:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
    ]
    payload = _to_anthropic_payload("claude-3-5-sonnet", msgs, tools=None, stream=False)
    assert len(payload["messages"]) == 2  # tool_result + image followup merged into single user message
    user_blocks = payload["messages"][1]["content"]
    assert user_blocks[0]["type"] == "tool_result"
    assert any(b.get("type") == "image" and b["source"]["type"] == "base64" for b in user_blocks)

    seen_headers = {}

    class FakeHTTPResp:
        def json(self):
            return {"data": [{"id": "claude-sonnet-4", "display_name": "Claude Sonnet 4"}]}

        def raise_for_status(self):
            return None

    class FakeHttpxClient:
        def __init__(self, **kwargs):
            seen_headers.update({k.lower(): v for k, v in (kwargs.get("headers") or {}).items()})

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def get(self, url):
            return FakeHTTPResp()

    monkeypatch.setattr("talos_harness.providers.httpx.Client", FakeHttpxClient)
    models = discover_provider_models("anthropic", "sk-ant-123", registry={})
    assert seen_headers.get("x-api-key") == "sk-ant-123"
    assert "anthropic-version" in seen_headers
    assert len(models) == 1 and models[0].name == "Claude Sonnet 4"


def test_anthropic_stream_sync_and_openai_rotation_fallback(monkeypatch):
    import json

    from openai import BadRequestError

    from talos_harness.llm import call_llm

    sse_lines = [
        'data: {"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":5,"cache_creation_input_tokens":0}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_1","name":"glob"}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"pattern\\":\\"*.py\\"}"}}',
        'data: {"type":"content_block_stop","index":0}',
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Done"}}',
        'data: {"type":"message_delta","usage":{"output_tokens":7}}',
    ]

    class FakeAnthropicResp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def iter_lines(self):
            return iter(sse_lines)

        def json(self):
            return {
                "content": [{"type": "text", "text": "Summary ok"}],
                "usage": {"input_tokens": 12, "output_tokens": 4, "cache_read_input_tokens": 3},
            }

    class FakeAnthropicClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def stream(self, method, url, headers=None, json=None):
            return FakeAnthropicResp()

        def post(self, url, headers=None, json=None):
            return FakeAnthropicResp()

    monkeypatch.setattr("talos_harness.llm.httpx.Client", FakeAnthropicClient)
    ant_client = FakeOpenAIClient([], api_key="ant-1", base_url="https://api.anthropic.com/v1")
    msg, u = call_llm_stream(ant_client, "claude-sonnet", [{"role": "user", "content": "hi"}], provider="anthropic")  # type: ignore[arg-type]
    assert msg["content"] == "Done"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"pattern": "*.py"}
    assert u.prompt_tokens == 15 and u.cached_tokens == 5 and u.completion_tokens == 7

    sync_msg, sync_u = call_llm(ant_client, "claude-sonnet", [{"role": "user", "content": "hi"}], provider="anthropic")  # type: ignore[arg-type]
    assert sync_msg.content == "Summary ok" and sync_u.prompt_tokens == 15

    # stream_options BadRequestError fallback
    import httpx

    fake_resp = httpx.Response(
        400,
        request=httpx.Request("POST", "https://api.example/v1/chat/completions"),
    )
    err = BadRequestError("unsupported stream_options", response=fake_resp, body=None)
    stream_ok = FakeStream([FakeChunk(choices=[FakeChoice(delta=FakeDelta(content="ok"))])])
    fallback_client = FakeOpenAIClient([err, stream_ok])
    m2, _ = call_llm_stream(fallback_client, "m", [{"role": "user", "content": "hi"}])  # type: ignore[arg-type]
    assert m2["content"] == "ok"
    assert "stream_options" not in fallback_client.completions.calls[1]
