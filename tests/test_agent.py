import threading
from pathlib import Path

from talos_harness.agent import Agent
from talos_harness.config import AgentConfig
from tests.fakes import FakeCompletionChoice, FakeCompletionResponse, FakeMessage, FakeUsage


def test_switch_model_updates_config_and_subagent_route(monkeypatch, tmp_path):
    monkeypatch.setattr("talos_harness.auth.STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr("talos_harness.agent.get_credential", lambda pid: f"key-{pid}")
    monkeypatch.setattr("talos_harness.agent.lookup_context_window", lambda pid, mid: 256_000)

    cfg = AgentConfig(
        api_key="old-key",
        base_url="https://old.example/v1",
        model="old-model",
        workspace_dir=tmp_path,
        provider="google",
    )
    agent = Agent(cfg)
    agent.switch_model("groq", "llama-3.3-70b-versatile")

    assert agent.config.api_key == "key-groq"
    assert "groq.com" in agent.config.base_url
    assert agent.config.model == "llama-3.3-70b-versatile"
    assert agent.config.provider == "groq"
    assert agent.config.context_window == 256_000

    captured = {}

    def fake_call_llm(client, model, messages, tools=None):
        captured["base_url"] = str(client.base_url)
        captured["api_key"] = client.api_key
        captured["model"] = model
        return FakeMessage(content="subagent ok"), FakeUsage(10, 5)

    monkeypatch.setattr("talos_harness.subagent.call_llm", fake_call_llm)
    out = agent.tools["task"].fn(prompt="check workspace")
    assert out == "subagent ok"
    assert captured["api_key"] == "key-groq"
    assert "groq.com" in captured["base_url"]
    assert captured["model"] == "llama-3.3-70b-versatile"


def test_from_env_uses_auth_json_without_llm_api_key(monkeypatch, tmp_path):
    for var in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "CEREBRAS_API_KEY",
        "GROQ_API_KEY",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("talos_harness.auth.AUTH_FILE", tmp_path / "auth.json")
    (tmp_path / "auth.json").write_text('{"groq": "gsk_test_123"}', encoding="utf-8")

    cfg = AgentConfig.from_env(workspace_dir=tmp_path)
    assert cfg.provider == "groq"
    assert cfg.api_key == "gsk_test_123"
    assert "groq.com" in cfg.base_url


def test_parallel_batch_respects_mutating_barrier(tmp_path):
    (tmp_path / "a.txt").write_text("v1", encoding="utf-8")
    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    agent = Agent(cfg)

    calls = [
        {"id": "1", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}},
        {"id": "2", "function": {"name": "write_file", "arguments": '{"path": "a.txt", "content": "v2"}'}},
        {"id": "3", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}},
    ]
    from talos_harness.history import ToolOutputSpiller

    spiller = ToolOutputSpiller(tmp_path / ".talos" / "tmp")
    msgs, _ = agent._execute_tool_batch(calls, spiller)
    assert "v1" in msgs[0]["content"]
    assert "v2" in msgs[2]["content"]


def test_cancel_event_stops_run_turn(tmp_path):
    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    agent = Agent(cfg)
    ev = threading.Event()
    ev.set()
    res = agent.run_turn([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], cancel_event=ev)
    assert res == "[Cancelled by user]"


def test_fake_completion_response_helper():
    r = FakeCompletionResponse(choices=[FakeCompletionChoice(FakeMessage("ok"))], usage=FakeUsage(1, 1))
    assert r.choices[0].message.content == "ok"


def test_last_model_persists_across_restarts(monkeypatch, tmp_path):
    for var in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "CEREBRAS_API_KEY",
        "GROQ_API_KEY",
        "GITHUB_TOKEN",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("talos_harness.auth.AUTH_FILE", tmp_path / "auth.json")
    monkeypatch.setattr("talos_harness.auth.STATE_FILE", tmp_path / "state.json")
    (tmp_path / "auth.json").write_text(
        '{"google": "gk_1", "openrouter": "or_1"}',
        encoding="utf-8",
    )

    cfg1 = AgentConfig.from_env(workspace_dir=tmp_path)
    ag = Agent(cfg1)
    ag.switch_model("openrouter", "openrouter/free")

    cfg2 = AgentConfig.from_env(workspace_dir=tmp_path)
    assert cfg2.provider == "openrouter"
    assert cfg2.model == "openrouter/free"
    assert cfg2.api_key == "or_1"


def test_rewind_ignores_earlier_mutating_checkpoint_on_readonly_turn():
    from talos_harness.session import rewind

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "edit a.py"},
        {"role": "assistant", "content": "edited"},
        {"role": "user", "content": "explain a.py"},
        {"role": "assistant", "content": "explanation"},
    ]
    ckpts = [{"user_idx": 1, "tree_sha": "sha_turn1", "steps": ["sha_turn1"]}]
    m2, c2, sha = rewind(msgs, steps=1, checkpoints=ckpts)
    assert len(m2) == 3  # dropped Turn 2 only
    assert sha is None  # did NOT revert Turn 1's disk edits
    assert len(c2) == 1

    m3, c3, sha2 = rewind(m2, steps=1, checkpoints=c2)
    assert len(m3) == 1
    assert sha2 == "sha_turn1"
    assert c3 == []


def test_pyproject_script_entrypoint_importable():
    import tomllib

    data = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    target = data["project"]["scripts"]["talos-harness"]
    mod_name, attr = target.split(":", 1)
    mod = __import__(mod_name, fromlist=[attr])
    assert callable(getattr(mod, attr))


def test_stream_tool_events_emit_after_stream_end(monkeypatch, tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    events: list[str] = []
    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    ag = Agent(cfg, on_event=lambda et, _: events.append(et))

    from tests.fakes import (
        FakeChoice,
        FakeChunk,
        FakeDelta,
        FakeFunctionDelta,
        FakeOpenAIClient,
        FakeStream,
        FakeToolCallDelta,
    )

    step1 = FakeStream([
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(content="Let me check."))]),
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(tool_calls=[FakeToolCallDelta(id="c1", index=0, function=FakeFunctionDelta("read_file", '{"path":"a.txt"}'))]))]),
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(), finish_reason="tool_calls")]),
    ])
    step2 = FakeStream([
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(content="All good."))]),
    ])
    ag.client = FakeOpenAIClient([step1, step2])  # type: ignore[assignment]
    res = ag.run_turn([{"role": "system", "content": "sys"}, {"role": "user", "content": "read"}])
    assert res == "All good."
    assert events.index("stream_end") < events.index("tool_call") < events.index("tool_result")


def test_config_invalid_context_window_and_confirm_edits(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_BASE_URL", "https://x/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "not-a-number")
    monkeypatch.setenv("TALOS_CONFIRM_EDITS", "true")
    cfg = AgentConfig.from_env(workspace_dir=tmp_path)
    assert cfg.context_window == 128_000
    assert cfg.confirm_edits is True


def test_providers_failed_discovery_not_cached_empty(monkeypatch, tmp_path):
    from talos_harness import providers

    monkeypatch.setattr(providers, "DISCOVERED_CACHE_FILE", tmp_path / "disc.json")
    monkeypatch.setattr(providers, "MODELS_CACHE_FILE", tmp_path / "models.json")
    providers.invalidate_model_cache()
    monkeypatch.setenv("GROQ_API_KEY", "gsk_1")
    monkeypatch.setattr(providers, "load_models_dev_registry", lambda: {})
    monkeypatch.setattr(providers, "discover_provider_models", lambda *a, **kw: [])

    res = providers.discover_all_connected_models(force=True)
    assert res == []
    assert not (tmp_path / "disc.json").exists()


def test_run_turn_overflow_recovery_and_image_followup(monkeypatch, tmp_path):
    import base64

    from talos_harness.llm import ContextOverflowError
    from tests.fakes import (
        FakeChoice,
        FakeChunk,
        FakeCompletionChoice,
        FakeCompletionResponse,
        FakeDelta,
        FakeFunctionDelta,
        FakeOpenAIClient,
        FakeStream,
        FakeToolCallDelta,
    )

    png_bytes = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    (tmp_path / "dot.png").write_bytes(png_bytes)

    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    events: list[tuple[str, dict]] = []
    ag = Agent(cfg, on_event=lambda et, d: events.append((et, d)))

    step1 = FakeStream([
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(tool_calls=[FakeToolCallDelta(id="c1", index=0, function=FakeFunctionDelta("read_file", '{"path":"dot.png"}'))]))]),
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(), finish_reason="tool_calls")]),
    ])
    step2_overflow = ContextOverflowError("maximum context length exceeded")
    compact_resp = FakeCompletionResponse([FakeCompletionChoice(FakeMessage("handoff summary"))], FakeUsage(10, 5))
    step2_ok = FakeStream([FakeChunk(choices=[FakeChoice(delta=FakeDelta(content="Saw dot.png"))])])

    ag.client = FakeOpenAIClient([step1, step2_overflow, compact_resp, step2_ok])  # type: ignore[assignment]
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "older"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "inspect dot.png"},
    ]
    reply = ag.run_turn(msgs)
    assert reply == "Saw dot.png"
    assert any(et == "compacted" for et, _ in events)
    assert any(et == "turn_telemetry" and d["telemetry"].total_tool_calls == 1 for et, d in events)
    assert any(m.get("role") == "user" and isinstance(m.get("content"), list) for m in msgs)


def test_cli_argparse_model_and_dir_overrides(monkeypatch, tmp_path):
    import sys

    from talos_harness import cli

    captured: dict = {}

    class DummyApp:
        def __init__(self, config, resume_id=None):
            captured["model"] = config.model
            captured["dir"] = config.workspace_dir
            captured["resume"] = resume_id
            self.session_id = "s1"
            self.messages = []

        def run(self):
            pass

    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_BASE_URL", "https://x/v1")
    monkeypatch.setenv("LLM_MODEL", "default-m")
    monkeypatch.setattr("talos_harness.tui.TalosApp", DummyApp)
    monkeypatch.setattr("talos_harness.cli._print_exit_summary", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["talos", "-d", str(tmp_path), "-m", "override-m", "-r", "sess99"])

    cli.main()
    assert captured["model"] == "override-m"
    assert captured["dir"] == tmp_path.resolve()
    assert captured["resume"] == "sess99"


def test_execute_tool_with_policy_non_dict_json(tmp_path):
    from talos_harness.permissions import PermissionManager, execute_tool_with_policy
    from talos_harness.tools import Tool

    pm = PermissionManager(workspace_dir=tmp_path)
    tools = {"read_file": Tool("read_file", "", {}, lambda **_: "ok", read_only=True)}
    for bad in ("[]", '"hello"', "123"):
        out, args, is_err = execute_tool_with_policy("read_file", bad, tools, pm)
        assert is_err is True
        assert "JSON object" in out
        assert args == {}


def test_rebase_checkpoints_after_compaction_and_rewind():
    from talos_harness.session import rebase_checkpoints, rewind

    # Pre-compaction: [sys, u1, a1, u2, a2] (len=5); u1 at idx 1, u2 at idx 3
    ckpts = [
        {"user_idx": 1, "tree_sha": "sha_u1", "steps": ["sha_u1"]},
        {"user_idx": 3, "tree_sha": "sha_u2", "steps": ["sha_u2"]},
    ]
    # Compacted: [sys, <session-handoff>, u2, a2] (len=4)
    new_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "<session-handoff>\nsummary\n</session-handoff>"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    rebased = rebase_checkpoints(5, new_msgs, ckpts)
    assert len(rebased) == 1
    assert rebased[0]["user_idx"] == 2
    assert rebased[0]["tree_sha"] == "sha_u2"

    rewound, left_ckpts, target_sha = rewind(new_msgs, steps=1, checkpoints=rebased)
    assert len(rewound) == 2
    assert left_ckpts == []
    assert target_sha == "sha_u2"


def test_install_from_git_root_skill_md_no_collision(monkeypatch, tmp_path):
    from pathlib import Path

    from talos_harness.skills import SkillManager

    def fake_run(cmd, **kwargs):
        dest = Path(cmd[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "SKILL.md").write_text("---\nname: root-skill\ndescription: demo\n---\nbody\n", encoding="utf-8")

    monkeypatch.setattr("talos_harness.skills.subprocess.run", fake_run)
    mgr = SkillManager(workspace_dir=tmp_path, global_dir=tmp_path / "global_skills")
    res = mgr.install_from_git("owner/repo")
    assert "root-skill" in res
    assert (tmp_path / "global_skills" / "root-skill" / "SKILL.md").is_file()
    assert not (tmp_path / "global_skills" / "_temp_clone").exists()


def test_apply_patch_add_existing_and_multi_hunk(tmp_path):
    from talos_harness.tools import apply_patch

    (tmp_path / "exist.txt").write_text("hi\n", encoding="utf-8")
    err = apply_patch("*** Begin Patch\n*** Add File: exist.txt\n+new\n*** End Patch\n", tmp_path)
    assert err.startswith("Error: file already exists")

    (tmp_path / "multi.txt").write_text("header\ntarget\nfooter\ntarget\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Update File: multi.txt\n"
        "@@\n"
        " header\n"
        "-target\n"
        "+updated_once\n"
        "@@\n"
        " footer\n"
        "-target\n"
        "+updated_twice\n"
        "*** End Patch\n"
    )
    ok = apply_patch(patch, tmp_path)
    assert "Updated multi.txt" in ok
    assert (tmp_path / "multi.txt").read_text(encoding="utf-8") == "header\nupdated_once\nfooter\nupdated_twice\n"


def test_subagent_cancel_and_anthropic_sync_retry(monkeypatch, tmp_path):
    import threading

    import pytest

    from talos_harness.llm import AnthropicAPIError, call_llm
    from talos_harness.permissions import PermissionManager
    from talos_harness.subagent import run_subagent

    ev = threading.Event()
    ev.set()
    pm = PermissionManager(workspace_dir=tmp_path)
    cfg = AgentConfig(api_key="k1", base_url="https://api.anthropic.com/v1", model="claude-sonnet", workspace_dir=tmp_path, provider="anthropic")
    out = run_subagent("explore", cfg, {}, pm, cancel_event=ev)
    assert "cancelled" in out.lower()

    # Anthropic sync key rotation on 429 then error on 400
    calls: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, text: str = "", data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._data = data or {}
            self.headers: dict[str, str] = {}

        def json(self):
            return self._data

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, headers=None, json=None):
            calls.append(headers["x-api-key"])
            if len(calls) == 1:
                return FakeResp(429, "rate limited")
            return FakeResp(403, "forbidden")

    monkeypatch.setattr("talos_harness.llm.httpx.Client", FakeClient)
    from openai import OpenAI

    dummy = OpenAI(api_key="k1", base_url="https://api.anthropic.com/v1")
    with pytest.raises(AnthropicAPIError) as exc_info:
        call_llm(dummy, "claude-sonnet", [{"role": "user", "content": "hi"}], provider="anthropic", rotate_key=lambda code: "k2")
    assert exc_info.value.status_code == 403
    assert calls == ["k1", "k2"]


def test_mcp_discovery_race_safety(tmp_path):
    import threading
    import time

    from talos_harness.mcp_client import McpManager, McpToolSpec

    (tmp_path / ".talos").mkdir()
    (tmp_path / ".talos" / "mcp.json").write_text('{"mcpServers":{"s":{"command":"echo"}}}', encoding="utf-8")
    mgr = McpManager(tmp_path)

    def slow_discover():
        time.sleep(0.08)
        return [McpToolSpec(server="s", name="ro", description="d", input_schema={}, read_only=True)]

    mgr._run_coro = lambda coro, timeout=20.0: (coro.close(), slow_discover())[1]  # type: ignore[method-assign]
    results: list[bool] = []
    t1 = threading.Thread(target=lambda: mgr.search_tools("ro"))
    t2 = threading.Thread(target=lambda: results.append(mgr.is_read_only("s", "ro")))
    t1.start()
    time.sleep(0.01)
    t2.start()
    t1.join()
    t2.join()
    assert results == [True]


def test_path_utils_and_thread_safe_logger(tmp_path):
    import threading

    import pytest

    from talos_harness.logs import get_logger
    from talos_harness.path_utils import _format_diff_snippet, _resolve_path

    with pytest.raises(ValueError):
        _resolve_path("../escape.py", tmp_path, for_write=True)
    diff = _format_diff_snippet("a.py", "x = 1\n", "x = 2\n")
    assert "-x = 1" in diff and "+x = 2" in diff

    loggers = []
    threads = [threading.Thread(target=lambda: loggers.append(get_logger("sub"))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loggers) == 6
    assert len({lg.name for lg in loggers}) == 1


def test_custom_providers_json_loading_and_fallback(monkeypatch, tmp_path):
    import json

    from talos_harness import providers

    pfile = tmp_path / "providers.json"
    pfile.write_text(
        json.dumps({
            "ollama": {
                "name": "Ollama Local",
                "base_url": "http://localhost:11434/v1",
                "env_var": "OLLAMA_KEY",
                "models": [{"id": "llama3.2", "name": "Llama 3.2", "context_window": "128K"}],
            }
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(providers, "CUSTOM_PROVIDERS_FILE", pfile)
    providers.reload_custom_providers()
    assert "ollama" in providers.PROVIDERS
    assert providers.PROVIDERS["ollama"].base_url == "http://localhost:11434/v1"

    class BoomClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, *a, **kw):
            raise RuntimeError("offline")

    monkeypatch.setattr("talos_harness.providers.httpx.Client", BoomClient)
    models = providers.discover_provider_models("ollama", "k", registry={})
    assert [m.id for m in models] == ["llama3.2"]


def test_session_store_telemetry_persistence_and_render(tmp_path):
    from textual.containers import VerticalScroll

    from talos_harness.session import SessionStore
    from talos_harness.tui.session_view import render_session_messages
    from talos_harness.tui.widgets import TelemetryCard

    store = SessionStore(tmp_path / "sessions")
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    tel = [{
        "turn_idx": 1,
        "total_time_s": 0.42,
        "llm_time_s": 0.40,
        "tool_time_s": 0.0,
        "total_llm_calls": 1,
        "total_tool_calls": 0,
        "final_prompt_tokens": 120,
        "steps": [{"step_idx": 1, "llm_ttft_s": 0.1, "llm_total_s": 0.4, "prompt_tokens": 120, "completion_tokens": 10, "tools": []}],
    }]
    store.save("s1", msgs, "m", turn_telemetry=tel)
    loaded = store.load("s1")
    assert loaded["turn_telemetry"] == tel

    # Verify _telemetry_ns converts saved dict cleanly for TelemetryCard
    from talos_harness.tui.session_view import _telemetry_ns

    card = TelemetryCard({"telemetry": _telemetry_ns(loaded["turn_telemetry"][0])})
    rendered = card._render_summary_table()
    assert rendered.row_count == 2
    assert "Step 1:" in card._render_flow_text()
    assert callable(render_session_messages) and VerticalScroll is not None


def test_glob_files_prunes_ignored_dirs(tmp_path):
    from talos_harness.tools import glob_files

    (tmp_path / "root.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 2", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "bad.py").write_text("x = 3", encoding="utf-8")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "site.py").write_text("x = 4", encoding="utf-8")

    out = glob_files("**/*.py", tmp_path)
    assert "root.py" in out
    assert "src/app.py" in out
    assert "bad.py" not in out
    assert "site.py" not in out


def test_tail_seek_job_output_and_session_stat_limit(tmp_path):
    import os
    import subprocess
    import sys
    import time

    from talos_harness.sandbox import BackgroundJobRegistry
    from talos_harness.session import SessionStore

    reg = BackgroundJobRegistry(tmp_path / "logs")
    log_p = tmp_path / "logs" / "big.log"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    log_p.write_text(("A" * 20_000) + "TAIL_MARKER_END", encoding="utf-8")
    dummy_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dummy_proc.wait()
    job = reg.register("echo hi", dummy_proc, log_p)
    out = reg.get_output(job.job_id, tail_chars=30)
    assert "TAIL_MARKER_END" in out
    assert len(out) < 200

    store = SessionStore(tmp_path / "sessions")
    for idx in range(5):
        p = store.save(f"s{idx}", [{"role": "system", "content": "sys"}, {"role": "user", "content": f"u{idx}"}], "m")
        t = time.time() - (10 - idx) * 60
        os.utime(p, (t, t))
    listed = store.list_sessions(limit=2)
    assert [s["id"] for s in listed] == ["s4", "s3"]


def test_batch_diagnostics_and_single_auth_read(monkeypatch, tmp_path):
    from talos_harness import auth, providers
    from talos_harness.diagnostics import check_files_diagnostics

    p1 = tmp_path / "bad.py"
    p1.write_text("def broken(:\n", encoding="utf-8")
    p2 = tmp_path / "bad.json"
    p2.write_text("{bad", encoding="utf-8")
    diags = check_files_diagnostics([p1, p2])
    assert "SyntaxError" in diags[p1]
    assert "JSONDecodeError" in diags[p2]

    calls = 0
    orig = auth.load_auth

    def counting_load():
        nonlocal calls
        calls += 1
        return orig()

    monkeypatch.setattr(auth, "load_auth", counting_load)
    monkeypatch.setattr(auth, "AUTH_FILE", tmp_path / "missing_auth.json")
    providers._connected_fingerprint()
    assert calls == 1


def test_claudereview2_correctness_and_headless_cli(monkeypatch, tmp_path, capsys):
    import json
    import sys

    from talos_harness import cli
    from talos_harness.compact import _format_transcript
    from talos_harness.context import ContextManager
    from talos_harness.history import ToolOutputSpiller
    from talos_harness.providers import detect_provider_from_base_url
    from talos_harness.tools import glob_files, write_file

    # C-1: glob dot-prefixes and non-recursive '*'
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("name: ci", encoding="utf-8")
    (tmp_path / ".env.local").write_text("X=1", encoding="utf-8")
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "top.py").write_text("pass", encoding="utf-8")
    (tmp_path / "src" / "sub" / "nested.py").write_text("pass", encoding="utf-8")

    assert ".github/workflows/ci.yml" in glob_files(".github/**/*.yml", tmp_path)
    assert ".env.local" in glob_files(".env*", tmp_path)
    src_top = glob_files("src/*.py", tmp_path)
    assert "src/top.py" in src_top and "src/sub/nested.py" not in src_top

    # C-8 & C-9: write_file preserves LF and enforces read-before-edit when context is set
    ctx = ContextManager(tmp_path)
    (tmp_path / "lf.txt").write_bytes(b"a\nb\n")
    err = write_file("lf.txt", "a\nc\n", tmp_path, context=ctx)
    assert "read lf.txt" in err.lower()
    ctx.record_file(tmp_path / "lf.txt")
    ok = write_file("lf.txt", "a\nc\n", tmp_path, context=ctx)
    assert "Wrote" in ok
    assert (tmp_path / "lf.txt").read_bytes() == b"a\nc\n"

    # C-3 & C-10: transcript strips images + caps tools; spiller retains head and tail
    transcript = _format_transcript([
        {"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
        {"role": "tool", "content": "Z" * 3000},
    ])
    assert "data:image/png" not in transcript and "[image]" in transcript
    assert "...[truncated]" in transcript

    spiller = ToolOutputSpiller(tmp_path / "tmp", max_chars=20)
    capped = spiller.cap("HEAD123456" + ("M" * 50) + "TAIL9876", "bash")
    assert "HEAD12" in capped and "TAIL9876" in capped

    # C-19: detect_provider_from_base_url does not match partial URLs backwards
    assert detect_provider_from_base_url("https://api.groq.com") is None
    assert detect_provider_from_base_url("https://api.groq.com/openai/v1") == "groq"

    # Headless -p --output-format json
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_BASE_URL", "https://x/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setattr("talos_harness.agent.Agent.run_turn", lambda self, msgs: "headless ok")
    monkeypatch.setattr(sys, "argv", ["talos", "-d", str(tmp_path), "-p", "hi", "--output-format", "json"])
    cli.main()
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["result"] == "headless ok"
