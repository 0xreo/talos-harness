import time

from talos_harness.auth import CredentialPool
from talos_harness.compact import _find_split_index, compact_messages
from talos_harness.history import ToolOutputSpiller, strip_old_tool_outputs, sweep_expired_spills
from talos_harness.llm import _compute_retry_delay, call_llm_stream
from talos_harness.tools import apply_patch, str_replace
from tests.fakes import (
    FakeChoice,
    FakeChunk,
    FakeCompletionChoice,
    FakeCompletionResponse,
    FakeDelta,
    FakeFunctionDelta,
    FakeMessage,
    FakeOpenAIClient,
    FakeStream,
    FakeToolCallDelta,
    FakeUsage,
)


def test_fuzzy_str_replace_tiers_and_crlf(tmp_path):
    # Tier 2 + CRLF preservation
    f = tmp_path / "sample.py"
    f.write_bytes(b"def hello():  \r\n    return 1\r\n")
    res = str_replace("sample.py", "def hello():\n    return 1", "def hello():\n    return 2", tmp_path)
    assert "Replaced 1 occurrence(s)" in res
    raw = f.read_bytes()
    assert b"\r\n" in raw
    assert b"return 2\r\n" in raw

    # Tier 3 indent flexible
    f2 = tmp_path / "indent.py"
    f2.write_text("class A:\n    def run(self):\n        x = 1\n        return x\n", encoding="utf-8")
    res2 = str_replace("indent.py", "def run(self):\n    x = 1\n    return x", "def run(self):\n    x = 2\n    return x", tmp_path)
    assert "indent match" in res2
    assert "        x = 2\n" in f2.read_text(encoding="utf-8")


def test_apply_patch_atomic_and_ops(tmp_path):
    (tmp_path / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    (tmp_path / "old.txt").write_text("bye\n", encoding="utf-8")

    # Bad hunk aborts atomically before touching disk
    bad_patch = (
        "*** Begin Patch\n"
        "*** Add File: created.txt\n"
        "+hello\n"
        "*** Update File: a.txt\n"
        "@@\n"
        "-MISSING\n"
        "+X\n"
        "*** End Patch\n"
    )
    err = apply_patch(bad_patch, tmp_path)
    assert err.startswith("Error:")
    assert not (tmp_path / "created.txt").exists()

    good_patch = (
        "*** Begin Patch\n"
        "*** Update File: a.txt\n"
        "@@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        "*** Add File: sub/new.txt\n"
        "+line1\n"
        "*** Delete File: old.txt\n"
        "*** End Patch\n"
    )
    ok = apply_patch(good_patch, tmp_path)
    assert "Updated a.txt" in ok
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "alpha\nBETA\n"
    assert (tmp_path / "sub/new.txt").read_text(encoding="utf-8") == "line1\n"
    assert not (tmp_path / "old.txt").exists()


def test_retained_spill_and_single_turn_compaction(tmp_path):
    spiller = ToolOutputSpiller(tmp_path / "tmp", max_chars=20)
    capped = spiller.cap("x" * 100, "bash")
    # Retained on disk until expired
    files = list((tmp_path / "tmp").glob("bash_*.txt"))
    assert len(files) == 1

    # Old sweep deletes files older than 7 days
    old_t = time.time() - 8 * 86400
    import os
    os.utime(files[0], (old_t, old_t))
    sweep_expired_spills(tmp_path / "tmp", max_age_days=7)
    assert not files[0].exists()

    # Strip old tool outputs preserves retained path
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "tool", "tool_call_id": "1", "content": capped + "y" * 400},
        {"role": "user", "content": "u2"},
    ]
    strip_old_tool_outputs(msgs, stub_chars=50)
    assert "Full output retained at:" in msgs[2]["content"]
    assert ".txt]" in msgs[2]["content"]

    # Single-turn long loop split lands on assistant boundary (>1)
    long_turn = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "big task"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok1"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "2", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "content": "ok2"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "3", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "3", "content": "ok3"},
    ]
    cut = _find_split_index(long_turn)
    assert cut >= 2
    assert long_turn[cut]["role"] == "assistant"

    fake = FakeOpenAIClient([FakeCompletionResponse([FakeCompletionChoice(FakeMessage("summary"))], FakeUsage(10, 5))])
    compacted, summary = compact_messages(fake, "m", long_turn)
    assert summary == "summary"
    assert compacted[1]["role"] == "user"
    assert "<session-handoff>" in compacted[1]["content"]
    assert compacted[2]["role"] == "assistant"


def test_streaming_tool_ready_and_credential_pool(monkeypatch, tmp_path):
    ready_calls = []
    chunks = [
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(tool_calls=[FakeToolCallDelta(id="c1", index=0, function=FakeFunctionDelta("read_file", '{"path":"a"}'))]))]),
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(tool_calls=[FakeToolCallDelta(id="c2", index=1, function=FakeFunctionDelta("glob", '{"pattern":"*"}'))]))],),
        FakeChunk(choices=[FakeChoice(delta=FakeDelta(), finish_reason="tool_calls")]),
    ]
    client = FakeOpenAIClient([FakeStream(chunks)])
    call_llm_stream(client, "m", [{"role": "user", "content": "go"}], on_tool_call_ready=ready_calls.append)
    assert [c["id"] for c in ready_calls] == ["c1", "c2"]

    # Retry-After header parsing
    class FakeResp:
        headers = {"retry-after": "3.5"}

    class FakeExc(Exception):
        response = FakeResp()

    assert _compute_retry_delay(FakeExc(), 0) == 3.5

    # CredentialPool rotation
    monkeypatch.setattr("talos_harness.auth.AUTH_FILE", tmp_path / "auth.json")
    (tmp_path / "auth.json").write_text('{"groq": ["k1", "k2"]}', encoding="utf-8")
    pool = CredentialPool()
    first = pool.next("groq")
    assert first == "k1"
    pool.report_rate_limit("groq", "k1", retry_after_s=60)
    assert pool.next("groq") == "k2"
    pool.report_auth_error("groq", "k2")
    assert pool.next("groq") == "k1"  # fallback to least recently failed enabled key


def test_skill_install_guards_and_compact_circuit_breaker(monkeypatch, tmp_path):
    from talos_harness.agent import Agent
    from talos_harness.config import AgentConfig
    from talos_harness.skills import SkillManager
    from talos_harness.tools import web_fetch

    sm = SkillManager(tmp_path, global_dir=tmp_path / "skills")
    assert "invalid" in sm.install_from_git("--upload-pack=evil").lower()
    assert "Unsafe skill name" in sm.install_from_git("owner/repo", "../../outside")

    class FakeRedirectStream:
        def __init__(self, status_code, headers):
            self.status_code = status_code
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class FakeHttpxClient:
        def __init__(self, **kwargs):
            self.follow_redirects = kwargs.get("follow_redirects")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def stream(self, method, url):
            assert self.follow_redirects is False
            return FakeRedirectStream(302, {"location": "http://127.0.0.1:8080/secret"})

    monkeypatch.setattr("talos_harness.web_tools._is_unsafe_host", lambda h: h == "127.0.0.1")
    monkeypatch.setattr("talos_harness.web_tools.httpx.Client", FakeHttpxClient)
    assert "blocked private/loopback redirect" in web_fetch("https://example.com/start")

    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    ag = Agent(cfg)
    ag._compact_failures = 2
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {"name": "glob", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "done"},
    ]
    compacted = ag.compact(msgs)
    assert compacted[1]["role"] == "user"
    assert all(m["role"] != "tool" or compacted[i - 1].get("role") == "assistant" for i, m in enumerate(compacted) if m["role"] == "tool")

    # MEDIUM-05: str_replace downward indentation re-indents cleanly
    f_down = tmp_path / "down.py"
    f_down.write_text("def top():\n    return 1\n", encoding="utf-8")
    res_down = str_replace("down.py", "    def top():\n        return 1", "    def top():\n        return 2", tmp_path)
    assert "indent match" in res_down
    assert f_down.read_text(encoding="utf-8") == "def top():\n    return 2\n"

    # LOW-01: unhashable status doesn't crash TodoManager
    from talos_harness.todos import TodoManager

    tm = TodoManager()
    assert tm.update([{"content": "task", "status": {"bad": 1}}]).startswith("Error: invalid status")

    # LOW-02: UTF-8 byte truncation stays within max_bytes
    from talos_harness.context import load_project_instructions

    (tmp_path / "AGENTS.md").write_text("é" * 500, encoding="utf-8")
    docs = load_project_instructions(tmp_path, max_bytes=200)
    assert 0 < docs.count("é") <= 100  # 2-byte UTF-8 chars capped within 200-byte budget


def test_skill_install_from_git_happy_path_and_parse(monkeypatch, tmp_path):
    from talos_harness.skills import SkillManager

    def fake_git_clone(cmd, **kwargs):
        dest = Path(cmd[-1])
        skill_dir = dest / "skills" / "demo-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: Demo workflow\n---\nStep 1: check.\n",
            encoding="utf-8",
        )
        return None

    from pathlib import Path

    monkeypatch.setattr("talos_harness.skills.subprocess.run", fake_git_clone)
    sm = SkillManager(tmp_path, global_dir=tmp_path / "global_skills")
    out = sm.install_from_git("owner/repo", "demo-skill")
    assert "Successfully installed skills: demo-skill" in out
    assert "demo-skill" in sm.skills
    assert "Step 1: check." in sm.read_skill("demo-skill")
