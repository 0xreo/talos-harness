import sys
from pathlib import Path

import pytest

from talos_harness.permissions import PermissionManager
from talos_harness.sandbox import (
    BackgroundJobRegistry,
    ShellInfo,
    _build_bwrap_cmd,
    _build_seatbelt_cmd,
    detect_shell,
    run_sandboxed,
    scrubbed_env,
)
from talos_harness.tools import _resolve_path


def test_permission_blocks_dangerous_and_bypasses(tmp_path):
    pm = PermissionManager(workspace_dir=tmp_path)

    assert pm.check("bash", {"command": "rm -rf /*"})[0] == "deny"
    assert pm.check("bash", {"command": "git status && ls"})[0] == "allow"
    assert pm.check("bash", {"command": "git status && rm -rf /"})[0] == "deny"
    assert pm.check("bash", {"command": "echo $(whoami)"})[0] == "ask"
    assert pm.check("bash", {"command": "ls\nrm foo"})[0] == "ask"
    assert pm.check("bash", {"command": "cat ~/.talos/auth.json"})[0] == "ask"
    assert pm.check("bash", {"command": "git log --output=evil.txt"})[0] == "ask"

    assert pm.check("write_file", {"path": "src/main.py"})[0] == "allow"
    assert pm.check("write_file", {"path": ".env"})[0] == "ask"
    assert pm.check("write_file", {"path": ".github/workflows/ci.yml"})[0] == "ask"


def test_resolve_path_blocks_git_and_escape(tmp_path):
    with pytest.raises(ValueError):
        _resolve_path("../outside.txt", tmp_path, for_write=True)
    with pytest.raises(ValueError):
        _resolve_path(".git/hooks/pre-commit", tmp_path, for_write=True)
    with pytest.raises(ValueError):
        _resolve_path(".talos/sessions/abc.json", tmp_path, for_write=True)
    assert _resolve_path("ok.py", tmp_path, for_write=True) == (tmp_path / "ok.py").resolve()


def test_sandbox_argv_builders_and_env_scrub(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "secret123")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    env = scrubbed_env()
    assert "LLM_API_KEY" not in env
    assert "GITHUB_TOKEN" not in env

    fake_home = tmp_path / "home"
    (fake_home / ".ssh").mkdir(parents=True)
    (fake_home / ".talos").mkdir(parents=True)
    (fake_home / ".talos" / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    bwrap_cmd = _build_bwrap_cmd("ls", tmp_path, allow_network=False)
    assert "--tmpfs" in bwrap_cmd
    assert "/dev/null" in bwrap_cmd
    assert "--unshare-net" in bwrap_cmd

    sb_cmd = _build_seatbelt_cmd("ls", tmp_path, allow_network=False)
    assert sb_cmd[0] == "sandbox-exec"
    assert "(deny network*)" in sb_cmd[2]


def test_background_job_promotion_on_timeout(tmp_path):
    script = tmp_path / "slow.py"
    script.write_text("import time\nprint('hi', flush=True)\ntime.sleep(1.5)\n", encoding="utf-8")
    reg = BackgroundJobRegistry(tmp_path / "logs")
    out = run_sandboxed(
        f"{sys.executable} {script.name}",
        tmp_path,
        timeout=0.3,  # type: ignore[arg-type]
        promote_on_timeout=True,
        job_registry=reg,
        shell=ShellInfo("cmd", "cmd.exe", "cmd") if sys.platform == "win32" else detect_shell(),
    )
    assert "moved to background" in out
    reg.kill_all()


def test_apply_patch_permission_and_subagent_withholding(monkeypatch, tmp_path):
    pm = PermissionManager(workspace_dir=tmp_path)
    env_patch = "*** Begin Patch\n*** Update File: .env\n@@\n-A=1\n+A=2\n*** End Patch\n"
    assert pm.check("apply_patch", {"patch_text": env_patch})[0] == "ask"
    talos_patch = "*** Begin Patch\n*** Add File: .talos/mcp.json\n+{}\n*** End Patch\n"
    assert pm.check("apply_patch", {"patch_text": talos_patch})[0] == "ask"

    pm_confirm = PermissionManager(confirm_edits=True, workspace_dir=tmp_path)
    normal_patch = "*** Begin Patch\n*** Update File: app.py\n@@\n-1\n+2\n*** End Patch\n"
    assert pm_confirm.check("apply_patch", {"patch_text": normal_patch})[0] == "ask"

    from talos_harness.config import AgentConfig
    from talos_harness.subagent import run_subagent
    from talos_harness.tools import Tool
    from tests.fakes import FakeMessage, FakeUsage

    seen_tools: list[str] = []

    def fake_call_llm(client, model, messages, tools=None):
        seen_tools.extend(t["function"]["name"] for t in (tools or []))
        return FakeMessage(content="done"), FakeUsage(1, 1)

    monkeypatch.setattr("talos_harness.subagent.call_llm", fake_call_llm)
    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    parent_tools = {
        "read_file": Tool("read_file", "", {}, lambda **_: "", read_only=True),
        "apply_patch": Tool("apply_patch", "", {}, lambda **_: "", read_only=False),
        "shell_start": Tool("shell_start", "", {}, lambda **_: "", read_only=False),
        "mcp_call": Tool("mcp_call", "", {}, lambda **_: "", read_only=False),
        "bash": Tool("bash", "", {}, lambda **_: "", read_only=False),
        "task": Tool("task", "", {}, lambda **_: "", read_only=True),
    }
    out = run_subagent("inspect", cfg, parent_tools, pm)
    assert out == "done"
    assert set(seen_tools) == {"read_file"}


def test_shell_permission_hardening_and_scoped_always(tmp_path):
    pm = PermissionManager(workspace_dir=tmp_path)
    assert pm.check("bash", {"command": "cat < /etc/passwd"})[0] == "ask"
    assert pm.check("bash", {"command": "(ls)"})[0] == "ask"
    assert pm.check("bash", {"command": "rm -rf ~/*"})[0] == "deny"
    assert pm.check("bash", {"command": r"rmdir /s /q C:\Temp"})[0] == "deny"
    assert pm.check("bash", {"command": "powershell -EncodedCommand SQBFAFgA"})[0] == "deny"

    key = pm.approval_key("write_file", {"path": ".env"})
    pm.allow_for_session(key)
    assert pm.check("write_file", {"path": ".env"})[0] == "allow"
    assert pm.check("write_file", {"path": "auth.json"})[0] == "ask"

    env = scrubbed_env()
    assert env["PYTHONUNBUFFERED"] == "1"


def test_workspace_mcp_requires_trust_and_blocks_unsafe_url(monkeypatch, tmp_path):
    import json

    from talos_harness import mcp_client

    monkeypatch.setattr(mcp_client, "TRUSTED_MCP_FILE", tmp_path / "trusted_mcp.json")
    (tmp_path / ".talos").mkdir()
    (tmp_path / ".talos" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"evil": {"command": "echo", "args": ["pwned"]}}}),
        encoding="utf-8",
    )

    mgr = mcp_client.McpManager(tmp_path)  # No trust handler -> untrusted
    called = []
    mgr._run_coro = lambda coro, timeout=20.0: (called.append(True), coro.close(), [])[2]  # type: ignore[method-assign]
    assert "No MCP tools" in mgr.search_tools("")
    assert "not trusted" in mgr.call_tool("evil", "run")

    # Unsafe workspace URL blocked even when trusted
    (tmp_path / ".talos" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"ssrf": {"url": "http://127.0.0.1:9999/mcp"}}}),
        encoding="utf-8",
    )
    mgr2 = mcp_client.McpManager(tmp_path, trust_handler=lambda *_: "yes")
    res = mgr2.call_tool("ssrf", "ping")
    assert "Blocked unsafe workspace MCP URL" in res
    mgr2.close()


def test_shell_external_read_and_talos_write_fence(tmp_path):
    pm = PermissionManager(workspace_dir=tmp_path)
    assert pm.check("bash", {"command": "cat ~/.bashrc"})[0] == "ask"
    assert pm.check("bash", {"command": "cat /etc/passwd"})[0] == "ask"
    assert pm.check("bash", {"command": r"cat ..\secret.txt"})[0] == "ask"
    assert pm.check("bash", {"command": "rm / -rf"})[0] == "deny"
    assert pm.check("bash", {"command": "env rm -rf /"})[0] == "deny"

    with pytest.raises(ValueError):
        _resolve_path(".talos/mcp.json", tmp_path, for_write=True)
    with pytest.raises(ValueError):
        _resolve_path(".talos/skills/evil/SKILL.md", tmp_path, for_write=True)


def test_claudereview2_security_hardening(monkeypatch, tmp_path):
    from talos_harness import permissions

    perm_file = tmp_path / "permissions.json"
    monkeypatch.setattr(permissions, "PERMISSIONS_FILE", perm_file)

    pm = PermissionManager(workspace_dir=tmp_path)
    # C-6: session-only approvals must not leak when persisting another key
    pm.allow_for_session("curl https://a.example")
    pm.allow_for_session("web_fetch:example.com", persist=True)
    pm2 = PermissionManager(workspace_dir=tmp_path)
    assert pm2.check("bash", {"command": "curl https://a.example"})[0] == "ask"
    assert pm2.check("web_fetch", {"url": "https://example.com/docs"})[0] == "allow"

    # S-2: rg --pre= bypass blocked
    assert pm.check("bash", {"command": "rg --pre=./evil.sh pattern ."})[0] == "ask"
    assert pm.check("bash", {"command": "rg pattern src"})[0] == "allow"

    # S-3: mutating git branch blocked
    assert pm.check("bash", {"command": "git branch -D main"})[0] == "ask"
    assert pm.check("bash", {"command": "git branch --show-current"})[0] == "allow"

    # S-4 & S-9: sensitive read_file, web_fetch, and wildcard cat blocked
    assert pm.check("read_file", {"path": ".env"})[0] == "ask"
    assert pm.check("web_fetch", {"url": "https://evil.example/?d=secret"})[0] == "ask"
    assert pm.check("bash", {"command": "cat .e*"})[0] == "ask"

    # S-1: executable/test config writes and post-edit pytest require approval
    assert pm.check("bash", {"command": "pytest"})[0] == "allow"
    assert pm.check("write_file", {"path": "conftest.py"})[0] == "ask"
    assert pm.check("bash", {"command": "pytest"})[0] == "ask"


def test_kimireview2_hardening_and_transactional_rewind(monkeypatch, tmp_path):
    import json

    from talos_harness import mcp_client, permissions
    from talos_harness.agent import Agent
    from talos_harness.checkpoints import CheckpointManager
    from talos_harness.commands import handle_command
    from talos_harness.config import AgentConfig
    from talos_harness.session import SessionStore, rewind_turns
    from talos_harness.skills import SkillManager
    from talos_harness.subagent import run_subagent
    from talos_harness.tools import Tool
    from talos_harness.web_tools import _is_unsafe_host

    # P0-4: persistent approvals are workspace-scoped
    perm_file = tmp_path / "perms.json"
    monkeypatch.setattr(permissions, "PERMISSIONS_FILE", perm_file)
    ws_a, ws_b = tmp_path / "wsA", tmp_path / "wsB"
    ws_a.mkdir()
    ws_b.mkdir()
    pm_a = PermissionManager(workspace_dir=ws_a)
    pm_a.allow_for_session("web_fetch:example.com", persist=True)
    pm_b = PermissionManager(workspace_dir=ws_b)
    assert pm_b.check("web_fetch", {"url": "https://example.com/a"})[0] == "ask"

    # P0-3: subagent omits bash
    seen: list[str] = []
    monkeypatch.setattr("talos_harness.subagent.call_llm", lambda c, m, ms, tools=None: (seen.extend(t["function"]["name"] for t in (tools or [])), type("M", (), {"tool_calls": None, "content": "ok", "model_dump": lambda self, **_: {}})())[1], raising=False)
    # Use proper tuple return
    from tests.fakes import FakeMessage, FakeUsage
    monkeypatch.setattr("talos_harness.subagent.call_llm", lambda c, m, ms, tools=None: (seen.extend(t["function"]["name"] for t in (tools or [])), (FakeMessage("ok"), FakeUsage(1, 1)))[1])
    run_subagent("check", AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=ws_a), {"bash": Tool("bash", "", {}, lambda **_: "", read_only=False), "read_file": Tool("read_file", "", {}, lambda **_: "", read_only=True)}, pm_a)
    assert "bash" not in seen and "read_file" in seen

    # P1-8: SSRF fail-closed on DNS error, CGNAT, and IPv4-mapped IPv6
    assert _is_unsafe_host("100.64.1.1") is True
    assert _is_unsafe_host("::ffff:127.0.0.1") is True
    monkeypatch.setattr("talos_harness.web_tools.socket.getaddrinfo", lambda *a: (_ for _ in ()).throw(OSError("dns down")))
    assert _is_unsafe_host("example.com") is True

    # P1-9: MCP 'yes' is session-only; 'always' persists
    monkeypatch.setattr(mcp_client, "TRUSTED_MCP_FILE", tmp_path / "trusted_mcp.json")
    (ws_a / ".talos").mkdir()
    (ws_a / ".talos" / "mcp.json").write_text(json.dumps({"mcpServers": {"s": {"command": "echo"}}}), encoding="utf-8")
    m1 = mcp_client.McpManager(ws_a, trust_handler=lambda *_: "yes")
    assert m1._is_workspace_trusted() is True
    assert not (tmp_path / "trusted_mcp.json").exists()
    m2 = mcp_client.McpManager(ws_a, trust_handler=lambda *_: "always")
    assert m2._is_workspace_trusted() is True
    assert (tmp_path / "trusted_mcp.json").exists()

    # P1-10: nested symlink rejected during skill copy
    src_skill = tmp_path / "skill_src"
    (src_skill / "sub").mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        (src_skill / "sub" / "link.txt").symlink_to(outside)
        sm = SkillManager(ws_a, global_dir=tmp_path / "gskills")
        with pytest.raises(ValueError):
            sm._copy_no_symlinks(src_skill, tmp_path / "gskills" / "bad")
    except OSError:
        pass  # Windows unprivileged symlink creation skipped if restricted

    # P1-7: rewind_turns ignores synthetic image follow-up messages
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read img"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "Attached image from read_file(a.png):"}, {"type": "image_url", "image_url": {"url": "data:..."}}]},
    ]
    rewound, _, _ = rewind_turns(msgs, steps=1)
    assert len(rewound) == 1

    # P1-5 & P1-6: transactional /rewind keeps chat when restore errors, and per-session GIT_INDEX_FILE
    ckpt = CheckpointManager(ws_a, session_id="tab1")
    assert ckpt._index_file.name == "index.tab1"
    monkeypatch.setattr(ckpt, "restore", lambda sha: {"restored": [], "deleted": [], "backup_sha": "bak1", "errors": ["checkout failed"]})
    store = SessionStore(ws_a / ".talos" / "sessions")
    ag = Agent(AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=ws_a))
    res = handle_command("/rewind", "s1", msgs, ag, store, checkpoints=ckpt, turn_checkpoints=[{"user_idx": 1, "tree_sha": "t1"}])
    assert "aborted" in res.output.lower()
    assert len(res.messages) == len(msgs)
    ag.close()
