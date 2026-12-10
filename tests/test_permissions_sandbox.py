from pathlib import Path

import pytest

from talos_harness.permissions import PermissionManager
from talos_harness.sandbox import (
    BackgroundJobRegistry,
    ShellInfo,
    _build_bwrap_cmd,
    _build_seatbelt_cmd,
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
        f"python {script.name}",
        tmp_path,
        timeout=0.3,  # type: ignore[arg-type]
        promote_on_timeout=True,
        job_registry=reg,
        shell=ShellInfo("cmd", "cmd.exe", "cmd"),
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
    assert set(seen_tools) == {"read_file", "bash"}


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
