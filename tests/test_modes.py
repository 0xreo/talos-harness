from pathlib import Path

from talos_harness.agent import Agent
from talos_harness.commands import handle_command
from talos_harness.config import AgentConfig
from talos_harness.permissions import PermissionManager
from talos_harness.session import SessionStore


def test_plan_mode_permissions_hard_deny(tmp_path: Path) -> None:
    perms = PermissionManager(workspace_dir=tmp_path, mode="build")
    perms.allow_for_session("git commit -m test")

    # In build mode, session-allowed command is allowed
    assert perms.check("bash", {"command": "git commit -m test"}) == ("allow", "")

    # Switch to plan mode -> edits, shells, mutating bash, and substitution are denied
    perms.set_mode("plan")
    assert perms.check("write_file", {"path": "a.py", "content": "x"})[0] == "deny"
    assert perms.check("str_replace", {"path": "a.py", "old_str": "a", "new_str": "b"})[0] == "deny"
    assert perms.check("apply_patch", {"patch_text": "*** Update File: a.py\n"})[0] == "deny"
    assert perms.check("shell_start", {"command": "python"})[0] == "deny"
    assert perms.check("shell_input", {"shell_id": "s1", "chars": "ls\n"})[0] == "deny"
    assert perms.check("mcp_call", {"server": "srv", "tool": "mutate"})[0] == "deny"

    # Build-era session_allowed mutating command MUST NOT bypass plan mode
    assert perms.check("bash", {"command": "git commit -m test"})[0] == "deny"
    assert perms.check("bash", {"command": "echo $(whoami)"})[0] == "deny"

    # Safe read-only tools and safe read-only bash remain allowed
    assert perms.check("read_file", {"path": "a.py"}) == ("allow", "")
    assert perms.check("glob", {"pattern": "*.py"}) == ("allow", "")
    assert perms.check("grep", {"pattern": "foo"}) == ("allow", "")
    assert perms.check("exit_plan_mode", {"title": "t", "plan": "p"}) == ("allow", "")
    assert perms.check("bash", {"command": "git status"}) == ("allow", "")
    assert perms.check("bash", {"command": "ls"}) == ("allow", "")


def test_agent_mode_schema_filtering_reminders_and_exit_plan(tmp_path: Path) -> None:
    cfg = AgentConfig(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        provider="openai",
        workspace_dir=tmp_path,
        mode="plan",
    )
    decisions: list[tuple[str, str]] = [("keep_planning", "Add error handling"), ("approve_build", "")]

    def _handler(title: str, plan: str, plan_path: Path) -> tuple[str, str]:
        return decisions.pop(0)

    agent = Agent(cfg, plan_approval_handler=_handler, session_id="s123")
    try:
        plan_names = {s["function"]["name"] for s in agent._active_tool_schemas()}
        assert "exit_plan_mode" in plan_names
        assert "read_file" in plan_names
        assert "write_file" not in plan_names
        assert "str_replace" not in plan_names
        assert "apply_patch" not in plan_names
        assert "shell_start" not in plan_names
        assert "shell_input" not in plan_names

        rem = agent.context.build_reminder()
        assert rem is not None and "ACTIVE MODE: PLAN" in rem["content"]

        # First exit_plan_mode: user rejects -> stays in plan mode, writes plan file
        res1 = agent._exit_plan_mode("Auth Refactor", "1. Step one")
        assert "Add error handling" in res1
        assert agent.config.mode == "plan"
        assert (tmp_path / ".talos" / "plans" / "s123.md").is_file()

        # Second exit_plan_mode: user approves -> switches to build + emits one-time reminder
        res2 = agent._exit_plan_mode("Auth Refactor", "1. Step one\n2. Step two")
        assert "Mode switched to Build" in res2
        assert agent.config.mode == "build"

        build_names = {s["function"]["name"] for s in agent._active_tool_schemas()}
        assert "exit_plan_mode" not in build_names
        assert "write_file" in build_names
        assert "apply_patch" in build_names

        rem_after = agent.context.build_reminder()
        assert rem_after is not None and "MODE SWITCHED TO BUILD" in rem_after["content"]
        rem_next = agent.context.build_reminder()
        assert rem_next is not None and "MODE SWITCHED TO BUILD" not in rem_next["content"]
    finally:
        agent.close()


def test_session_mode_persistence_and_commands(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / ".talos" / "sessions")
    cfg = AgentConfig(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        provider="openai",
        workspace_dir=tmp_path,
    )
    agent = Agent(cfg)
    try:
        msgs = [{"role": "system", "content": agent.system_prompt}]
        r1 = handle_command("/plan", "s1", msgs, agent, store)
        assert r1.handled and agent.config.mode == "plan"
        r2 = handle_command("/mode", "s1", msgs, agent, store)
        assert r2.handled and agent.config.mode == "build"
        r3 = handle_command("/mode plan", "s1", msgs, agent, store)
        assert r3.handled and agent.config.mode == "plan"

        store.save("s1", msgs, cfg.model, mode=agent.config.mode)
        loaded = store.load("s1")
        assert loaded["mode"] == "plan"
    finally:
        agent.close()
