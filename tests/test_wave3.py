import base64
import json
import sys

import pytest

from talos_harness.agent import Agent
from talos_harness.config import AgentConfig
from talos_harness.context import load_project_instructions
from talos_harness.diagnostics import check_file_diagnostics
from talos_harness.mcp_client import McpManager
from talos_harness.pty_shell import InteractiveShellManager
from talos_harness.session import rewind
from talos_harness.tools import read_file, str_replace, web_fetch, write_file
from talos_harness.tui.app import TalosApp
from talos_harness.tui.widgets import AtFilePopup, FileIndexCache, ToolCard


def test_diagnostics_and_diff_output(tmp_path):
    out = write_file("broken.py", "def f(:\n    pass\n", tmp_path)
    assert "[Diagnostics]:" in out
    assert "SyntaxError" in out
    assert "+def f(:" in out

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"a": ', encoding="utf-8")
    diag = check_file_diagnostics(bad_json)
    assert diag is not None and "JSONDecodeError" in diag

    ok_py = tmp_path / "ok.py"
    ok_py.write_text("x = 1\n", encoding="utf-8")
    res = str_replace("ok.py", "x = 1", "x = 2", tmp_path)
    assert "-x = 1" in res and "+x = 2" in res

    rendered = ToolCard._render_output(res)
    assert "+x = 2" in rendered.plain


def test_hierarchical_agents_md_discovery(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("root rule", encoding="utf-8")
    sub = tmp_path / "pkg" / "sub"
    sub.mkdir(parents=True)
    (sub / "TALOS.md").write_text("sub rule", encoding="utf-8")

    docs = load_project_instructions(sub)
    assert "root rule" in docs
    assert "sub rule" in docs
    assert docs.index("root rule") < docs.index("sub rule")


def test_step_rewind_pops_step_before_turn():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "edit"},
        {"role": "assistant", "content": "done"},
    ]
    ckpts = [{"tree_sha": "t0", "steps": ["s1", "s2"]}]
    m2, c2, sha = rewind(msgs, steps=1, checkpoints=ckpts, step_only=True)
    assert len(m2) == 3
    assert sha == "s2"
    assert c2[0]["steps"] == ["s1"]


def test_web_fetch_ssrf_and_multimodal_read(tmp_path):
    assert "blocked private/loopback" in web_fetch("http://127.0.0.1:8080/secret")
    assert "blocked private/loopback" in web_fetch("http://localhost/admin")

    png_bytes = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    (tmp_path / "dot.png").write_bytes(png_bytes)
    res = read_file("dot.png", tmp_path)
    assert res.startswith("__TALOS_IMAGE__:image/png:")


def test_pty_interactive_shell_roundtrip(tmp_path):
    is_win = sys.platform == "win32"
    mgr = InteractiveShellManager(tmp_path, shell_pref="cmd" if is_win else "auto")
    try:
        out1 = mgr.start("cmd" if is_win else "sh", yield_ms=300)
        sid = out1.split()[1]
        out2 = mgr.send_input(sid, "echo hello_pty\r\n" if is_win else "echo hello_pty\n", yield_ms=400)
        assert "hello_pty" in out2
        closed = mgr.send_input(sid, close=True)
        assert "closed" in closed
        assert sid not in mgr._sessions
    finally:
        mgr.kill_all()


@pytest.mark.anyio
async def test_mcp_inside_running_loop_and_readonly_permission(tmp_path):
    from talos_harness.mcp_client import McpToolSpec
    from talos_harness.permissions import PermissionManager

    mgr = McpManager(tmp_path)
    mgr._loaded = True
    mgr._tools = [McpToolSpec(server="docs", name="search", description="Search", input_schema={}, read_only=True)]
    try:
        # Must work inside an active asyncio loop without RuntimeError
        out = mgr.search_tools("search")
        assert "docs/search [read-only]" in out
        pm = PermissionManager(workspace_dir=tmp_path, mcp_manager=mgr)
        assert pm.check("mcp_call", {"server": "docs", "tool": "search"})[0] == "allow"
        assert pm.check("mcp_call", {"server": "docs", "tool": "write"})[0] == "ask"
    finally:
        mgr.close()


def test_mcp_manager_loads_config_without_servers(tmp_path):
    (tmp_path / ".talos").mkdir()
    (tmp_path / ".talos" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"demo": {"command": "echo", "args": ["ok"]}}}),
        encoding="utf-8",
    )
    mgr = McpManager(tmp_path)
    assert mgr.has_servers
    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    ag = Agent(cfg)
    assert "mcp_search" in ag.tools and "mcp_call" in ag.tools


@pytest.mark.anyio
async def test_at_file_autocomplete_in_tui(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main_engine.py").write_text("pass", encoding="utf-8")
    idx = FileIndexCache(tmp_path)
    idx.refresh()
    assert "src/main_engine.py" in idx.search("main")

    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    app = TalosApp(cfg)
    async with app.run_test():
        popup = app.query_one("#at-file-popup", AtFilePopup)
        popup.filter_files("check @main")
        assert popup.styles.display == "block"
        picked = popup.selected_path()
        assert picked is not None and picked[0] == "src/main_engine.py"
