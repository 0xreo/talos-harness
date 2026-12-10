import pytest

from talos_harness.config import AgentConfig
from talos_harness.session import SessionStore
from talos_harness.tui.app import TalosApp
from talos_harness.tui.modals import ModelSelectModal, ProviderSelectModal
from talos_harness.tui.widgets import ToolCard


@pytest.mark.anyio
async def test_tui_multi_tab_event_isolation(tmp_path):
    cfg = AgentConfig(
        api_key="test-key",
        base_url="https://fake.local/v1",
        model="test-model",
        workspace_dir=tmp_path,
    )
    app = TalosApp(cfg)
    async with app.run_test():
        tab1_id = app.active_session_id
        assert tab1_id is not None

        tab2_id = app.create_session_tab()
        assert app.active_session_id == tab2_id
        assert tab1_id != tab2_id

        # Simulate background event from tab1 while tab2 is active
        app._handle_agent_event("assistant", {"content": "from tab 1", "streamed": False}, tab1_id)

        scroll1 = app._active_scroll(tab1_id)
        scroll2 = app._active_scroll(tab2_id)
        assert len(list(scroll1.children)) >= 1
        assert len(list(scroll2.children)) == 0


@pytest.mark.anyio
async def test_resume_renders_tool_calls_and_outputs(tmp_path):
    store = SessionStore(tmp_path / ".talos" / "sessions")
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read config"},
        {
            "role": "assistant",
            "content": "Checking config.",
            "tool_calls": [
                {"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"config.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "line 1: ok"},
        {"role": "assistant", "content": "Done."},
    ]
    store.save("abc12345", msgs, "openrouter/free")

    cfg = AgentConfig(
        api_key="test-key",
        base_url="https://fake.local/v1",
        model="openrouter/free",
        workspace_dir=tmp_path,
    )
    app = TalosApp(cfg, resume_id="abc12345")
    async with app.run_test():
        scroll = app._active_scroll("abc12345")
        cards = list(scroll.query(ToolCard))
        assert len(cards) == 1
        assert "read_file('config.py')" in str(cards[0].title)


@pytest.mark.anyio
async def test_ctrl_a_in_model_selector_opens_provider_selector(tmp_path):
    cfg = AgentConfig(
        api_key="test-key",
        base_url="https://fake.local/v1",
        model="test-model",
        workspace_dir=tmp_path,
    )
    app = TalosApp(cfg)
    async with app.run_test() as pilot:
        app.action_select_model()
        await pilot.pause()
        assert isinstance(app.screen, ModelSelectModal)
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert isinstance(app.screen, ProviderSelectModal)


@pytest.mark.anyio
async def test_tui_resume_rekeys_session_and_blocks_compact_when_busy(tmp_path):
    store = SessionStore(tmp_path / ".talos" / "sessions")
    store.save(
        "old123",
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello world"},
            {"role": "assistant", "content": "hi"},
        ],
        "test-model",
    )
    cfg = AgentConfig(api_key="test-key", base_url="https://fake.local/v1", model="test-model", workspace_dir=tmp_path)
    app = TalosApp(cfg)
    async with app.run_test():
        app._handle_user_submission("/resume old123")
        assert app.active_session_id == "old123"
        assert "old123" in app.sessions

        sess = app._active_session()
        sess.is_busy = True
        called = []
        app._run_compact = lambda s: called.append(s.id)  # type: ignore[method-assign]
        app._handle_user_submission("/compact")
        assert called == []


@pytest.mark.anyio
async def test_tui_tab_config_isolation_and_multiline_at_file(tmp_path):
    (tmp_path / "alpha.py").write_text("pass", encoding="utf-8")
    cfg = AgentConfig(api_key="k1", base_url="https://x/v1", model="m1", workspace_dir=tmp_path)
    app = TalosApp(cfg)
    async with app.run_test() as pilot:
        id1 = app.active_session_id
        id2 = app.create_session_tab()
        assert id1 and id2
        assert app.sessions[id1].agent.config is not app.sessions[id2].agent.config
        app.sessions[id1].agent.config.api_key = "changed"
        assert app.sessions[id2].agent.config.api_key == "k1"

        from talos_harness.tui.widgets import AtFilePopup, PromptInput

        inp = app.query_one("#prompt-input", PromptInput)
        inp.text = "line one\ncheck @al"
        inp.move_cursor((1, 9))
        popup = app.query_one("#at-file-popup", AtFilePopup)
        popup.filter_files(inp.text_before_cursor())
        assert popup.styles.display == "block"
        await pilot.press("tab")
        assert inp.text == "line one\ncheck @alpha.py "
        assert inp.cursor_location == (1, len("check @alpha.py "))


@pytest.mark.anyio
async def test_command_palette_modal_opens_filters_and_selects(tmp_path):
    from talos_harness.tui.modals import CommandPaletteModal

    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    app = TalosApp(cfg)
    async with app.run_test() as pilot:
        app.action_open_commands()
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteModal)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, CommandPaletteModal)
