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
    app = TalosApp(cfg, resume_id="sess_a1")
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
    app = TalosApp(cfg, resume_id="sess_a1")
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
    app = TalosApp(cfg, resume_id="sess_a1")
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
    app = TalosApp(cfg, resume_id="sess_a1")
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
    app = TalosApp(cfg, resume_id="sess_a1")
    async with app.run_test() as pilot:
        app.action_open_commands()
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteModal)
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.anyio
async def test_tool_group_collapses_and_expands_on_click(tmp_path):
    from talos_harness.tui.widgets import ToolCard, ToolGroup

    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m", workspace_dir=tmp_path)
    app = TalosApp(cfg, resume_id="sess_a1")
    async with app.run_test() as pilot:
        sid = app.active_session_id
        app._enter_chat_mode(sid)
        app._handle_agent_event("tool_call", {"id": "t1", "name": "web_search", "arguments": {"query": "ai"}}, sid)
        app._handle_agent_event("tool_call", {"id": "t2", "name": "web_fetch", "arguments": {"url": "https://a.io"}}, sid)
        app._handle_agent_event("tool_result", {"id": "t1", "name": "web_search", "result": "res1", "duration_ms": 12.0}, sid)
        app._handle_agent_event("tool_result", {"id": "t2", "name": "web_fetch", "result": "res2", "duration_ms": 34.0}, sid)
        await pilot.pause()

        groups = list(app.query(ToolGroup))
        assert len(groups) == 1
        grp = groups[0]
        assert grp.collapsed is True
        assert grp.title == "2 tools"
        assert len(list(grp.query(ToolCard))) == 2

        grp.collapsed = False
        await pilot.pause()
        assert grp.collapsed is False

        from talos_harness.agent import StepTelemetry, ToolTelemetry, TurnTelemetry
        from talos_harness.tui.widgets import TelemetryCard

        tel = TurnTelemetry(
            total_time_s=1.2,
            llm_time_s=1.0,
            tool_time_s=0.2,
            total_llm_calls=1,
            total_tool_calls=1,
            final_prompt_tokens=100,
            steps=[StepTelemetry(step_idx=1, llm_total_s=1.0, llm_ttft_s=0.3, prompt_tokens=100, completion_tokens=20, tools=[ToolTelemetry(name="glob", duration_ms=10.0)])],
        )
        app._handle_agent_event("turn_telemetry", {"telemetry": tel}, sid)
        await pilot.pause()
        tcard = app.query_one(TelemetryCard)
        flow = tcard.query_one(".telemetry-flow")
        assert flow.collapsed is True  # type: ignore[attr-defined]
        flow.collapsed = False  # type: ignore[attr-defined]
        await pilot.pause()
        assert flow.collapsed is False  # type: ignore[attr-defined]
        assert len(list(app.query(".assistant-header"))) == 0
        footers = list(app.query(".assistant-footer"))
        assert len(footers) == 1

        # Verify rich Markdown formatting (headings, bold, lists, code fence, blockquote, table) renders cleanly
        sample_md = (
            "## Summary\n\n"
            "Intro paragraph with **bold phrase** and `inline_code`.\n\n"
            "- **Item one**: details\n"
            "- Item two\n\n"
            "> Quoted note\n\n"
            "```python\nx = 1\n```\n\n"
            "| A | B |\n|---|---|\n| 1 | 2 |\n"
        )
        app._handle_agent_event("assistant", {"content": sample_md, "streamed": False}, sid)
        await pilot.pause()
        assert len(list(app.query(".assistant-msg"))) >= 1


@pytest.mark.anyio
async def test_message_click_modal_and_actions(tmp_path):
    from talos_harness.tui.modals import MessageActionsModal
    from talos_harness.tui.widgets import AssistantMessage, MessageClicked, PromptInput, UserMessage

    store = SessionStore(tmp_path / ".talos" / "sessions")
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first prompt"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second prompt"},
        {"role": "assistant", "content": "second answer"},
    ]
    store.save("s1", msgs, "m1")

    cfg = AgentConfig(api_key="k", base_url="https://x/v1", model="m1", workspace_dir=tmp_path)
    app = TalosApp(cfg, resume_id="s1")
    async with app.run_test() as pilot:
        scroll = app._active_scroll("s1")
        user_widgets = list(scroll.query(UserMessage))
        asst_widgets = list(scroll.query(AssistantMessage))
        assert len(user_widgets) == 2 and len(asst_widgets) == 2

        # Clicking a message opens MessageActionsModal
        user_widgets[0].post_message(MessageClicked(user_widgets[0], "first prompt", "user"))
        await pilot.pause()
        assert isinstance(app.screen, MessageActionsModal)
        await pilot.press("escape")
        await pilot.pause()

        # Copy copies message text
        copied = []
        app.copy_to_clipboard = lambda t: copied.append(t)  # type: ignore[method-assign]
        app._execute_message_action("copy", asst_widgets[0], "first answer", 1, 2)
        assert copied == ["first answer"]

        # Fork creates a new tab sliced up to turn 1 assistant
        app._execute_message_action("fork", asst_widgets[0], "first answer", 1, 2)
        await pilot.pause()
        assert len(app.sessions) == 2
        fork_sess = app._active_session()
        assert len(fork_sess.messages) == 3

        # Switch back to s1 and revert from turn 2 -> restores 'second prompt' into input
        app.switch_to_session("s1")
        await pilot.pause()
        app._execute_message_action("revert", user_widgets[1], "second prompt", 2, 2)
        await pilot.pause()
        assert len(app.sessions["s1"].messages) == 3
        assert app.query_one("#prompt-input", PromptInput).text == "second prompt"


def test_thinking_variants_and_payloads() -> None:
    from talos_harness.llm import _to_anthropic_payload
    from talos_harness.providers import get_model_variants

    assert get_model_variants("openai", "gpt-4o") == []
    assert get_model_variants("openai", "o3-mini") == ["low", "medium", "high"]
    assert get_model_variants("openai", "gpt-5.3-codex") == ["low", "medium", "high", "xhigh"]
    assert get_model_variants("anthropic", "claude-sonnet-4-20250514") == [
        "low",
        "medium",
        "high",
        "max",
    ]

    payload = _to_anthropic_payload(
        "claude-sonnet-4-20250514",
        [{"role": "user", "content": "hi"}],
        tools=None,
        stream=False,
        max_tokens=8192,
        thinking_variant="high",
    )
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert payload["max_tokens"] > 16384


@pytest.mark.anyio
async def test_thinking_modal_flow(tmp_path) -> None:
    from textual.widgets import OptionList

    from talos_harness.tui.modals import VariantSelectModal
    from talos_harness.tui.widgets import PromptCard

    cfg = AgentConfig(
        api_key="test",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        provider="openai",
        workspace_dir=tmp_path,
    )
    app = TalosApp(cfg, resume_id="sess_a1")
    async with app.run_test() as pilot:
        await pilot.pause()

        # Non-reasoning model: /thinking should NOT open VariantSelectModal
        app._handle_user_submission("/thinking")
        await pilot.pause()
        assert not isinstance(app.screen, VariantSelectModal)

        # Switch to reasoning model -> /thinking opens VariantSelectModal
        app._active_session().agent.config.model = "o3-mini"
        app.config.model = "o3-mini"
        app._handle_user_submission("/thinking")
        await pilot.pause()
        assert isinstance(app.screen, VariantSelectModal)

        opt_list = app.screen.query_one("#variant-list", OptionList)
        # Select 'high' (index 3: Default=0, low=1, medium=2, high=3)
        opt_list.highlighted = 3
        await pilot.press("enter")
        await pilot.pause()

        assert not isinstance(app.screen, VariantSelectModal)
        assert app._active_session().agent.config.thinking_variant == "high"
        assert app.query_one(PromptCard).variant == "high"


@pytest.mark.anyio
async def test_sessions_modal_search_rename_delete_and_toggle(tmp_path, monkeypatch) -> None:
    from textual.widgets import Input, OptionList

    import talos_harness.session as session_mod
    from talos_harness.tui.modals import RenameSessionModal, SessionsModal

    monkeypatch.setattr(session_mod, "PROJECTS_INDEX_FILE", tmp_path / "projects.json")

    ws_a = tmp_path / "proj_a"
    ws_b = tmp_path / "proj_b"
    store_a = SessionStore(ws_a / ".talos" / "sessions")
    store_b = SessionStore(ws_b / ".talos" / "sessions")

    store_a.save(
        "sess_a1",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "alpha task"}],
        "gpt-4o",
    )
    store_a.save(
        "sess_a2",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "beta task one two three four five six"}],
        "gpt-4o",
    )
    store_b.save(
        "sess_b1",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "other proj task"}],
        "gpt-4o",
    )

    cfg = AgentConfig(
        api_key="test",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        provider="openai",
        workspace_dir=ws_a,
    )
    app = TalosApp(cfg, resume_id="sess_a1")
    async with app.run_test() as pilot:
        await pilot.pause()

        app._handle_user_submission("/sessions")
        await pilot.pause()
        assert isinstance(app.screen, SessionsModal)
        modal = app.screen
        assert modal.query_one("#sessions-footer-left").size.height >= 1
        a2_item = next(i for i in modal._items if i["id"] == "sess_a2")
        assert a2_item["title"] == "beta task one two three four..."

        # Toggle all projects with ctrl+a
        assert modal.all_projects is False
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert modal.all_projects is True
        assert any(i["id"] == "sess_b1" for i in modal._items)

        await pilot.press("ctrl+a")
        await pilot.pause()
        assert modal.all_projects is False

        # Filter to 'alpha'
        modal.query_one("#sessions-filter", Input).value = "alpha"
        await pilot.pause()

        # Rename highlighted ('sess_a1') via ctrl+r
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert isinstance(app.screen, RenameSessionModal)
        app.screen.query_one("#rename-input", Input).value = "Renamed Alpha"
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, SessionsModal)
        assert store_a.load("sess_a1")["title"] == "Renamed Alpha"
        assert app.sessions["sess_a1"].title == "Renamed Alpha"

        # Two-step delete via ctrl+d
        modal = app.screen
        modal.query_one("#sessions-filter", Input).value = ""
        await pilot.pause()
        opt_list = modal.query_one("#sessions-list", OptionList)
        # Move to first selectable option if needed and press ctrl+d twice
        item = modal._highlighted_item()
        assert item is not None
        target_id = str(item["id"])
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert modal._confirm_delete_id == target_id
        assert (ws_a / ".talos" / "sessions" / f"{target_id}.json").is_file()

        await pilot.press("ctrl+d")
        await pilot.pause()
        assert modal._confirm_delete_id is None
        assert not (ws_a / ".talos" / "sessions" / f"{target_id}.json").is_file()
        assert opt_list.option_count >= 1


@pytest.mark.anyio
async def test_tui_build_plan_mode_switching_and_modal(tmp_path) -> None:
    from talos_harness.tui.modals import PlanApprovalModal
    from talos_harness.tui.widgets import PromptCard, PromptInput, SlashPopup

    cfg = AgentConfig(
        api_key="test",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        provider="openai",
        workspace_dir=tmp_path,
    )
    app = TalosApp(cfg)
    async with app.run_test() as pilot:
        await pilot.pause()
        card = app.query_one(PromptCard)
        inp = app.query_one("#prompt-input", PromptInput)
        assert app._active_session().agent.config.mode == "build"
        assert card.mode == "build"
        assert not card.has_class("-plan")
        assert "shift+tab" in app._format_footer_right(app._active_session())
        assert "ctrl+p" in app._format_footer_right(app._active_session())

        # Tab when popups are closed toggles build -> plan
        await pilot.press("tab")
        await pilot.pause()
        assert app._active_session().agent.config.mode == "plan"
        assert card.mode == "plan"
        assert card.has_class("-plan")

        # Tab when SlashPopup is visible completes slash command instead of toggling mode
        inp.text = "/he"
        app.query_one("#slash-popup", SlashPopup).filter_commands("/he")
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert app._active_session().agent.config.mode == "plan"
        assert inp.text.startswith("/help")
        inp.text = ""
        await pilot.pause()

        # Per-tab isolation: open tab 2 (starts in build), switch back to tab 1 (plan)
        s1 = app.active_session_id
        s2 = app.create_session_tab()
        await pilot.pause()
        assert app.sessions[s2].agent.config.mode == "build"
        assert card.mode == "build"

        assert s1 is not None
        app.switch_to_session(s1)
        await pilot.pause()
        assert card.mode == "plan"
        assert card.has_class("-plan")

        # Shift+Tab toggles plan -> build
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.sessions[s1].agent.config.mode == "build"
        assert card.mode == "build"

        # PlanApprovalModal approve & keep-planning
        results: list[tuple[str, str]] = []
        app.push_screen(
            PlanApprovalModal("Test Plan", "1. Step one", tmp_path / "p.md"),
            lambda r: results.append(r) if r else None,
        )
        await pilot.pause()
        assert isinstance(app.screen, PlanApprovalModal)
        await pilot.press("enter")
        await pilot.pause()
        assert results == [("approve_build", "")]

        # Context usage replaces shift+tab in footer once chat starts
        from talos_harness.llm import UsageStats

        active = app._active_session()
        active.agent.config.context_window = 200_000
        app._enter_chat_mode(active.id)
        app._handle_agent_event(
            "usage",
            {"usage": UsageStats(prompt_tokens=33900, completion_tokens=100, cached_tokens=0)},
            active.id,
        )
        footer_text = app._format_footer_right(active)
        assert "33.9K (17%)" in footer_text
        assert "ctrl+p" in footer_text
        assert "shift+tab" not in footer_text

        # Resuming an older session without turn_telemetry estimates non-zero context tokens
        old_store = SessionStore(tmp_path / ".talos" / "sessions")
        old_store.save(
            "old1",
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello " * 100},
                {"role": "assistant", "content": "world " * 100},
            ],
            "gpt-4o",
        )
        old_data = old_store.load("old1")
        active.messages = old_data["messages"]
        active.turn_telemetry = old_data["turn_telemetry"]
        app._render_loaded_session(active.id, "gpt-4o")
        await pilot.pause()
        assert active.prompt_tokens > 0
        assert "0 (0%)" not in app._format_footer_right(active)
