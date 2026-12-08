import shutil
import threading
from dataclasses import dataclass, field
from typing import Any

from textual import work
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import ContentSwitcher, Markdown, OptionList, Static, TextArea

from talos_harness.agent import Agent
from talos_harness.checkpoints import CheckpointManager
from talos_harness.commands import handle_command
from talos_harness.config import AgentConfig
from talos_harness.providers import discover_all_connected_models, invalidate_model_cache
from talos_harness.session import SessionStore, new_session_id
from talos_harness.tui.modals import (
    ApprovalModal,
    CommandPaletteModal,
    ConnectKeyModal,
    ModelSelectModal,
    ProviderSelectModal,
)
from talos_harness.tui.tabs import SessionTabBar, TabItem
from talos_harness.tui.widgets import (
    AssistantMessage,
    HeroLogo,
    PromptCard,
    PromptInput,
    QuickActionsBox,
    SlashPopup,
    TelemetryCard,
    ThinkingLoader,
    ToolCard,
    TopBar,
    UserMessage,
)


def _format_tool_title(name: str, args: dict[str, Any]) -> str:
    if name == "glob":
        return f'glob({args.get("pattern", "")!r})'
    if name == "grep":
        pat = repr(args.get("pattern", ""))
        inc = args.get("include")
        return f"grep({pat}, include={inc!r})" if inc else f"grep({pat})"
    if name == "read_file":
        path = repr(args.get("path", ""))
        offset = args.get("offset")
        limit = args.get("limit")
        if offset or limit:
            start = offset or 1
            end = start + (limit or 200) - 1
            return f"read_file({path}, lines {start}..{end})"
        return f"read_file({path})"

    parts = []
    for k, v in args.items():
        val = repr(v)
        if len(val) > 50:
            val = val[:50] + "..."
        parts.append(f"{k}={val}")
    return f"{name}({', '.join(parts)})"


@dataclass
class ActiveSession:
    id: str
    title: str
    messages: list[dict[str, Any]]
    turn_checkpoints: list[dict[str, Any]] = field(default_factory=list)
    in_chat: bool = False
    tool_cards: dict[str, ToolCard] = field(default_factory=dict)


class TalosApp(App):
    TITLE = "Talos"
    CSS_PATH = "styles.tcss"
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("ctrl+t", "new_tab", "New Tab", priority=True),
        Binding("ctrl+w", "close_tab", "Close Tab", priority=True),
        Binding("ctrl+p", "open_commands", "Commands", priority=True),
        Binding("ctrl+l", "run_slash('/clear')", "Clear chat"),
        Binding("ctrl+m", "select_model", "Select model", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        ("escape", "interrupt_turn", "Interrupt"),
        ("alt+1", "switch_tab(0)", "Tab 1"),
        ("alt+2", "switch_tab(1)", "Tab 2"),
        ("alt+3", "switch_tab(2)", "Tab 3"),
        ("alt+4", "switch_tab(3)", "Tab 4"),
        ("alt+5", "switch_tab(4)", "Tab 5"),
        ("alt+6", "switch_tab(5)", "Tab 6"),
        ("alt+7", "switch_tab(6)", "Tab 7"),
        ("alt+8", "switch_tab(7)", "Tab 8"),
        ("alt+9", "switch_tab(8)", "Tab 9"),
    ]

    def __init__(self, config: AgentConfig, resume_id: str | None = None) -> None:
        super().__init__()
        self.config = config
        self.resume_id = resume_id
        self.store = SessionStore(config.workspace_dir / ".talos" / "sessions")
        self.checkpoints = CheckpointManager(config.workspace_dir)
        self.agent = Agent(
            config,
            on_event=self._on_agent_event,
            approval_handler=self._approval_bridge,
        )
        self.sessions: dict[str, ActiveSession] = {}
        self.active_session_id: str | None = None
        self._md_stream = None

    @property
    def session_id(self) -> str:
        return self.active_session_id or ""

    @property
    def messages(self) -> list[dict[str, Any]]:
        if self.active_session_id and self.active_session_id in self.sessions:
            return self.sessions[self.active_session_id].messages
        return []

    def _active_session(self) -> ActiveSession:
        assert self.active_session_id is not None
        return self.sessions[self.active_session_id]

    def _active_scroll(self, session_id: str | None = None) -> VerticalScroll:
        sid = session_id or self.active_session_id
        return self.query_one(f"#scroll-{sid}", VerticalScroll)

    def compose(self) -> ComposeResult:
        yield SessionTabBar()
        yield TopBar(
            workspace_dir=self.config.workspace_dir,
            model=self.config.model,
            skill_count=len(self.agent.skills),
            sandbox_backend=self.agent.sandbox_backend,
            shell_name=self.agent.shell_info.name,
        )

        with Vertical(id="main-pane"):
            yield HeroLogo(self.config.workspace_dir, id="hero")
            yield QuickActionsBox()
            yield Vertical(id="landing-spacer")
            switcher = ContentSwitcher(id="session-switcher")
            switcher.border_title = "CONVERSATION STREAM"
            yield switcher

            with Vertical(id="prompt-wrap"):
                yield SlashPopup(id="slash-popup")
                yield PromptCard(self.config.model, id="prompt-card")

        yield Static(
            "[bold #e4e4e7][Ctrl+T][/bold #e4e4e7] New Tab   "
            "[bold #e4e4e7][Ctrl+W][/bold #e4e4e7] Close   "
            "[bold #e4e4e7][Ctrl+P][/bold #e4e4e7] Commands   "
            "[bold #e4e4e7][Ctrl+M][/bold #e4e4e7] Models   "
            "[bold #e4e4e7][Ctrl+Q][/bold #e4e4e7] Quit",
            id="footer-bar",
        )

    def on_mount(self) -> None:
        self._warm_model_cache()
        if self.resume_id:
            try:
                data = self.store.load(self.resume_id)
                msgs = data["messages"]
                user_msgs = [m for m in msgs if m.get("role") == "user"]
                title = "Resumed"
                if user_msgs:
                    words = str(user_msgs[0].get("content", "")).strip().split()
                    if words:
                        title = " ".join(words[:3]).capitalize()
                self.create_session_tab(
                    session_id=data["id"],
                    title=title,
                    messages=msgs,
                    turn_checkpoints=data.get("checkpoints", []),
                )
                self._render_loaded_session()
            except FileNotFoundError:
                self.create_session_tab()
                self._enter_chat_mode()
                self._append_note(f"Session not found: {self.resume_id}")
        else:
            self.create_session_tab()

        self.query_one("#prompt-input", PromptInput).focus()

    def create_session_tab(
        self,
        session_id: str | None = None,
        title: str = "New Session",
        messages: list[dict[str, Any]] | None = None,
        turn_checkpoints: list[dict[str, Any]] | None = None,
    ) -> str:
        s_id = session_id or new_session_id()
        sess = ActiveSession(
            id=s_id,
            title=title,
            messages=messages if messages is not None else [
                {"role": "system", "content": self.agent.system_prompt}
            ],
            turn_checkpoints=turn_checkpoints if turn_checkpoints is not None else [],
        )
        self.sessions[s_id] = sess

        switcher = self.query_one("#session-switcher", ContentSwitcher)
        scroll = VerticalScroll(id=f"scroll-{s_id}", classes="chat-scroll-pane")
        switcher.mount(scroll)

        self.query_one(SessionTabBar).add_tab(s_id, title)
        self.switch_to_session(s_id)
        return s_id

    def switch_to_session(self, session_id: str) -> None:
        if session_id not in self.sessions:
            return
        self.active_session_id = session_id
        sess = self.sessions[session_id]

        switcher = self.query_one("#session-switcher", ContentSwitcher)
        switcher.current = f"scroll-{session_id}"
        self.query_one(SessionTabBar).set_active(session_id)

        if sess.in_chat:
            self.screen.add_class("in-chat")
        else:
            self.screen.remove_class("in-chat")
        self.query_one(TopBar).refresh_info(in_chat=sess.in_chat)

    def on_tab_item_selected(self, event: TabItem.Selected) -> None:
        self.switch_to_session(event.session_id)

    def on_tab_item_closed(self, event: TabItem.Closed) -> None:
        self.close_session_tab(event.session_id)

    def on_session_tab_bar_new_tab_requested(self, event: SessionTabBar.NewTabRequested) -> None:
        self.create_session_tab()

    def action_new_tab(self) -> None:
        self.create_session_tab()

    def action_close_tab(self) -> None:
        if self.active_session_id:
            self.close_session_tab(self.active_session_id)

    def close_session_tab(self, session_id: str) -> None:
        if len(self.sessions) <= 1:
            self.notify("Cannot close last active tab", severity="warning")
            return

        curr = self.sessions.pop(session_id, None)
        if curr and len(curr.messages) > 1:
            self.store.save(curr.id, curr.messages, self.config.model, checkpoints=curr.turn_checkpoints)

        self.query_one(SessionTabBar).remove_tab(session_id)
        self.query_one(f"#scroll-{session_id}", VerticalScroll).remove()

        next_id = next(iter(self.sessions.keys()))
        self.switch_to_session(next_id)

    def action_switch_tab(self, index: int) -> None:
        session_ids = list(self.sessions.keys())
        if 0 <= index < len(session_ids):
            self.switch_to_session(session_ids[index])

    def get_system_commands(self, screen: Screen):
        yield from super().get_system_commands(screen)
        yield SystemCommand("New session (/new)", "Start a fresh session", lambda: self.action_run_slash("/new"))
        yield SystemCommand("List sessions (/sessions)", "Show saved sessions", lambda: self.action_run_slash("/sessions"))
        yield SystemCommand("Compact context (/compact)", "Summarize older history", lambda: self.action_run_slash("/compact"))
        yield SystemCommand("Rewind turn (/rewind)", "Undo the last user turn", lambda: self.action_run_slash("/rewind"))
        yield SystemCommand("Show diff (/diff)", "Show file changes since session start", lambda: self.action_run_slash("/diff"))
        yield SystemCommand("Show TODOs (/todos)", "Display current TODO list", lambda: self.action_run_slash("/todos"))
        yield SystemCommand("Select model (/models)", "Switch active model", self.action_select_model)
        yield SystemCommand("Connect provider (/connect)", "Add a provider API key", self.action_open_connect_provider)

    def _enter_chat_mode(self, session_id: str | None = None) -> None:
        sid = session_id or self.active_session_id
        if sid and sid in self.sessions:
            self.sessions[sid].in_chat = True
        if sid == self.active_session_id and not self.screen.has_class("in-chat"):
            self.screen.add_class("in-chat")
            self.query_one(TopBar).refresh_info(in_chat=True)

    def _exit_chat_mode(self) -> None:
        if self.active_session_id and self.active_session_id in self.sessions:
            self.sessions[self.active_session_id].in_chat = False
        if self.screen.has_class("in-chat"):
            self.screen.remove_class("in-chat")
            self.query_one(TopBar).refresh_info(in_chat=False)
            self.query_one(QuickActionsBox).refresh_actions()

    def _append_to_chat(self, widget, session_id: str | None = None) -> None:
        scroll = self._active_scroll(session_id)
        scroll.mount(widget)
        scroll.scroll_end(animate=False)

    def _append_note(self, text: str, session_id: str | None = None) -> None:
        self._append_to_chat(Static(text, classes="system-note"), session_id=session_id)

    def _render_loaded_session(self) -> None:
        scroll = self._active_scroll()
        scroll.remove_children()
        self._enter_chat_mode()
        for msg in self.messages[1:]:
            role = msg.get("role")
            content = msg.get("content") or ""
            if role == "user" and content:
                self._append_to_chat(UserMessage(content))
            elif role == "assistant" and content:
                self._append_to_chat(AssistantMessage(content, self.config.model))

    def on_quick_actions_box_triggered(self, event: QuickActionsBox.Triggered) -> None:
        if not event.prompt:
            self.query_one("#prompt-input", PromptInput).focus()
            return
        self._handle_user_submission(event.prompt)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "prompt-input":
            return
        popup = self.query_one("#slash-popup", SlashPopup)
        popup.filter_commands(event.text_area.text)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "slash-popup":
            return
        cmd = str(event.option.id or "")
        popup = self.query_one("#slash-popup", SlashPopup)
        popup.dismiss()
        inp = self.query_one("#prompt-input", PromptInput)
        inp.text = ""
        if cmd:
            self._handle_user_submission(cmd)

    def on_prompt_input_submitted(self, event: PromptInput.Submitted) -> None:
        self._handle_user_submission(event.text)

    def action_run_slash(self, cmd: str) -> None:
        self._handle_user_submission(cmd)

    def action_open_commands(self) -> None:
        def _on_cmd(cmd: str | None) -> None:
            if cmd:
                self._handle_user_submission(cmd)

        self.push_screen(CommandPaletteModal(), _on_cmd)

    def action_interrupt_turn(self) -> None:
        if not self.active_session_id:
            return
        scroll = self._active_scroll()
        loaders = list(scroll.query("#thinking-indicator"))
        if loaders:
            for ind in loaders:
                ind.remove()
            self.workers.cancel_group(self, "agent_turn")
            self._append_note("[dim]Interrupted.[/dim]")

    def action_select_model(self) -> None:
        def _on_selected(choice: tuple[str, str] | None) -> None:
            if not choice:
                return
            p_id, m_id = choice
            try:
                self.agent.switch_model(p_id, m_id)
            except ValueError as e:
                self.notify(str(e), severity="error")
                return
            in_chat = self.screen.has_class("in-chat")
            self.query_one("#prompt-footer", Static).update(
                f"[bold #5b8af5]Build[/bold #5b8af5] · [bold #e4e4e7]{m_id}[/bold #e4e4e7] [dim]talos[/dim]"
            )
            self.query_one(TopBar).update_model(m_id, in_chat=in_chat)
            self.notify(f"Switched model to {m_id}")

        self.push_screen(ModelSelectModal(), _on_selected)

    def action_open_connect_provider(self, reopen_models: bool = False) -> None:
        def _on_provider(provider_id: str | None) -> None:
            if not provider_id:
                if reopen_models:
                    self.action_select_model()
                return

            def _on_key(saved: bool | None) -> None:
                if saved:
                    invalidate_model_cache()
                    self.notify(f"Connected {provider_id}")
                if reopen_models or saved:
                    self.action_select_model()

            self.push_screen(ConnectKeyModal(provider_id), _on_key)

        self.push_screen(ProviderSelectModal(), _on_provider)

    def _handle_user_submission(self, text: str) -> None:
        if text.strip() == "/models":
            self.action_select_model()
            return
        if text.strip() == "/connect":
            self.action_open_connect_provider()
            return
        if text.strip() == "/compact":
            self._enter_chat_mode()
            self._run_compact()
            return

        sess = self._active_session()
        if text.startswith("/"):
            result = handle_command(
                text,
                sess.id,
                sess.messages,
                self.agent,
                self.store,
                checkpoints=self.checkpoints,
                turn_checkpoints=sess.turn_checkpoints,
            )
            if result.handled:
                if result.messages is not None:
                    sess.messages = result.messages
                if result.checkpoints is not None:
                    sess.turn_checkpoints = result.checkpoints
                if result.should_exit:
                    self.exit()
                    return

                cmd_name = text.strip().split()[0]
                if cmd_name in ("/new", "/clear"):
                    sess.tool_cards.clear()
                    sess.title = "New Session"
                    for tab in self.query(TabItem):
                        if tab.session_id == sess.id:
                            tab.update_title("New Session")
                            break
                    self._active_scroll().remove_children()
                    self._exit_chat_mode()
                    return
                if cmd_name in ("/resume", "/rewind"):
                    self._render_loaded_session()
                else:
                    self._enter_chat_mode()

                if result.output:
                    self._append_note(result.output)
                return

        self._enter_chat_mode()
        self._append_to_chat(UserMessage(text))
        sess.messages.append({"role": "user", "content": text})
        self._run_agent_turn(sess)

    @work(thread=True)
    def _warm_model_cache(self) -> None:
        discover_all_connected_models()

    @work(thread=True, exclusive=True, group="agent_turn")
    def _run_agent_turn(self, sess: ActiveSession) -> None:
        try:
            if shutil.which("git") and self.checkpoints.is_safe_workspace():
                sha = self.checkpoints.snapshot()
                if sha:
                    sess.turn_checkpoints.append({"tree_sha": sha})
            self.agent.run_turn(sess.messages)
            self.store.save(
                sess.id,
                sess.messages,
                self.config.model,
                checkpoints=sess.turn_checkpoints,
            )
            self.call_from_thread(self._maybe_autotitle, sess)
        except Exception as e:
            self.call_from_thread(self._handle_agent_event, "error", {"error": str(e)})
        finally:
            self.call_from_thread(self._stop_md_stream)

    def _maybe_autotitle(self, sess: ActiveSession) -> None:
        if sess.title == "New Session" and len(sess.messages) >= 3:
            first_prompt = str(sess.messages[1].get("content", "")).strip()
            words = first_prompt.split()
            if words:
                clean_title = " ".join(words[:3]).capitalize()
                sess.title = clean_title
                for tab in self.query(TabItem):
                    if tab.session_id == sess.id:
                        tab.update_title(clean_title)
                        break

    @work(thread=True, exclusive=True)
    def _run_compact(self) -> None:
        sess = self._active_session()
        try:
            result = handle_command(
                "/compact",
                sess.id,
                sess.messages,
                self.agent,
                self.store,
                checkpoints=self.checkpoints,
                turn_checkpoints=sess.turn_checkpoints,
            )
            if result.messages is not None:
                sess.messages = result.messages
            if result.output:
                self.call_from_thread(self._append_note, result.output)
        except Exception as e:
            self.call_from_thread(self._handle_agent_event, "error", {"error": str(e)})

    async def _start_md_stream(self) -> None:
        scroll = self._active_scroll()
        for ind in scroll.query("#thinking-indicator"):
            ind.remove()
        await scroll.mount(Static(f"[dim]Talos · {self.config.model}[/dim]", classes="assistant-header"))
        md = Markdown("", classes="assistant-msg")
        await scroll.mount(md)
        self._md_stream = Markdown.get_stream(md)

    async def _write_md_delta(self, delta: str) -> None:
        if self._md_stream is not None:
            await self._md_stream.write(delta)
            self._active_scroll().scroll_end(animate=False)

    async def _stop_md_stream(self) -> None:
        if self._md_stream is not None:
            await self._md_stream.stop()
            self._md_stream = None

    def _on_agent_event(self, event_type: str, data: dict[str, Any]) -> None:
        if event_type == "stream_start":
            self.call_from_thread(self._start_md_stream)
            return
        if event_type == "text_delta":
            self.call_from_thread(self._write_md_delta, data["delta"])
            return
        if event_type == "stream_end":
            self.call_from_thread(self._stop_md_stream)
            return

        if threading.get_ident() == self._thread_id:
            self._handle_agent_event(event_type, data)
        else:
            self.call_from_thread(self._handle_agent_event, event_type, data)

    def _handle_agent_event(self, event_type: str, data: dict[str, Any]) -> None:
        sess = self._active_session()
        scroll = self._active_scroll()

        if event_type == "thinking":
            existing = scroll.query("#thinking-indicator")
            if not existing:
                self._append_to_chat(ThinkingLoader(id="thinking-indicator"))
            return

        for ind in scroll.query("#thinking-indicator"):
            ind.remove()

        if event_type == "tool_call":
            name = data.get("name", "")
            if name == "write_todos":
                return
            title = _format_tool_title(name, data.get("arguments", {}))
            card = ToolCard(title=f"⏳ {title}")
            tc_id = data.get("id")
            if tc_id:
                sess.tool_cards[tc_id] = card
            self._append_to_chat(card)
        elif event_type == "tool_result":
            name = data.get("name", "")
            if name == "write_todos":
                return
            output = data.get("result", "")
            if len(output) > 2000:
                output = output[:2000] + f"\n... ({len(output) - 2000} more chars)"
            tc_id = data.get("id", "")
            dur_ms = data.get("duration_ms")
            dur_suffix = f" [{dur_ms}ms]" if dur_ms is not None else ""
            card = sess.tool_cards.pop(tc_id, None) if tc_id else None
            if card is not None:
                card.set_output(output)
                if card.title.startswith("⏳ "):
                    card.title = "✓ " + card.title[2:] + dur_suffix
            else:
                self._append_to_chat(ToolCard(title=f"✓ {name}{dur_suffix}", output=output))
        elif event_type == "todos_updated":
            items = data.get("items", [])
            done = sum(1 for t in items if t.status == "done")
            icons = {
                "done": "[green]✓[/green]",
                "in_progress": "[yellow]▶[/yellow]",
                "pending": "[dim]○[/dim]",
            }
            lines = [f"{icons.get(t.status, '○')} {t.content}" for t in items]
            header = f"[bold]TODOs ({done}/{len(items)} done)[/bold]\n"
            self._append_to_chat(Static(header + "\n".join(lines), classes="todo-card"))
        elif event_type == "usage":
            usage = data.get("usage")
            if usage is not None:
                self.query_one(TopBar).update_usage(usage, in_chat=self.screen.has_class("in-chat"))
        elif event_type == "assistant":
            if data.get("streamed") is True:
                return
            content = data.get("content", "")
            self._append_to_chat(AssistantMessage(content, self.config.model))
        elif event_type == "compacted":
            before = data.get("before", 0)
            after = data.get("after", 0)
            self._append_note(f"Context compacted ({before} -> {after} messages)")
        elif event_type == "subagent_start":
            self._append_note("  ↳ [sub-agent] started")
        elif event_type == "subagent_tool":
            title = _format_tool_title(data.get("name", ""), data.get("arguments", {}))
            self._append_note(f"  ↳ [sub-agent] {title}")
        elif event_type == "subagent_done":
            self._append_note("  ↳ [sub-agent] finished")
        elif event_type == "turn_telemetry":
            scroll.mount(TelemetryCard(data, classes="telemetry-card"))
            scroll.scroll_end(animate=False)
        elif event_type == "error":
            self._append_note(f"[red]Error: {data.get('error', '')}[/red]")

    def _approval_bridge(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        done = threading.Event()
        result = ["no"]

        def _on_dismiss(choice: str | None) -> None:
            result[0] = choice or "no"
            done.set()

        self.call_from_thread(
            self.push_screen,
            ApprovalModal(tool_name, args, reason),
            _on_dismiss,
        )
        done.wait()
        return result[0]
