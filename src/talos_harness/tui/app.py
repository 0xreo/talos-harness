import json
import shutil
import threading
from dataclasses import asdict, dataclass, field
from dataclasses import replace as dc_replace
from typing import Any

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import ContentSwitcher, Markdown, Static

from talos_harness.agent import Agent
from talos_harness.checkpoints import CheckpointManager
from talos_harness.commands import handle_command
from talos_harness.config import AgentConfig
from talos_harness.logs import get_logger
from talos_harness.mcp_client import McpManager
from talos_harness.providers import discover_all_connected_models
from talos_harness.session import SessionStore, new_session_id
from talos_harness.tui.actions import TalosActionsMixin
from talos_harness.tui.session_view import (
    format_tool_title,
    render_session_messages,
    repair_orphaned_tool_calls,
)
from talos_harness.tui.tabs import SessionTabBar, TabItem
from talos_harness.tui.widgets import (
    AssistantMessage,
    AtFilePopup,
    HeroLogo,
    PromptCard,
    PromptInput,
    QuickActionsBox,
    SlashPopup,
    TelemetryCard,
    ThinkingLoader,
    ToolCard,
    ToolGroup,
)

_log = get_logger("tui.app")


def _resolve_session_tokens(
    messages: list[dict[str, Any]], turn_telemetry: list[dict[str, Any]]
) -> int:
    if turn_telemetry:
        tok = int(turn_telemetry[-1].get("final_prompt_tokens", 0) or 0)
        if tok > 0:
            return tok
    if len(messages) > 1:
        chars = sum(len(json.dumps(m, default=str)) for m in messages)
        return max(1, chars // 4)
    return 0


@dataclass
class ActiveSession:
    id: str
    title: str
    agent: Agent
    messages: list[dict[str, Any]]
    turn_checkpoints: list[dict[str, Any]] = field(default_factory=list)
    turn_telemetry: list[dict[str, Any]] = field(default_factory=list)
    in_chat: bool = False
    tool_cards: dict[str, tuple[ToolCard, ToolGroup | None]] = field(default_factory=dict)
    active_tool_group: ToolGroup | None = None
    md_stream: Any = None
    is_busy: bool = False
    cancel_event: threading.Event | None = None
    prompt_tokens: int = 0


class TalosApp(TalosActionsMixin, App):
    TITLE = "Talos"
    CSS_PATH = "styles.tcss"
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("ctrl+t", "new_tab", "New Tab", priority=True),
        Binding("ctrl+w", "close_tab", "Close Tab", priority=True),
        Binding("ctrl+p", "open_commands", "Commands", priority=True),
        Binding("ctrl+l", "run_slash('/clear')", "Clear chat"),
        Binding("ctrl+m", "select_model", "Select model", priority=True),
        Binding("shift+tab", "toggle_mode", "Toggle Mode"),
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
        self.sessions: dict[str, ActiveSession] = {}
        self.active_session_id: str | None = None
        self._closing = False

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

        with Vertical(id="main-pane"):
            yield HeroLogo(self.config.workspace_dir, id="hero")
            yield QuickActionsBox()
            yield Vertical(id="landing-spacer")
            yield ContentSwitcher(id="session-switcher")

            with Vertical(id="prompt-wrap"):
                yield SlashPopup(id="slash-popup")
                yield AtFilePopup(self.config.workspace_dir, id="at-file-popup")
                yield PromptCard(
                    self.config.model,
                    variant=self.config.thinking_variant,
                    mode=self.config.mode,
                    provider=self.config.provider,
                    id="prompt-card",
                )

        mcp_count = (
            self._active_session().agent.mcp_manager.server_count
            if self.active_session_id and self.active_session_id in self.sessions
            else McpManager(self.config.workspace_dir).server_count
        )
        mcp_label = "mcp" if mcp_count == 1 else "mcps"
        with Horizontal(id="footer-bar"):
            yield Static(f"[green]●[/green] {mcp_count} {mcp_label}", id="footer-left")
            yield Static(
                "[bold #e4e4e7]shift+tab[/bold #e4e4e7] mode   "
                "[bold #e4e4e7]ctrl+p[/bold #e4e4e7] commands",
                id="footer-right",
            )

    def on_mount(self) -> None:
        self._warm_model_cache()
        self._warm_file_index()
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
                    turn_telemetry=data.get("turn_telemetry", []),
                    mode=str(data.get("mode") or self.config.mode),
                )
                self._render_loaded_session(
                    session_id=data["id"],
                    model=data.get("model") or self.config.model,
                )
            except FileNotFoundError:
                self.create_session_tab()
                self._enter_chat_mode()
                self._append_note(f"Session not found: {self.resume_id}")
        else:
            self.create_session_tab()

        self.query_one("#prompt-input", PromptInput).focus()
        if not self.config.api_key:
            self.call_later(lambda: self.action_open_connect_provider(reopen_models=True))

    def create_session_tab(
        self,
        session_id: str | None = None,
        title: str = "New Session",
        messages: list[dict[str, Any]] | None = None,
        turn_checkpoints: list[dict[str, Any]] | None = None,
        turn_telemetry: list[dict[str, Any]] | None = None,
        mode: str | None = None,
    ) -> str:
        s_id = session_id or new_session_id()
        tab_cfg = dc_replace(self.config, default_headers=dict(self.config.default_headers))
        if mode in ("build", "plan"):
            tab_cfg.mode = mode
        sess_agent = Agent(
            tab_cfg,
            approval_handler=self._approval_bridge,
            plan_approval_handler=self._plan_approval_bridge,
            session_id=s_id,
        )
        ckpts = turn_checkpoints if turn_checkpoints is not None else []
        tels = turn_telemetry if turn_telemetry is not None else []
        msgs = messages if messages is not None else [
            {"role": "system", "content": sess_agent.system_prompt}
        ]
        sess = ActiveSession(
            id=s_id,
            title=title,
            agent=sess_agent,
            messages=msgs,
            turn_checkpoints=ckpts,
            turn_telemetry=tels,
            prompt_tokens=_resolve_session_tokens(msgs, tels),
        )
        sess_agent.on_event = lambda et, d, _s=sess: self._on_agent_event(et, d, _s.id)
        self.sessions[s_id] = sess

        switcher = self.query_one("#session-switcher", ContentSwitcher)
        scroll = VerticalScroll(id=f"scroll-{s_id}", classes="chat-scroll-pane")
        switcher.mount(scroll)

        self.query_one(SessionTabBar).add_tab(s_id, title)
        self.switch_to_session(s_id)
        return s_id

    def _rekey_session(self, sess: ActiveSession, new_id: str, new_title: str | None = None) -> None:
        old_id = sess.id
        if new_id != old_id:
            if new_id in self.sessions:
                self.switch_to_session(new_id)
                return
            self.sessions.pop(old_id, None)
            sess.id = new_id
            sess.agent.session_id = new_id
            self.sessions[new_id] = sess
            if self.active_session_id == old_id:
                self.active_session_id = new_id
            for tab in self.query(TabItem):
                if tab.session_id == old_id:
                    tab.session_id = new_id
                    if new_title is not None:
                        tab.update_title(new_title)
                    break
            switcher = self.query_one("#session-switcher", ContentSwitcher)
            new_scroll = VerticalScroll(id=f"scroll-{new_id}", classes="chat-scroll-pane")
            switcher.mount(new_scroll)
            switcher.current = f"scroll-{new_id}"
            try:
                self.query_one(f"#scroll-{old_id}", VerticalScroll).remove()
            except Exception as e:
                _log.debug("Removing old scroll pane %s skipped: %s", old_id, e)
            self.query_one(SessionTabBar).set_active(new_id)
        elif new_title is not None:
            for tab in self.query(TabItem):
                if tab.session_id == new_id:
                    tab.update_title(new_title)
                    break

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
        self.query_one(PromptCard).set_model(
            sess.agent.config.model,
            sess.agent.config.thinking_variant,
            sess.agent.config.mode,
            sess.agent.config.provider,
        )
        self._update_footer_right(sess)

    def _format_footer_right(self, sess: ActiveSession | None) -> str:
        if sess is None or not sess.in_chat:
            return (
                "[bold #e4e4e7]shift+tab[/bold #e4e4e7] mode   "
                "[bold #e4e4e7]ctrl+p[/bold #e4e4e7] commands"
            )
        tok = max(0, sess.prompt_tokens)
        tok_str = f"{tok / 1000:.1f}K" if tok >= 1000 else str(tok)
        ctx_win = max(1, sess.agent.config.context_window)
        pct = min(100, round(tok * 100 / ctx_win))
        return f"[dim]{tok_str} ({pct}%)[/dim]   [bold #e4e4e7]ctrl+p[/bold #e4e4e7] commands"

    def _update_footer_right(self, sess: ActiveSession | None = None) -> None:
        target = sess
        if target is None and self.active_session_id and self.active_session_id in self.sessions:
            target = self.sessions[self.active_session_id]
        try:
            self.query_one("#footer-right", Static).update(self._format_footer_right(target))
        except Exception:
            pass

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
        if curr:
            if curr.cancel_event is not None:
                curr.cancel_event.set()
            curr.agent.close()
            if len(curr.messages) > 1:
                repair_orphaned_tool_calls(curr.messages)
                self.store.save(
                    curr.id,
                    curr.messages,
                    curr.agent.config.model,
                    checkpoints=curr.turn_checkpoints,
                    turn_telemetry=curr.turn_telemetry,
                    mode=curr.agent.config.mode,
                )

        self.query_one(SessionTabBar).remove_tab(session_id)
        self.query_one(f"#scroll-{session_id}", VerticalScroll).remove()

        next_id = next(iter(self.sessions.keys()))
        self.switch_to_session(next_id)

    def action_switch_tab(self, index: int) -> None:
        session_ids = list(self.sessions.keys())
        if 0 <= index < len(session_ids):
            self.switch_to_session(session_ids[index])

    def _enter_chat_mode(self, session_id: str | None = None) -> None:
        sid = session_id or self.active_session_id
        if sid and sid in self.sessions:
            self.sessions[sid].in_chat = True
        if sid == self.active_session_id and not self.screen.has_class("in-chat"):
            self.screen.add_class("in-chat")
        if sid == self.active_session_id:
            self._update_footer_right(self.sessions.get(sid) if sid else None)

    def _exit_chat_mode(self) -> None:
        if self.active_session_id and self.active_session_id in self.sessions:
            self.sessions[self.active_session_id].in_chat = False
            self.sessions[self.active_session_id].prompt_tokens = 0
        if self.screen.has_class("in-chat"):
            self.screen.remove_class("in-chat")
            self.query_one(QuickActionsBox).refresh_actions()
        self._update_footer_right()

    def _append_to_chat(self, widget, session_id: str | None = None) -> None:
        scroll = self._active_scroll(session_id)
        scroll.mount(widget)
        scroll.scroll_end(animate=False)

    def _append_note(self, text: str, session_id: str | None = None) -> None:
        self._append_to_chat(Static(text, classes="system-note"), session_id=session_id)

    def _render_loaded_session(
        self,
        session_id: str | None = None,
        model: str | None = None,
    ) -> None:
        sid = session_id or self.active_session_id
        sess = self.sessions.get(sid) if sid else None
        if sess is None:
            return
        sess.prompt_tokens = _resolve_session_tokens(sess.messages, sess.turn_telemetry)
        self._enter_chat_mode(sid)
        render_session_messages(
            self._active_scroll(sid),
            sess.messages,
            model or sess.agent.config.model,
            turn_telemetry=sess.turn_telemetry,
        )

    @work(thread=True)
    def _warm_model_cache(self) -> None:
        discover_all_connected_models()

    @work(thread=True)
    def _warm_file_index(self) -> None:
        try:
            self.query_one("#at-file-popup", AtFilePopup).index.refresh()
        except Exception as e:
            _log.debug("Warming file index skipped: %s", e)

    @work(thread=True)
    def _run_agent_turn(self, sess: ActiveSession) -> None:
        sess.is_busy = True
        sess.cancel_event = threading.Event()
        self.call_from_thread(self.query_one(SessionTabBar).set_tab_busy, sess.id, True)
        try:
            step_trees: list[str] = []
            ckpts = self.checkpoints if shutil.which("git") and self.checkpoints.is_safe_workspace() else None
            sess.agent.run_turn(
                sess.messages,
                cancel_event=sess.cancel_event,
                checkpoints=ckpts,
                step_trees=step_trees,
                turn_checkpoints=sess.turn_checkpoints,
            )
            if step_trees:
                turn_user_idx = max(
                    (i for i, m in enumerate(sess.messages) if m.get("role") == "user"),
                    default=1,
                )
                sess.turn_checkpoints.append(
                    {"user_idx": turn_user_idx, "tree_sha": step_trees[0], "steps": step_trees}
                )
            repair_orphaned_tool_calls(sess.messages)
            self.store.save(
                sess.id,
                sess.messages,
                sess.agent.config.model,
                checkpoints=sess.turn_checkpoints,
                turn_telemetry=sess.turn_telemetry,
                mode=sess.agent.config.mode,
            )
            self.call_from_thread(self._maybe_autotitle, sess)
        except Exception as e:
            repair_orphaned_tool_calls(sess.messages)
            self.call_from_thread(self._handle_agent_event, "error", {"error": str(e)}, sess.id)
        finally:
            sess.is_busy = False
            sess.cancel_event = None
            self.call_from_thread(self._stop_md_stream, sess.id)
            self.call_from_thread(self.query_one(SessionTabBar).set_tab_busy, sess.id, False)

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
    def _run_compact(self, sess: ActiveSession) -> None:
        sess.is_busy = True
        self.call_from_thread(self.query_one(SessionTabBar).set_tab_busy, sess.id, True)
        try:
            result = handle_command(
                "/compact",
                sess.id,
                sess.messages,
                sess.agent,
                self.store,
                checkpoints=self.checkpoints,
                turn_checkpoints=sess.turn_checkpoints,
            )
            if result.messages is not None:
                sess.messages = result.messages
            if result.checkpoints is not None:
                sess.turn_checkpoints = result.checkpoints
            if result.output:
                self.call_from_thread(self._append_note, result.output, sess.id)
        except Exception as e:
            self.call_from_thread(self._handle_agent_event, "error", {"error": str(e)}, sess.id)
        finally:
            sess.is_busy = False
            self.call_from_thread(self.query_one(SessionTabBar).set_tab_busy, sess.id, False)

    async def _start_md_stream(self, session_id: str | None = None) -> None:
        sid = session_id or self.active_session_id
        sess = self.sessions.get(sid) if sid else None
        if sess is None:
            return
        sess.active_tool_group = None
        scroll = self._active_scroll(sid)
        for ind in scroll.query("#thinking-indicator"):
            ind.remove()
        msg_widget = AssistantMessage("")
        await scroll.mount(msg_widget)
        md = msg_widget.query_one(Markdown)
        sess.md_stream = Markdown.get_stream(md)

    async def _write_md_delta(self, delta: str, session_id: str | None = None) -> None:
        sid = session_id or self.active_session_id
        sess = self.sessions.get(sid) if sid else None
        if sess is not None and sess.md_stream is not None:
            await sess.md_stream.write(delta)
            self._active_scroll(sid).scroll_end(animate=False)

    async def _stop_md_stream(self, session_id: str | None = None) -> None:
        sid = session_id or self.active_session_id
        sess = self.sessions.get(sid) if sid else None
        if sess is not None and sess.md_stream is not None:
            await sess.md_stream.stop()
            sess.md_stream = None

    def _on_agent_event(
        self,
        event_type: str,
        data: dict[str, Any],
        session_id: str | None = None,
    ) -> None:
        sid = session_id or self.active_session_id
        if event_type == "stream_start":
            self.call_from_thread(self._start_md_stream, sid)
            return
        if event_type == "text_delta":
            self.call_from_thread(self._write_md_delta, data["delta"], sid)
            return
        if event_type == "stream_end":
            self.call_from_thread(self._stop_md_stream, sid)
            return

        if threading.get_ident() == self._thread_id:
            self._handle_agent_event(event_type, data, sid)
        else:
            self.call_from_thread(self._handle_agent_event, event_type, data, sid)

    def _handle_agent_event(
        self,
        event_type: str,
        data: dict[str, Any],
        session_id: str | None = None,
    ) -> None:
        sid = session_id or self.active_session_id
        sess = self.sessions.get(sid) if sid else None
        if sess is None:
            return
        scroll = self._active_scroll(sid)

        if event_type == "thinking":
            existing = scroll.query("#thinking-indicator")
            if not existing:
                self._append_to_chat(ThinkingLoader(id="thinking-indicator"), session_id=sid)
            return

        for ind in scroll.query("#thinking-indicator"):
            ind.remove()

        if event_type == "tool_call":
            name = data.get("name", "")
            if name == "write_todos":
                return
            title = format_tool_title(name, data.get("arguments", {}))
            card = ToolCard(title=f"· {title}")
            if sess.active_tool_group is None:
                sess.active_tool_group = ToolGroup()
                self._append_to_chat(sess.active_tool_group, session_id=sid)
            group = sess.active_tool_group
            group.add_tool(card, pending=True)
            scroll.scroll_end(animate=False)
            tc_id = data.get("id")
            if tc_id:
                sess.tool_cards[tc_id] = (card, group)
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
            pair = sess.tool_cards.pop(tc_id, None) if tc_id else None
            if pair is not None:
                card, group = pair
                card.set_output(output)
                if card.title.startswith("· "):
                    card.title = "◇ " + card.title[2:] + dur_suffix
                if group is not None:
                    group.mark_tool_done()
            else:
                if sess.active_tool_group is None:
                    sess.active_tool_group = ToolGroup()
                    self._append_to_chat(sess.active_tool_group, session_id=sid)
                sess.active_tool_group.add_tool(
                    ToolCard(title=f"◇ {name}{dur_suffix}", output=output),
                    pending=False,
                )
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
            self._append_to_chat(Static(header + "\n".join(lines), classes="todo-card"), session_id=sid)
        elif event_type == "usage":
            u = data.get("usage")
            if u is not None:
                sess.prompt_tokens = int(getattr(u, "prompt_tokens", 0) or 0)
                if sid == self.active_session_id:
                    self._update_footer_right(sess)
        elif event_type == "assistant":
            sess.active_tool_group = None
            if data.get("streamed") is True:
                return
            content = data.get("content", "")
            self._append_to_chat(AssistantMessage(content, sess.agent.config.model), session_id=sid)
        elif event_type == "compacted":
            sess.active_tool_group = None
            sess.prompt_tokens = 0
            if sid == self.active_session_id:
                self._update_footer_right(sess)
            before = data.get("before", 0)
            after = data.get("after", 0)
            self._append_note(f"Context compacted ({before} -> {after} messages)", session_id=sid)
        elif event_type == "subagent_start":
            self._append_note("  ↳ [sub-agent] started", session_id=sid)
        elif event_type == "subagent_tool":
            title = format_tool_title(data.get("name", ""), data.get("arguments", {}))
            self._append_note(f"  ↳ [sub-agent] {title}", session_id=sid)
        elif event_type == "subagent_done":
            self._append_note("  ↳ [sub-agent] finished", session_id=sid)
        elif event_type == "turn_telemetry":
            sess.active_tool_group = None
            tel = data["telemetry"]
            entry = asdict(tel)
            entry["turn_idx"] = sum(1 for m in sess.messages[1:] if m.get("role") == "user")
            sess.turn_telemetry.append(entry)
            sess.prompt_tokens = tel.final_prompt_tokens
            if sid == self.active_session_id:
                self._update_footer_right(sess)
            scroll.mount(Static(f"[dim]{sess.agent.config.model}[/dim]", classes="assistant-footer"))
            scroll.mount(TelemetryCard(data, classes="telemetry-card"))
            scroll.scroll_end(animate=False)
        elif event_type == "retry":
            self._append_note(
                f"[dim]Retrying ({data.get('reason', '')}, attempt {data.get('attempt', 1)}) in {data.get('delay_s', 0)}s...[/dim]",
                session_id=sid,
            )
        elif event_type == "mode_changed":
            if sid == self.active_session_id:
                self.query_one(PromptCard).set_model(
                    sess.agent.config.model,
                    sess.agent.config.thinking_variant,
                    str(data.get("mode") or sess.agent.config.mode),
                    sess.agent.config.provider,
                )
        elif event_type == "error":
            self._append_note(f"[red]Error: {data.get('error', '')}[/red]", session_id=sid)

    def on_unmount(self) -> None:
        self._closing = True
        for s in self.sessions.values():
            if s.cancel_event is not None:
                s.cancel_event.set()
            s.agent.close()
