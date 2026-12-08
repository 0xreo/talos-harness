import shutil
import threading
from pathlib import Path
from typing import Any

from textual import work
from textual.app import App, ComposeResult, SystemCommand
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Markdown, OptionList, Static, TextArea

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


class TalosApp(App):
    TITLE = "Talos"
    CSS_PATH = "styles.tcss"
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        ("ctrl+p", "open_commands", "Commands"),
        ("ctrl+l", "run_slash('/clear')", "Clear chat"),
        ("ctrl+m", "select_model", "Select model"),
        ("ctrl+q", "quit", "Quit"),
        ("escape", "interrupt_turn", "Interrupt"),
    ]

    def __init__(self, config: AgentConfig, resume_id: str | None = None) -> None:
        super().__init__()
        self.config = config
        self.resume_id = resume_id
        self.store = SessionStore(config.workspace_dir / ".talos" / "sessions")
        self.checkpoints = CheckpointManager(config.workspace_dir)
        self.turn_checkpoints: list[dict[str, Any]] = []
        self.agent = Agent(
            config,
            on_event=self._on_agent_event,
            approval_handler=self._approval_bridge,
        )
        self.session_id = new_session_id()
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.agent.system_prompt}
        ]
        self._tool_cards: dict[str, ToolCard] = {}
        self._md_stream = None

    def compose(self) -> ComposeResult:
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
            chat_scroll = VerticalScroll(id="chat-scroll")
            chat_scroll.border_title = "CONVERSATION STREAM"
            yield chat_scroll

            with Vertical(id="prompt-wrap"):
                yield SlashPopup(id="slash-popup")
                yield PromptCard(self.config.model, id="prompt-card")

        yield Static(
            "[bold #e4e4e7][Ctrl+P][/bold #e4e4e7] Commands   "
            "[bold #e4e4e7][Ctrl+M][/bold #e4e4e7] Models   "
            "[bold #e4e4e7][Ctrl+L][/bold #e4e4e7] Clear   "
            "[bold #e4e4e7][Ctrl+Q][/bold #e4e4e7] Quit",
            id="footer-bar",
        )

    def on_mount(self) -> None:
        self.query_one("#prompt-input", PromptInput).focus()
        self._warm_model_cache()
        if self.resume_id:
            try:
                data = self.store.load(self.resume_id)
                self.session_id = data["id"]
                self.messages = data["messages"]
                self.turn_checkpoints = data.get("checkpoints", [])
                self._render_loaded_session()
            except FileNotFoundError:
                self._enter_chat_mode()
                self._append_note(f"Session not found: {self.resume_id}")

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

    def _enter_chat_mode(self) -> None:
        if not self.screen.has_class("in-chat"):
            self.screen.add_class("in-chat")
            self.query_one(TopBar).refresh_info(in_chat=True)

    def _exit_chat_mode(self) -> None:
        if self.screen.has_class("in-chat"):
            self.screen.remove_class("in-chat")
            self.query_one(TopBar).refresh_info(in_chat=False)
            self.query_one(QuickActionsBox).refresh_actions()

    def _append_to_chat(self, widget) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        scroll.mount(widget)
        scroll.scroll_end(animate=False)

    def _append_note(self, text: str) -> None:
        self._append_to_chat(Static(text, classes="system-note"))

    def _render_loaded_session(self) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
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
        scroll = self.query_one("#chat-scroll", VerticalScroll)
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

        if text.startswith("/"):
            result = handle_command(
                text,
                self.session_id,
                self.messages,
                self.agent,
                self.store,
                checkpoints=self.checkpoints,
                turn_checkpoints=self.turn_checkpoints,
            )
            if result.handled:
                self.session_id = result.session_id
                if result.messages is not None:
                    self.messages = result.messages
                if result.checkpoints is not None:
                    self.turn_checkpoints = result.checkpoints
                if result.should_exit:
                    self.exit()
                    return

                cmd_name = text.strip().split()[0]
                if cmd_name in ("/new", "/clear"):
                    self._tool_cards.clear()
                    self.query_one("#chat-scroll", VerticalScroll).remove_children()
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
        self.messages.append({"role": "user", "content": text})
        self._run_agent_turn()

    @work(thread=True)
    def _warm_model_cache(self) -> None:
        discover_all_connected_models()

    @work(thread=True, exclusive=True, group="agent_turn")
    def _run_agent_turn(self) -> None:
        try:
            if shutil.which("git") and self.checkpoints.is_safe_workspace():
                sha = self.checkpoints.snapshot()
                if sha:
                    self.turn_checkpoints.append({"tree_sha": sha})
            self.agent.run_turn(self.messages)
            self.store.save(
                self.session_id,
                self.messages,
                self.config.model,
                checkpoints=self.turn_checkpoints,
            )
        except Exception as e:
            self.call_from_thread(self._handle_agent_event, "error", {"error": str(e)})
        finally:
            self.call_from_thread(self._stop_md_stream)

    @work(thread=True, exclusive=True)
    def _run_compact(self) -> None:
        try:
            result = handle_command(
                "/compact",
                self.session_id,
                self.messages,
                self.agent,
                self.store,
                checkpoints=self.checkpoints,
                turn_checkpoints=self.turn_checkpoints,
            )
            if result.messages is not None:
                self.messages = result.messages
            if result.output:
                self.call_from_thread(self._append_note, result.output)
        except Exception as e:
            self.call_from_thread(self._handle_agent_event, "error", {"error": str(e)})

    async def _start_md_stream(self) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        for ind in scroll.query("#thinking-indicator"):
            ind.remove()
        await scroll.mount(Static(f"[dim]Talos · {self.config.model}[/dim]", classes="assistant-header"))
        md = Markdown("", classes="assistant-msg")
        await scroll.mount(md)
        self._md_stream = Markdown.get_stream(md)

    async def _write_md_delta(self, delta: str) -> None:
        if self._md_stream is not None:
            await self._md_stream.write(delta)
            self.query_one("#chat-scroll", VerticalScroll).scroll_end(animate=False)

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
        scroll = self.query_one("#chat-scroll", VerticalScroll)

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
                self._tool_cards[tc_id] = card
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
            card = self._tool_cards.pop(tc_id, None) if tc_id else None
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
