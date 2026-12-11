import copy
import threading
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from textual import work
from textual.app import SystemCommand
from textual.screen import Screen
from textual.widgets import OptionList, Static, TextArea

from talos_harness.commands import handle_command
from talos_harness.logs import get_logger
from talos_harness.providers import get_model_variants, invalidate_model_cache
from talos_harness.session import SessionStore, _is_synthetic_image_msg, new_session_id
from talos_harness.tui.modals import (
    ApprovalModal,
    CommandPaletteModal,
    ConnectKeyModal,
    MessageActionsModal,
    ModelSelectModal,
    PlanApprovalModal,
    ProviderSelectModal,
    SessionsModal,
    VariantSelectModal,
)
from talos_harness.tui.session_view import repair_orphaned_tool_calls
from talos_harness.tui.tabs import SessionTabBar
from talos_harness.tui.widgets import (
    AtFilePopup,
    MessageClicked,
    PromptCard,
    PromptInput,
    QuickActionsBox,
    SlashPopup,
    UserMessage,
)

if TYPE_CHECKING:
    from talos_harness.checkpoints import CheckpointManager
    from talos_harness.config import AgentConfig
    from talos_harness.session import SessionStore
    from talos_harness.tui.app import ActiveSession

_log = get_logger("tui.actions")


class TalosActionsMixin:
    """User actions, slash-command dispatch, modal flows, and approval bridge for TalosApp."""

    if TYPE_CHECKING:
        active_session_id: str | None
        sessions: dict[str, ActiveSession]
        config: AgentConfig
        store: SessionStore
        checkpoints: CheckpointManager
        _thread_id: int
        _closing: bool

        def query_one(self, *args: Any, **kwargs: Any) -> Any: ...
        def push_screen(self, *args: Any, **kwargs: Any) -> Any: ...
        def notify(self, *args: Any, **kwargs: Any) -> Any: ...
        def exit(self, *args: Any, **kwargs: Any) -> Any: ...
        def call_from_thread(self, *args: Any, **kwargs: Any) -> Any: ...
        def call_later(self, *args: Any, **kwargs: Any) -> Any: ...
        def copy_to_clipboard(self, text: str) -> None: ...
        def switch_to_session(self, session_id: str) -> None: ...
        def create_session_tab(
            self,
            session_id: str | None = None,
            title: str = "New Session",
            messages: list[dict[str, Any]] | None = None,
            turn_checkpoints: list[dict[str, Any]] | None = None,
            turn_telemetry: list[dict[str, Any]] | None = None,
            mode: str | None = None,
        ) -> str: ...
        def _active_session(self) -> ActiveSession: ...
        def _active_scroll(self, session_id: str | None = None) -> Any: ...
        def _rekey_session(self, sess: ActiveSession, new_id: str, new_title: str | None = None) -> None: ...
        def _enter_chat_mode(self, session_id: str | None = None) -> None: ...
        def _exit_chat_mode(self) -> None: ...
        def _render_loaded_session(self, session_id: str | None = None, model: str | None = None) -> None: ...
        def _append_to_chat(self, widget: Any, session_id: str | None = None) -> None: ...
        def _append_note(self, text: str, session_id: str | None = None) -> None: ...
        def _run_agent_turn(self, sess: ActiveSession) -> Any: ...
        def _run_compact(self, sess: ActiveSession) -> Any: ...
        def _handle_agent_event(self, event_type: str, data: dict[str, Any], session_id: str | None = None) -> None: ...

    def get_system_commands(self, screen: Screen):
        yield from super().get_system_commands(screen)  # type: ignore[misc]
        yield SystemCommand("New session (/new)", "Start a fresh session", lambda: self.action_run_slash("/new"))
        yield SystemCommand("List sessions (/sessions)", "Show saved sessions", lambda: self.action_run_slash("/sessions"))
        yield SystemCommand("Compact context (/compact)", "Summarize older history", lambda: self.action_run_slash("/compact"))
        yield SystemCommand("Rewind turn (/rewind)", "Undo the last user turn", lambda: self.action_run_slash("/rewind"))
        yield SystemCommand("Show diff (/diff)", "Show file changes since session start", lambda: self.action_run_slash("/diff"))
        yield SystemCommand("Show TODOs (/todos)", "Display current TODO list", lambda: self.action_run_slash("/todos"))
        yield SystemCommand("Select model (/models)", "Switch active model", self.action_select_model)
        yield SystemCommand("Connect provider (/connect)", "Add a provider API key", self.action_open_connect_provider)

    def on_quick_actions_box_triggered(self, event: QuickActionsBox.Triggered) -> None:
        if not event.prompt:
            self.query_one("#prompt-input", PromptInput).focus()
            return
        if not self.config.api_key:
            self.call_later(lambda: self.action_open_connect_provider(reopen_models=True))
            return
        self._handle_user_submission(event.prompt)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "prompt-input":
            return
        val = event.text_area.text
        self.query_one("#slash-popup", SlashPopup).filter_commands(val)
        before = (
            event.text_area.text_before_cursor()
            if isinstance(event.text_area, PromptInput)
            else val
        )
        self.query_one("#at-file-popup", AtFilePopup).filter_files(before)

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

    def on_prompt_input_toggle_mode_requested(self, event: PromptInput.ToggleModeRequested) -> None:
        self.action_toggle_mode()

    def action_toggle_mode(self) -> None:
        if not self.active_session_id or self.active_session_id not in self.sessions:
            return
        sess = self.sessions[self.active_session_id]
        if sess.is_busy:
            self.notify("Cannot switch mode while turn is running.", severity="warning")
            return
        next_mode = "plan" if sess.agent.config.mode == "build" else "build"
        sess.agent.set_mode(next_mode)
        self.query_one(PromptCard).set_model(
            sess.agent.config.model,
            sess.agent.config.thinking_variant,
            next_mode,
            sess.agent.config.provider,
        )

    def on_message_clicked(self, event: MessageClicked) -> None:
        sess = self._active_session()
        scroll = self._active_scroll(sess.id)
        turn_num = 0
        total_turns = 0
        for child in scroll.children:
            if isinstance(child, UserMessage):
                total_turns += 1
            if child is event.widget:
                turn_num = total_turns

        def _on_action(action: str | None) -> None:
            if action:
                self._execute_message_action(action, event.widget, event.text, turn_num, total_turns)

        self.push_screen(MessageActionsModal(), _on_action)

    def _execute_message_action(
        self,
        action: str,
        widget: Any,
        text: str,
        turn_num: int,
        total_turns: int,
    ) -> None:
        sess = self._active_session()
        scroll = self._active_scroll(sess.id)
        if action == "jump":
            scroll.scroll_to_widget(widget, top=True, animate=True)
            return
        if action == "copy":
            self.copy_to_clipboard(text)
            self.notify("Copied message to clipboard")
            return

        real_user_idxs = [
            i for i, m in enumerate(sess.messages)
            if m.get("role") == "user" and not _is_synthetic_image_msg(m)
        ]
        if turn_num <= 0 or turn_num > len(real_user_idxs):
            return
        user_msg_idx = real_user_idxs[turn_num - 1]

        if action == "revert":
            if sess.is_busy:
                self.notify("Cannot revert while a turn is running.", severity="warning")
                return
            steps = max(1, total_turns - turn_num + 1)
            reverted_prompt = sess.messages[user_msg_idx].get("content", "")
            result = handle_command(
                f"/rewind {steps}",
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
            if "aborted" in result.output.lower():
                self.notify(result.output, severity="error")
                return
            if len(sess.messages) <= 1:
                self._active_scroll(sess.id).remove_children()
                self._exit_chat_mode()
            else:
                self._render_loaded_session(session_id=sess.id, model=sess.agent.config.model)
            if isinstance(reverted_prompt, str) and reverted_prompt:
                inp = self.query_one("#prompt-input", PromptInput)
                inp.text = reverted_prompt
                inp.focus()
            if result.output:
                self._append_note(result.output, session_id=sess.id)
            return

        if action == "fork":
            if isinstance(widget, UserMessage):
                cut_end = user_msg_idx + 1
            else:
                cut_end = real_user_idxs[turn_num] if turn_num < len(real_user_idxs) else len(sess.messages)
            forked_msgs = copy.deepcopy(sess.messages[:cut_end])
            repair_orphaned_tool_calls(forked_msgs)
            forked_ckpts = [
                copy.deepcopy(c)
                for c in sess.turn_checkpoints
                if c.get("user_idx", 0) < len(forked_msgs)
            ]
            fork_id = new_session_id()
            base_title = sess.title if sess.title != "New Session" else "Fork"
            fork_title = f"{base_title} (fork)"[:24]
            self.store.save(
                fork_id,
                forked_msgs,
                sess.agent.config.model,
                checkpoints=forked_ckpts,
                mode=sess.agent.config.mode,
            )
            self.create_session_tab(
                session_id=fork_id,
                title=fork_title,
                messages=forked_msgs,
                turn_checkpoints=forked_ckpts,
                mode=sess.agent.config.mode,
            )
            self._render_loaded_session(session_id=fork_id, model=sess.agent.config.model)
            self.notify(f"Forked session {fork_id}")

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
        sess = self.sessions.get(self.active_session_id)
        if sess is None or not sess.is_busy:
            return
        if sess.cancel_event is not None:
            sess.cancel_event.set()
        scroll = self._active_scroll(sess.id)
        for ind in scroll.query("#thinking-indicator"):
            ind.remove()
        self._append_note("[dim]Interrupting...[/dim]", session_id=sess.id)

    def action_select_model(self) -> None:
        def _on_selected(choice: tuple[str, str] | None) -> None:
            if not choice:
                return
            p_id, m_id = choice
            variant = ""
            try:
                for s in self.sessions.values():
                    s.agent.switch_model(p_id, m_id)
                if self.active_session_id and self.active_session_id in self.sessions:
                    active_cfg = self.sessions[self.active_session_id].agent.config
                    variant = active_cfg.thinking_variant
                    self.config = dc_replace(active_cfg, default_headers=dict(active_cfg.default_headers))
            except ValueError as e:
                self.notify(str(e), severity="error")
                return
            self.query_one(PromptCard).set_model(m_id, variant, provider=p_id)
            self.notify(f"Switched model to {m_id}")

        self.push_screen(ModelSelectModal(), _on_selected)

    def action_select_variant(self) -> None:
        sess = self._active_session() if self.active_session_id in self.sessions else None
        cfg = sess.agent.config if sess is not None else self.config
        variants = get_model_variants(cfg.provider, cfg.model)
        if not variants:
            self.notify(
                "The current model does not support any variants.",
                title="No variants available",
            )
            return

        def _on_variant(choice: str | None) -> None:
            if choice is None:
                return
            for s in self.sessions.values():
                s.agent.config.thinking_variant = choice
            self.config.thinking_variant = choice
            self.query_one(PromptCard).set_model(cfg.model, choice, provider=cfg.provider)
            self.notify(f"Variant set to {choice or 'Default'}")

        self.push_screen(VariantSelectModal(variants, current=cfg.thinking_variant), _on_variant)

    def action_open_sessions(self) -> None:
        sess = self._active_session()

        def _on_renamed(sid: str, new_title: str) -> None:
            if sid in self.sessions:
                self.sessions[sid].title = new_title
                self.query_one(SessionTabBar).update_title(sid, new_title)

        def _on_selected(choice: tuple[str, str] | None) -> None:
            if not choice:
                return
            sid, sdir = choice
            if sid in self.sessions:
                self.switch_to_session(sid)
                return
            if sess.is_busy:
                self.notify("Current tab is busy. Press Esc to interrupt or switch tabs.", severity="warning")
                return
            try:
                data = SessionStore(Path(sdir)).load(sid)
            except (FileNotFoundError, OSError) as e:
                self.notify(f"Failed to load session {sid}: {e}", severity="error")
                return
            sess.messages = data["messages"]
            sess.turn_checkpoints = data.get("checkpoints", [])
            sess.turn_telemetry = data.get("turn_telemetry", [])
            title = str(data.get("title") or "").strip()
            if not title:
                user_msgs = [m for m in sess.messages if m.get("role") == "user"]
                title = "Resumed"
                if user_msgs:
                    words = str(user_msgs[0].get("content", "")).strip().split()
                    if words:
                        title = " ".join(words[:3]).capitalize()
            sess.title = title
            saved_mode = str(data.get("mode") or "build")
            if saved_mode in ("build", "plan"):
                sess.agent.set_mode(saved_mode)
            self._rekey_session(sess, sid, new_title=title)
            self._render_loaded_session(
                session_id=sess.id,
                model=str(data.get("model") or sess.agent.config.model),
            )
            self._append_note(f"[dim]Resumed session {sid}.[/dim]", session_id=sess.id)

        self.push_screen(
            SessionsModal(
                self.store,
                self.config.workspace_dir.name,
                current_session_id=sess.id,
                on_renamed=_on_renamed,
            ),
            _on_selected,
        )

    def action_open_connect_provider(self, reopen_models: bool = False) -> None:
        def _on_provider(provider_id: str | None) -> None:
            if not provider_id:
                if reopen_models:
                    self.action_select_model()
                return

            def _on_key(saved: bool | None) -> None:
                if saved:
                    invalidate_model_cache()
                    for s in self.sessions.values():
                        s.agent.credential_pool.reload(provider_id)
                    self.notify(f"Connected {provider_id}")
                if reopen_models or saved:
                    self.action_select_model()

            self.push_screen(ConnectKeyModal(provider_id), _on_key)

        self.push_screen(ProviderSelectModal(), _on_provider)

    def _handle_user_submission(self, text: str) -> None:
        if text.strip() == "/models":
            self.action_select_model()
            return
        if text.strip() in ("/thinking", "/variant"):
            self.action_select_variant()
            return
        if text.strip() == "/sessions":
            self.action_open_sessions()
            return
        if text.strip() == "/connect":
            self.action_open_connect_provider()
            return

        sess = self._active_session()
        if sess.is_busy:
            self.notify("Current tab is busy. Press Esc to interrupt or switch tabs.", severity="warning")
            return

        stripped = text.strip()
        if stripped.startswith("/plan ") and len(stripped) > 6:
            sess.agent.set_mode("plan")
            text = stripped[6:].strip()

        if text.strip() == "/compact":
            self._enter_chat_mode(sess.id)
            self._run_compact(sess)
            return

        if text.startswith("/"):
            cmd_name = text.strip().split()[0]
            if cmd_name in ("/install-skill", "/diff"):
                self._enter_chat_mode(sess.id)
                self._run_command_async(sess, text)
                return

            result = handle_command(
                text,
                sess.id,
                sess.messages,
                sess.agent,
                self.store,
                checkpoints=self.checkpoints,
                turn_checkpoints=sess.turn_checkpoints,
            )
            if result.handled:
                if result.messages is not None:
                    sess.messages = result.messages
                if result.checkpoints is not None:
                    sess.turn_checkpoints = result.checkpoints
                if result.turn_telemetry is not None:
                    sess.turn_telemetry = result.turn_telemetry
                if result.should_exit:
                    self.exit()
                    return

                if cmd_name in ("/new", "/clear"):
                    sess.tool_cards.clear()
                    sess.active_tool_group = None
                    sess.turn_telemetry.clear()
                    sess.title = "New Session"
                    if result.session_id:
                        self._rekey_session(sess, result.session_id, new_title="New Session")
                    else:
                        self._active_scroll(sess.id).remove_children()
                    self._exit_chat_mode()
                    return
                if cmd_name == "/resume":
                    if result.session_id and result.session_id != sess.id:
                        user_msgs = [m for m in sess.messages if m.get("role") == "user"]
                        title = "Resumed"
                        if user_msgs:
                            words = str(user_msgs[0].get("content", "")).strip().split()
                            if words:
                                title = " ".join(words[:3]).capitalize()
                        sess.title = title
                        self._rekey_session(sess, result.session_id, new_title=title)
                    self._render_loaded_session(
                        session_id=sess.id,
                        model=sess.agent.config.model,
                    )
                elif cmd_name == "/rewind":
                    self._render_loaded_session(
                        session_id=sess.id,
                        model=sess.agent.config.model,
                    )
                else:
                    self._enter_chat_mode(sess.id)

                if result.output:
                    self._append_note(result.output, session_id=sess.id)
                return

        self._enter_chat_mode(sess.id)
        sess.active_tool_group = None
        self._append_to_chat(UserMessage(text), session_id=sess.id)
        sess.messages.append({"role": "user", "content": text})
        self._run_agent_turn(sess)

    @work(thread=True)
    def _run_command_async(self, sess: "ActiveSession", text: str) -> None:
        if sess.is_busy:
            return
        sess.is_busy = True
        self.call_from_thread(self.query_one(SessionTabBar).set_tab_busy, sess.id, True)
        cmd_name = text.strip().split()[0]
        try:
            result = handle_command(
                text,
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
            if cmd_name == "/install-skill":
                count = len(sess.agent.skill_manager.skills)
                label = "skill" if count == 1 else "skills"
                self.call_from_thread(
                    lambda: self.query_one("#footer-left", Static).update(
                        f"[green]●[/green] {count} {label}"
                    )
                )
            if result.output:
                self.call_from_thread(self._append_note, result.output, sess.id)
        except Exception as e:
            self.call_from_thread(self._handle_agent_event, "error", {"error": str(e)}, sess.id)
        finally:
            sess.is_busy = False
            self.call_from_thread(self.query_one(SessionTabBar).set_tab_busy, sess.id, False)

    def _approval_bridge(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        if threading.get_ident() == self._thread_id or self._closing:
            return "no"
        done = threading.Event()
        result = ["no"]

        def _on_dismiss(choice: str | None) -> None:
            result[0] = choice or "no"
            done.set()

        modal = ApprovalModal(tool_name, args, reason)
        self.call_from_thread(
            self.push_screen,
            modal,
            _on_dismiss,
        )
        while not done.wait(timeout=0.2):
            if self._closing or any(
                s.cancel_event is not None and s.cancel_event.is_set()
                for s in self.sessions.values()
            ):
                if not self._closing:
                    try:
                        self.call_from_thread(modal.dismiss, "no")
                    except Exception as e:
                        _log.debug("Dismissing cancelled approval modal: %s", e)
                return "no"
        return result[0]

    def _plan_approval_bridge(self, title: str, plan: str, plan_path: Path) -> tuple[str, str]:
        if threading.get_ident() == self._thread_id or self._closing:
            return ("keep_planning", "")
        done = threading.Event()
        result: list[tuple[str, str]] = [("keep_planning", "")]

        def _on_dismiss(choice: tuple[str, str] | None) -> None:
            if choice is not None:
                result[0] = choice
            done.set()

        modal = PlanApprovalModal(title, plan, plan_path)
        self.call_from_thread(self.push_screen, modal, _on_dismiss)
        while not done.wait(timeout=0.2):
            if self._closing or any(
                s.cancel_event is not None and s.cancel_event.is_set()
                for s in self.sessions.values()
            ):
                if not self._closing:
                    try:
                        self.call_from_thread(modal.dismiss, ("keep_planning", ""))
                    except Exception as e:
                        _log.debug("Dismissing cancelled plan modal: %s", e)
                return ("keep_planning", "")
        return result[0]
