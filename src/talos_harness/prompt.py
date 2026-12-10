from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings

from talos_harness.commands import COMMANDS


class _RedactingFileHistory(FileHistory):
    def append_string(self, string: str) -> None:
        if string.lstrip().startswith("/connect"):
            return
        super().append_string(string)


class SlashCompleter(Completer):
    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/") or " " in text:
            return

        for cmd, desc in COMMANDS.items():
            if cmd.startswith(text):
                yield Completion(cmd, start_position=-len(text), display_meta=desc)


class InputPrompt:
    def __init__(self, history_path: Path | None = None) -> None:
        self._history_path = history_path or (Path.home() / ".talos" / "history")
        self.session: PromptSession | None = None

    def read_line(self) -> str:
        if self.session is None:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            kb = KeyBindings()

            @kb.add("enter")
            def _(event) -> None:
                event.current_buffer.validate_and_handle()

            @kb.add("escape", "enter")
            def _(event) -> None:
                event.current_buffer.insert_text("\n")

            self.session = PromptSession(
                history=_RedactingFileHistory(str(self._history_path)),
                completer=SlashCompleter(),
                key_bindings=kb,
                complete_while_typing=True,
            )
        return self.session.prompt("You> ")
