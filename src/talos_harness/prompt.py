from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings

from talos_harness.commands import COMMANDS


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
        talos_dir = Path.home() / ".talos"
        talos_dir.mkdir(parents=True, exist_ok=True)
        path = history_path or (talos_dir / "history")

        kb = KeyBindings()

        @kb.add("enter")
        def _(event) -> None:
            event.current_buffer.validate_and_handle()

        @kb.add("escape", "enter")
        def _(event) -> None:
            event.current_buffer.insert_text("\n")

        self.session = PromptSession(
            history=FileHistory(str(path)),
            completer=SlashCompleter(),
            key_bindings=kb,
            complete_while_typing=True,
        )

    def read_line(self) -> str:
        return self.session.prompt("You> ")
