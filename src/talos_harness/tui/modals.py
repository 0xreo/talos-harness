from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static


class ApprovalModal(ModalScreen[str]):
    BINDINGS = [
        ("y", "choose('yes')", "Allow once"),
        ("a", "choose('always')", "Always allow"),
        ("n", "choose('no')", "Deny"),
        ("escape", "choose('no')", "Deny"),
    ]

    def __init__(self, tool_name: str, args: dict[str, Any], reason: str) -> None:
        super().__init__()
        self.tool_name = tool_name
        self.args = args
        self.reason = reason

    def compose(self) -> ComposeResult:
        args_str = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        with Vertical(id="approval-dialog"):
            yield Static("Permission Required", id="approval-title")
            yield Static(f"[bold]{self.tool_name}[/bold]({args_str})", id="approval-body")
            yield Static(self.reason, id="approval-reason")
            with Horizontal(id="approval-buttons"):
                yield Button("Y Allow once", id="yes", variant="primary")
                yield Button("A Always allow", id="always", variant="default")
                yield Button("N Deny", id="no", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id or "no")

    def action_choose(self, choice: str) -> None:
        self.dismiss(choice)
