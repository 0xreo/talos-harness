from typing import Any

from textual import events, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from talos_harness.auth import is_provider_connected, save_credential
from talos_harness.providers import (
    PROVIDERS,
    ModelSpec,
    discover_all_connected_models,
    get_cached_models,
)


def _move_option_highlight(opt_list: OptionList, delta: int) -> None:
    count = opt_list.option_count
    if count == 0:
        return
    idx = opt_list.highlighted if opt_list.highlighted is not None else -1
    for _ in range(count):
        idx = (idx + delta) % count
        if not opt_list.get_option_at_index(idx).disabled:
            opt_list.highlighted = idx
            return


def _handle_filter_list_key(
    modal: ModalScreen[Any],
    event: events.Key,
    opt_list: OptionList,
    filter_id: str,
    on_pick: Any,
    on_move: Any = None,
) -> bool:
    if event.key == "down":
        _move_option_highlight(opt_list, 1)
        if on_move is not None:
            on_move(opt_list.highlighted)
        event.prevent_default()
        event.stop()
        return True
    if event.key == "up":
        _move_option_highlight(opt_list, -1)
        if on_move is not None:
            on_move(opt_list.highlighted)
        event.prevent_default()
        event.stop()
        return True
    if event.key == "enter" and modal.focused and modal.focused.id == filter_id:
        if opt_list.highlighted is not None:
            opt = opt_list.get_option_at_index(opt_list.highlighted)
            if not opt.disabled and opt.id:
                on_pick(str(opt.id))
                event.prevent_default()
                event.stop()
                return True
    return False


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


class ConnectKeyModal(ModalScreen[bool]):
    DEFAULT_CSS = """
    ConnectKeyModal {
        align: center middle;
        background: rgba(0, 0, 0, 0.7);
    }
    #connect-dialog {
        width: 60;
        height: auto;
        background: #111113;
        border: solid #27272a;
        padding: 1 2;
    }
    #connect-title {
        text-style: bold;
        color: #f4f4f5;
        margin-bottom: 1;
    }
    #api-input {
        background: #18181b;
        border: solid #3f3f46;
        margin-bottom: 1;
    }
    """

    BINDINGS = [("escape", "dismiss_false", "Cancel")]

    def __init__(self, provider_id: str) -> None:
        super().__init__()
        self.provider = PROVIDERS[provider_id]

    def compose(self) -> ComposeResult:
        with Vertical(id="connect-dialog"):
            yield Label(f"Connect {self.provider.name}", id="connect-title")
            yield Input(
                placeholder=f"Paste {self.provider.name} API key...",
                password=True,
                id="api-input",
            )
            with Horizontal():
                yield Button("Submit", variant="primary", id="submit-btn")
                yield Button("Cancel", id="cancel-btn")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "submit-btn":
            val = self.query_one("#api-input", Input).value.strip()
            if val:
                save_credential(self.provider.id, val)
                self.dismiss(True)
                return
        self.dismiss(False)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        val = event.value.strip()
        if val:
            save_credential(self.provider.id, val)
            self.dismiss(True)

    def action_dismiss_false(self) -> None:
        self.dismiss(False)


class ProviderSelectModal(ModalScreen[str | None]):
    DEFAULT_CSS = """
    ProviderSelectModal {
        align: center middle;
        background: rgba(0, 0, 0, 0.7);
    }
    #provider-box {
        width: 64;
        height: 18;
        background: #111113;
        border: solid #27272a;
        padding: 1;
    }
    #provider-list {
        background: transparent;
        height: 1fr;
    }
    """

    BINDINGS = [("escape", "dismiss_none", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(id="provider-box"):
            yield Label("[bold]Connect an integration[/bold]  [dim](esc)[/dim]")
            yield Input(placeholder="Search providers...", id="provider-filter")
            yield OptionList(id="provider-list")

    def on_mount(self) -> None:
        self._populate("")
        self.query_one("#provider-filter", Input).focus()

    def _populate(self, query: str) -> None:
        opt_list = self.query_one("#provider-list", OptionList)
        opt_list.clear_options()
        q = query.lower()
        for p in PROVIDERS.values():
            if q and q not in p.name.lower() and q not in p.id.lower():
                continue
            status = "[green]Connected[/green]" if is_provider_connected(p.id) else "[dim]Not connected[/dim]"
            opt_list.add_option(Option(f"{p.name:<28} {status}", id=p.id))
        if opt_list.option_count > 0:
            opt_list.highlighted = 0

    def on_key(self, event: events.Key) -> None:
        opt_list = self.query_one("#provider-list", OptionList)
        _handle_filter_list_key(self, event, opt_list, "provider-filter", self.dismiss)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "provider-filter":
            self._populate(event.value)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id:
            self.dismiss(str(event.option.id))

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class ModelSelectModal(ModalScreen[tuple[str, str] | None]):
    DEFAULT_CSS = """
    ModelSelectModal {
        align: center middle;
        background: rgba(0, 0, 0, 0.7);
    }
    #model-box {
        width: 76;
        height: 24;
        background: #111113;
        border: solid #27272a;
        padding: 1;
    }
    #model-list {
        background: transparent;
        height: 1fr;
    }
    #meta-footer {
        color: #71717a;
        height: 1;
        margin-top: 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+a", "connect", "Connect Provider", priority=True),
        Binding("escape", "dismiss_none", "Close"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.grouped_models: list[tuple[str, list[ModelSpec]]] = []
        self.all_models: dict[str, ModelSpec] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="model-box"):
            yield Label("[bold]Select Model[/bold]  [dim](ctrl+a to connect provider · esc to close)[/dim]")
            yield Input(placeholder="Search models...", id="filter-input")
            yield OptionList(id="model-list")
            yield Static("[dim]Loading live models...[/dim]", id="meta-footer")

    def on_mount(self) -> None:
        self.query_one("#filter-input", Input).focus()
        cached = get_cached_models()
        if cached is not None:
            self._apply_loaded_models(cached)
        else:
            self._load_models()

    @work(thread=True, exclusive=True)
    def _load_models(self) -> None:
        grouped = discover_all_connected_models(force=True)
        self.app.call_from_thread(self._apply_loaded_models, grouped)

    def _apply_loaded_models(self, grouped: list[tuple[str, list[ModelSpec]]]) -> None:
        self.grouped_models = grouped
        self.all_models = {
            f"{m.provider_id}:{m.id}": m
            for _, models in grouped
            for m in models
        }
        q = self.query_one("#filter-input", Input).value
        self._populate_list(q)

    def _populate_list(self, query: str = "") -> None:
        opt_list = self.query_one("#model-list", OptionList)
        opt_list.clear_options()
        footer = self.query_one("#meta-footer", Static)
        q = query.lower().strip()

        if not self.grouped_models:
            opt_list.add_option(
                Option("[dim]No connected providers found. Press ctrl+a to connect one.[/dim]", disabled=True)
            )
            footer.update("[dim]ctrl+a to connect a provider[/dim]")
            return

        first_selectable: int | None = None
        for provider_name, models in self.grouped_models:
            matched = [
                m for m in models
                if not q or q in m.name.lower() or q in m.id.lower() or q in provider_name.lower()
            ]
            if not matched:
                continue

            opt_list.add_option(
                Option(f"[bold #5b8af5]── {provider_name} ({len(matched)})[/bold #5b8af5]", disabled=True)
            )
            for m in matched:
                idx = opt_list.option_count
                if first_selectable is None:
                    first_selectable = idx
                meta_parts = []
                if m.context_window:
                    meta_parts.append(m.context_window)
                if m.is_free:
                    meta_parts.append("[green]Free[/green]")
                meta_str = " · ".join(meta_parts)
                opt_list.add_option(
                    Option(f"  {m.name:<38} [dim]{meta_str}[/dim]", id=f"{m.provider_id}:{m.id}")
                )

        if first_selectable is not None:
            opt_list.highlighted = first_selectable
            self._update_footer_for_index(first_selectable)
        else:
            opt_list.add_option(Option("[dim]No matching models[/dim]", disabled=True))
            footer.update("")

    def _format_model_meta(self, option_id: str) -> str:
        spec = self.all_models.get(option_id)
        if not spec:
            return ""
        parts = [spec.id]
        if spec.context_window:
            parts.append(spec.context_window)
        if spec.capabilities:
            parts.append(", ".join(spec.capabilities))
        return f"[dim]{' · '.join(parts)}[/dim]"

    def _update_footer_for_index(self, index: int | None) -> None:
        if index is None:
            return
        opt = self.query_one("#model-list", OptionList).get_option_at_index(index)
        if opt.id:
            if text := self._format_model_meta(str(opt.id)):
                self.query_one("#meta-footer", Static).update(text)

    def on_key(self, event: events.Key) -> None:
        if event.key == "ctrl+a":
            event.prevent_default()
            event.stop()
            self.action_connect()
            return
        opt_list = self.query_one("#model-list", OptionList)
        _handle_filter_list_key(
            self,
            event,
            opt_list,
            "filter-input",
            lambda oid: self.dismiss(tuple(oid.split(":", 1))),  # type: ignore[arg-type]
            on_move=self._update_footer_for_index,
        )

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter-input":
            self._populate_list(event.value)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id:
            if text := self._format_model_meta(str(event.option.id)):
                self.query_one("#meta-footer", Static).update(text)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id:
            p_id, m_id = str(event.option.id).split(":", 1)
            self.dismiss((p_id, m_id))

    def action_connect(self) -> None:
        app = self.app
        self.dismiss(None)
        opener = getattr(app, "action_open_connect_provider", None)
        if callable(opener):
            app.call_later(opener, reopen_models=True)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


PALETTE_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    (
        "Session",
        [
            ("New session", "/new", "/new"),
            ("List sessions", "/sessions", "/sessions"),
            ("Compact context", "/compact", "/compact"),
            ("Rewind turn", "/rewind", "/rewind"),
            ("Clear chat", "ctrl+l", "/clear"),
        ],
    ),
    (
        "Models & Providers",
        [
            ("Switch model", "ctrl+m", "/models"),
            ("Switch thinking variant", "/thinking", "/thinking"),
            ("Connect provider", "/connect", "/connect"),
        ],
    ),
    (
        "Workspace",
        [
            ("Show diff", "/diff", "/diff"),
            ("Show TODOs", "/todos", "/todos"),
            ("Help", "/help", "/help"),
            ("Quit", "ctrl+q", "/exit"),
        ],
    ),
]


class CommandPaletteModal(ModalScreen[str | None]):
    DEFAULT_CSS = """
    CommandPaletteModal {
        align: center middle;
        background: rgba(0, 0, 0, 0.7);
    }
    #palette-box {
        width: 72;
        height: 22;
        background: #111113;
        border: solid #27272a;
        padding: 1 2;
    }
    #palette-header {
        height: 1;
        margin-bottom: 1;
    }
    #palette-title {
        width: 1fr;
        text-style: bold;
        color: #f4f4f5;
    }
    #palette-esc {
        width: auto;
        color: #71717a;
    }
    #palette-filter {
        background: transparent;
        border: none;
        padding: 0;
        margin-bottom: 1;
        color: #f4f4f5;
    }
    #palette-filter:focus {
        border: none;
    }
    #palette-list {
        background: transparent;
        border: none;
        height: 1fr;
        padding: 0;
    }
    #palette-list > .option-list--option-highlighted {
        background: #263448;
        color: #ffffff;
    }
    """

    BINDINGS = [("escape", "dismiss_none", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(id="palette-box"):
            with Horizontal(id="palette-header"):
                yield Static("Commands", id="palette-title")
                yield Static("esc", id="palette-esc")
            yield Input(placeholder="Search commands", id="palette-filter")
            yield OptionList(id="palette-list")

    def on_mount(self) -> None:
        self._populate("")
        self.query_one("#palette-filter", Input).focus()

    def _populate(self, query: str) -> None:
        opt_list = self.query_one("#palette-list", OptionList)
        opt_list.clear_options()
        q = query.lower().strip()
        first_selectable: int | None = None

        for group_name, items in PALETTE_GROUPS:
            matched = [
                (label, hint, action)
                for label, hint, action in items
                if not q or q in label.lower() or q in hint.lower() or q in group_name.lower()
            ]
            if not matched:
                continue

            opt_list.add_option(Option(f"[bold #71717a]{group_name}[/bold #71717a]", disabled=True))
            for label, hint, action in matched:
                idx = opt_list.option_count
                if first_selectable is None:
                    first_selectable = idx
                opt_list.add_option(Option(f"  {label:<44} [dim]{hint:>14}[/dim]", id=action))

        if first_selectable is not None:
            opt_list.highlighted = first_selectable
        else:
            opt_list.add_option(Option("[dim]No matching commands[/dim]", disabled=True))

    def on_key(self, event: events.Key) -> None:
        opt_list = self.query_one("#palette-list", OptionList)
        _handle_filter_list_key(self, event, opt_list, "palette-filter", self.dismiss)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "palette-filter":
            self._populate(event.value)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id:
            self.dismiss(str(event.option.id))

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


MESSAGE_ACTIONS: list[tuple[str, str, str]] = [
    ("jump", "Jump to", "view message in session"),
    ("revert", "Revert", "undo messages and file changes"),
    ("copy", "Copy", "message text to clipboard"),
    ("fork", "Fork", "create a new session"),
]


class MessageActionsModal(ModalScreen[str | None]):
    DEFAULT_CSS = """
    MessageActionsModal {
        align: center middle;
        background: rgba(0, 0, 0, 0.7);
    }
    #msg-action-box {
        width: 66;
        height: auto;
        max-height: 14;
        background: #111113;
        border: solid #27272a;
        padding: 1 2;
    }
    #msg-action-header {
        height: 1;
        margin-bottom: 1;
    }
    #msg-action-filter {
        width: 1fr;
        background: transparent;
        border: none;
        padding: 0;
        color: #f4f4f5;
    }
    #msg-action-filter:focus {
        border: none;
    }
    #msg-action-esc {
        width: auto;
        color: #71717a;
        padding-left: 2;
    }
    #msg-action-list {
        background: transparent;
        border: none;
        height: auto;
        max-height: 8;
        padding: 0;
    }
    #msg-action-list > .option-list--option-highlighted {
        background: #263448;
        color: #ffffff;
    }
    """

    BINDINGS = [("escape", "dismiss_none", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(id="msg-action-box"):
            with Horizontal(id="msg-action-header"):
                yield Input(placeholder="Search actions", id="msg-action-filter")
                yield Static("esc", id="msg-action-esc")
            yield OptionList(id="msg-action-list")

    def on_mount(self) -> None:
        self._populate("")
        self.query_one("#msg-action-filter", Input).focus()

    def _populate(self, query: str) -> None:
        opt_list = self.query_one("#msg-action-list", OptionList)
        opt_list.clear_options()
        q = query.lower().strip()
        first_idx: int | None = None
        for action_id, label, desc in MESSAGE_ACTIONS:
            if q and q not in label.lower() and q not in desc.lower():
                continue
            if first_idx is None:
                first_idx = opt_list.option_count
            opt_list.add_option(Option(f"  [bold]{label}[/bold] [dim]{desc}[/dim]", id=action_id))
        if first_idx is not None:
            opt_list.highlighted = first_idx
        else:
            opt_list.add_option(Option("  [dim]No matching actions[/dim]", disabled=True))

    def on_key(self, event: events.Key) -> None:
        opt_list = self.query_one("#msg-action-list", OptionList)
        _handle_filter_list_key(self, event, opt_list, "msg-action-filter", self.dismiss)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "msg-action-filter":
            self._populate(event.value)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id:
            self.dismiss(str(event.option.id))

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class VariantSelectModal(ModalScreen[str | None]):
    DEFAULT_CSS = """
    VariantSelectModal {
        align: center middle;
        background: rgba(0, 0, 0, 0.7);
    }
    #variant-box {
        width: 56;
        height: auto;
        max-height: 16;
        background: #111113;
        border: solid #27272a;
        padding: 1 2;
    }
    #variant-header {
        height: 1;
        margin-bottom: 1;
    }
    #variant-title {
        width: 1fr;
        text-style: bold;
        color: #f4f4f5;
    }
    #variant-esc {
        width: auto;
        color: #71717a;
    }
    #variant-list {
        background: transparent;
        border: none;
        height: auto;
        max-height: 10;
        padding: 0;
    }
    #variant-list > .option-list--option-highlighted {
        background: #263448;
        color: #ffffff;
    }
    """

    BINDINGS = [("escape", "dismiss_none", "Close")]

    def __init__(self, variants: list[str], current: str = "") -> None:
        super().__init__()
        self.variants = variants
        self.current = current

    def compose(self) -> ComposeResult:
        with Vertical(id="variant-box"):
            with Horizontal(id="variant-header"):
                yield Static("Select variant", id="variant-title")
                yield Static("esc", id="variant-esc")
            yield OptionList(id="variant-list")

    def on_mount(self) -> None:
        opt_list = self.query_one("#variant-list", OptionList)
        choices: list[tuple[str, str]] = [("__default__", "Default")] + [
            (v, v) for v in self.variants
        ]
        active_idx = 0
        for idx, (opt_id, label) in enumerate(choices):
            is_active = (opt_id == "__default__" and not self.current) or (opt_id == self.current)
            marker = "[#5b8af5]■[/#5b8af5] " if is_active else "  "
            if is_active:
                active_idx = idx
            opt_list.add_option(Option(f"{marker}{label}", id=opt_id))
        opt_list.highlighted = active_idx
        opt_list.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id is not None:
            val = str(event.option.id)
            self.dismiss("" if val == "__default__" else val)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
