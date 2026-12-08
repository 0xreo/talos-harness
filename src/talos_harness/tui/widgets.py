from typing import Any

from rich.table import Table
from textual import events
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Collapsible, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from talos_harness.commands import COMMANDS
from talos_harness.llm import UsageStats

HERO_ART = (
    "[#71717a]"
    "████████╗ █████╗ ██╗      [/#71717a][bold #ffffff]██████╗ ███████╗[/bold #ffffff]\n"
    "[#71717a]"
    "╚══██╔══╝██╔══██╗██║      [/#71717a][bold #ffffff]██╔═══██╗██╔════╝[/bold #ffffff]\n"
    "[#71717a]"
    "   ██║   ███████║██║      [/#71717a][bold #ffffff]██║   ██║███████╗[/bold #ffffff]\n"
    "[#71717a]"
    "   ██║   ██╔══██║██║      [/#71717a][bold #ffffff]██║   ██║╚════██║[/bold #ffffff]\n"
    "[#71717a]"
    "   ██║   ██║  ██║███████╗ [/#71717a][bold #ffffff]╚██████╔╝███████║[/bold #ffffff]\n"
    "[#71717a]"
    "   ╚═╝   ╚═╝  ╚═╝╚══════╝ [/#71717a][bold #ffffff] ╚═════╝ ╚══════╝[/bold #ffffff]"
)


class HeroLogo(Static):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(HERO_ART, **kwargs)


class SlashPopup(OptionList):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._commands: list[str] = []

    def filter_commands(self, text: str) -> None:
        if not text.startswith("/") or " " in text or "\n" in text:
            self.dismiss()
            return

        matches = [(cmd, desc) for cmd, desc in COMMANDS.items() if cmd.startswith(text)]
        if not matches:
            self.dismiss()
            return

        self.clear_options()
        self._commands = []
        for cmd, desc in matches:
            self._commands.append(cmd)
            self.add_option(Option(f"{cmd:<14} [dim]{desc}[/dim]", id=cmd))

        self.highlighted = 0
        self.styles.display = "block"

    def move_highlight(self, delta: int) -> None:
        if not self._commands:
            return
        current = self.highlighted if self.highlighted is not None else 0
        self.highlighted = (current + delta) % len(self._commands)

    def selected_command(self) -> str | None:
        if self.styles.display == "none" or not self._commands:
            return None
        idx = self.highlighted if self.highlighted is not None else 0
        if 0 <= idx < len(self._commands):
            return self._commands[idx]
        return None

    def dismiss(self) -> None:
        self.styles.display = "none"


class PromptInput(TextArea):
    class Submitted(Message):
        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            soft_wrap=True,
            show_line_numbers=False,
            highlight_cursor_line=False,
            placeholder='Ask anything... "Fix broken tests"',
            **kwargs,
        )

    def _popup(self) -> SlashPopup | None:
        try:
            return self.app.query_one("#slash-popup", SlashPopup)
        except Exception:
            return None

    def on_key(self, event: events.Key) -> None:
        popup = self._popup()
        popup_visible = popup is not None and popup.styles.display != "none"

        if popup_visible and popup is not None:
            if event.key == "up":
                popup.move_highlight(-1)
                event.prevent_default()
                event.stop()
                return
            if event.key == "down":
                popup.move_highlight(1)
                event.prevent_default()
                event.stop()
                return
            if event.key == "escape":
                popup.dismiss()
                event.prevent_default()
                event.stop()
                return
            if event.key in ("tab", "enter"):
                cmd = popup.selected_command()
                if cmd:
                    popup.dismiss()
                    if event.key == "tab":
                        self.text = cmd + " "
                        self.move_cursor((0, len(self.text)))
                    else:
                        self.text = ""
                        self.post_message(self.Submitted(cmd))
                    event.prevent_default()
                    event.stop()
                    return

        if event.key in ("shift+enter", "alt+enter", "ctrl+j"):
            self.insert("\n")
            event.prevent_default()
            event.stop()
            return

        if event.key == "enter":
            text = self.text.strip()
            event.prevent_default()
            event.stop()
            if text:
                self.text = ""
                if popup is not None:
                    popup.dismiss()
                self.post_message(self.Submitted(text))


class PromptCard(Vertical):
    def __init__(self, model: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.model = model

    def compose(self):
        yield PromptInput(id="prompt-input")
        yield Static(
            f"[bold #5b8af5]Build[/bold #5b8af5] · [bold #e4e4e7]{self.model}[/bold #e4e4e7] [dim]talos[/dim]",
            id="prompt-footer",
        )


class UserMessage(Static):
    def __init__(self, text: str, **kwargs: Any) -> None:
        super().__init__(text, classes="user-msg", **kwargs)


class AssistantMessage(Vertical):
    def __init__(self, content: str, model: str, **kwargs: Any) -> None:
        super().__init__(classes="assistant-msg", **kwargs)
        self.content = content
        self.model = model

    def compose(self):
        yield Markdown(self.content)
        yield Static(
            f"[bold #5b8af5]Build[/bold #5b8af5] · {self.model}",
            classes="assistant-meta",
        )


class ToolCard(Collapsible):
    def __init__(self, title: str, output: str = "", **kwargs: Any) -> None:
        self._body = Static(output)
        super().__init__(self._body, title=title, collapsed=True, classes="tool-card", **kwargs)

    def set_output(self, output: str) -> None:
        self._body.update(output)


class StatusBar(Horizontal):
    def __init__(
        self,
        skill_count: int,
        sandbox_backend: str,
        shell_name: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(id="status-bar", **kwargs)
        self.skill_count = skill_count
        self.sandbox_backend = sandbox_backend
        self.shell_name = shell_name

    def compose(self):
        shell_part = f" · {self.shell_name}" if self.shell_name else ""
        yield Static(
            f"[green]●[/green] {self.skill_count} skills · {self.sandbox_backend}{shell_part}",
            id="status-left",
        )
        yield Static("v0.1.0", id="status-right")

    def update_usage(self, usage: UsageStats) -> None:
        right = self.query_one("#status-right", Static)
        right.update(
            f"{usage.prompt_tokens:,} ({usage.cache_hit_rate:.0f}% cached)  v0.1.0"
        )


class TelemetryCard(Static):
    def __init__(self, data: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tel = data["telemetry"]

    def render(self) -> Table:
        t = Table(box=None, padding=(0, 1), show_header=False)
        t.add_column("Key", style="dim")
        t.add_column("Val", style="bold")
        t.add_column("Key2", style="dim")
        t.add_column("Val2", style="bold")

        t.add_row(
            "Total Time:", f"{self.tel.total_time_s}s",
            "Context (Tokens):", f"{self.tel.final_prompt_tokens:,} in",
        )
        t.add_row(
            "LLM Wait:", f"{self.tel.llm_time_s}s ({self.tel.total_llm_calls} calls)",
            "Tool Exec:", f"{self.tel.tool_time_s}s ({self.tel.total_tool_calls} calls)",
        )

        breakdown = []
        for s in self.tel.steps:
            tools_summary = ", ".join(f"{tool.name} ({tool.duration_ms}ms)" for tool in s.tools)
            if not tools_summary:
                tools_summary = "final response"
            breakdown.append(
                f"Step {s.step_idx}: LLM {s.llm_total_s}s (TTFT {s.llm_ttft_s}s) -> {tools_summary}"
            )

        t.add_row("Flow:", "\n".join(breakdown), "", "")
        return t
