import random
import subprocess
from datetime import datetime
from pathlib import Path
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
    "[#a1a1aa]"
    "████████╗ █████╗ ██╗      [/#a1a1aa][bold #ffffff]██████╗ ███████╗[/bold #ffffff]\n"
    "[#a1a1aa]"
    "╚══██╔══╝██╔══██╗██║      [/#a1a1aa][bold #ffffff]██╔═══██╗██╔════╝[/bold #ffffff]\n"
    "[#a1a1aa]"
    "   ██║   ███████║██║      [/#a1a1aa][bold #ffffff]██║   ██║███████╗[/bold #ffffff]\n"
    "[#a1a1aa]"
    "   ██║   ██╔══██║██║      [/#a1a1aa][bold #ffffff]██║   ██║╚════██║[/bold #ffffff]\n"
    "[#a1a1aa]"
    "   ██║   ██║  ██║███████╗ [/#a1a1aa][bold #ffffff]╚██████╔╝███████║[/bold #ffffff]\n"
    "[#a1a1aa]"
    "   ╚═╝   ╚═╝  ╚═╝╚══════╝ [/#a1a1aa][bold #ffffff] ╚═════╝ ╚══════╝[/bold #ffffff]"
)

QUICK_ACTIONS: list[tuple[str, str]] = [
    ("Check project status", "Inspect git status and summarize the current repository state."),
    ("Run tests", "Run the project test suite and report any failing assertions."),
    ("Code review", "Analyze recent git diffs and branch changes for potential issues."),
    ("Explore codebase", "Map out the repository architecture, modules, and key entry points."),
    ("Find TODOs", "Search the codebase for TODO and FIXME comments and list them by file."),
    ("Check dependencies", "Inspect project dependencies and check for outdated or unused packages."),
    ("Security audit", "Scan the codebase for hardcoded secrets, unsafe shell calls, or path issues."),
    ("Summarize git log", "Summarize the last 10 git commits and recent development focus."),
    ("Explain entry points", "Trace the main CLI and application entry points and execution flow."),
    ("Check error handling", "Review key modules for swallowed exceptions or missing error handling."),
    ("Refactor candidates", "Identify long functions or duplicated logic that could be simplified."),
    ("Inspect config & env", "Review configuration loading, environment variables, and defaults."),
]


def get_git_status_summary(workspace_dir: Path) -> tuple[str, str]:
    try:
        branch_res = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=workspace_dir,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if branch_res.returncode != 0:
            return "none", ""
        branch = branch_res.stdout.strip() or "HEAD"
        dirty_res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=workspace_dir,
            capture_output=True,
            text=True,
            timeout=2,
        )
        state = "dirty" if dirty_res.stdout.strip() else "clean"
        return branch, state
    except Exception:
        return "none", ""


class TopBar(Vertical):
    def __init__(
        self,
        workspace_dir: Path,
        model: str,
        skill_count: int,
        sandbox_backend: str,
        shell_name: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(id="top-bar", **kwargs)
        self.workspace_dir = workspace_dir
        self.model = model
        self.skill_count = skill_count
        self.sandbox_backend = sandbox_backend
        self.shell_name = shell_name
        self.branch, _ = get_git_status_summary(workspace_dir)
        self.cached_tokens = 0
        self.border_title = "TALOS v0.2.1"

    def compose(self):
        with Horizontal(id="top-bar-row"):
            yield Static("", id="top-left")
            yield Static("", id="top-right")

    def on_mount(self) -> None:
        self.refresh_info()

    def refresh_info(self, in_chat: bool = False) -> None:
        self.border_title = "TALOS CHAT v0.2.1" if in_chat else "TALOS v0.2.1"
        left = self.query_one("#top-left", Static)
        right = self.query_one("#top-right", Static)

        branch_txt = f"[Branch: {self.branch}]" if self.branch != "none" else "[No git]"
        cache_txt = f" [green][{self.cached_tokens:,} tokens cached][/green]" if self.cached_tokens else ""
        left.update(f"{branch_txt} [{self.skill_count} skills · active]{cache_txt}")
        right.update(f"[{self.sandbox_backend} · {self.shell_name}] [{self.model}]")

    def update_model(self, model: str, in_chat: bool = False) -> None:
        self.model = model
        self.refresh_info(in_chat=in_chat)

    def update_usage(self, usage: UsageStats, in_chat: bool = False) -> None:
        self.cached_tokens = usage.cached_tokens
        self.refresh_info(in_chat=in_chat)


class HeroLogo(Static):
    def __init__(self, workspace_dir: Path, **kwargs: Any) -> None:
        branch, _ = get_git_status_summary(workspace_dir)
        git_txt = f" (git: {branch})" if branch != "none" else ""
        content = f"{HERO_ART}\n\n[dim]Connected to {workspace_dir}{git_txt}[/dim]"
        super().__init__(content, **kwargs)


class QuickActionsBox(Vertical):
    class Triggered(Message):
        def __init__(self, prompt: str) -> None:
            self.prompt = prompt
            super().__init__()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="quick-actions", **kwargs)
        self.border_title = "QUICK ACTIONS"
        self._current: dict[str, str] = {}

    def compose(self):
        yield OptionList(id="quick-actions-list")

    def on_mount(self) -> None:
        self.refresh_actions()

    def refresh_actions(self) -> None:
        opt_list = self.query_one("#quick-actions-list", OptionList)
        opt_list.clear_options()
        self._current.clear()
        chosen = random.sample(QUICK_ACTIONS, min(5, len(QUICK_ACTIONS)))
        for idx, (label, prompt) in enumerate(chosen, start=1):
            key = str(idx)
            self._current[key] = prompt
            opt_list.add_option(Option(f"[{key}] {label:<22} : [dim]{prompt}[/dim]", id=key))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        choice_id = str(event.option.id or "")
        prompt = self._current.get(choice_id)
        if prompt:
            self.post_message(self.Triggered(prompt))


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
        self.border_title = "INPUT"

    def compose(self):
        with Horizontal(id="prompt-input-row"):
            yield Static("> ", id="prompt-caret")
            yield PromptInput(id="prompt-input")
        yield Static("─" * 120, id="prompt-divider")
        yield Static(
            f"[bold #5b8af5]Build[/bold #5b8af5] · [bold #e4e4e7]{self.model}[/bold #e4e4e7] [dim]talos[/dim]",
            id="prompt-footer",
        )


class UserMessage(Static):
    def __init__(self, text: str, **kwargs: Any) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        body = f"[bold #5b8af5]You[/bold #5b8af5] [dim]{ts}[/dim]\n{text}"
        super().__init__(body, classes="user-msg", **kwargs)


class AssistantMessage(Vertical):
    def __init__(self, content: str, model: str, **kwargs: Any) -> None:
        super().__init__(classes="assistant-msg", **kwargs)
        self.content = content
        self.model = model

    def compose(self):
        yield Static(f"[dim]Talos · {self.model}[/dim]", classes="assistant-header")
        yield Markdown(self.content)


class ToolCard(Collapsible):
    def __init__(self, title: str, output: str = "", **kwargs: Any) -> None:
        self._body = Static(output)
        super().__init__(self._body, title=title, collapsed=True, classes="tool-card", **kwargs)

    def set_output(self, output: str) -> None:
        self._body.update(output)
        self.add_class("done")


class TelemetryCard(Static):
    def __init__(self, data: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tel = data["telemetry"]
        self.border_title = "EXECUTION METRICS"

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


class ThinkingLoader(Static):
    _WIDTH = 8
    _TRAIL = ["#5b8af5", "#4768b8", "#2d406e", "#1e293b"]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", **kwargs)
        self._pos = 0
        self._dir = 1
        self._timer = None

    def on_mount(self) -> None:
        self._render_frame()
        self._timer = self.set_interval(0.08, self._tick)

    def on_unmount(self) -> None:
        if self._timer is not None:
            self._timer.stop()

    def _tick(self) -> None:
        self._pos += self._dir
        if self._pos >= self._WIDTH - 1:
            self._pos = self._WIDTH - 1
            self._dir = -1
        elif self._pos <= 0:
            self._pos = 0
            self._dir = 1
        self._render_frame()

    def _render_frame(self) -> None:
        blocks: list[str] = []
        for i in range(self._WIDTH):
            dist = (self._pos - i) * self._dir
            if 0 <= dist < len(self._TRAIL):
                blocks.append(f"[{self._TRAIL[dist]}]■[/]")
            else:
                blocks.append("[#27272a]▪[/]")
        bar = "".join(blocks)
        self.update(f"  {bar}  [bold #e4e4e7]esc[/bold #e4e4e7] [dim]interrupt[/dim]")
