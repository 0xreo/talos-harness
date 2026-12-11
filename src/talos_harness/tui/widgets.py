import os
import random
import re
import subprocess
from pathlib import Path
from typing import Any

from rich.table import Table
from rich.text import Text
from textual import events
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Collapsible, Markdown, OptionList, Rule, Static, TextArea
from textual.widgets.option_list import Option

from talos_harness.commands import COMMANDS
from talos_harness.logs import get_logger
from talos_harness.tools import IGNORE_DIRS

_log = get_logger("tui.widgets")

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


def get_git_branch(workspace_dir: Path) -> str | None:
    try:
        branch_res = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=workspace_dir,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if branch_res.returncode != 0:
            return None
        return branch_res.stdout.strip() or "HEAD"
    except Exception as e:
        _log.debug("get_git_branch failed: %s", e)
        return None


class HeroLogo(Static):
    def __init__(self, workspace_dir: Path, **kwargs: Any) -> None:
        branch = get_git_branch(workspace_dir)
        git_txt = f" (git: {branch})" if branch else ""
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


class FileIndexCache:
    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir
        self._files: list[str] = []

    def refresh(self) -> None:
        ws = self.workspace_dir
        try:
            res = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                cwd=ws,
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0 and res.stdout.strip():
                self._files = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()][:5000]
                return
        except Exception as e:
            _log.debug("git ls-files fallback to os.walk: %s", e)

        collected: list[str] = []
        for dp, dns, fns in os.walk(ws):
            dns[:] = [d for d in dns if d not in IGNORE_DIRS]
            for fn in fns:
                rel = os.path.relpath(os.path.join(dp, fn), ws).replace("\\", "/")
                collected.append(rel)
                if len(collected) >= 5000:
                    self._files = collected
                    return
        self._files = collected

    def search(self, query: str, limit: int = 10) -> list[str]:
        if not self._files:
            self.refresh()
        q = query.lower()
        if not q:
            return self._files[:limit]

        scored: list[tuple[int, str]] = []
        for p in self._files:
            low = p.lower()
            base = low.rsplit("/", 1)[-1]
            if base.startswith(q):
                scored.append((0, p))
            elif low.startswith(q):
                scored.append((1, p))
            elif q in base:
                scored.append((2, p))
            elif q in low:
                scored.append((3, p))
        scored.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        return [p for _, p in scored[:limit]]


class AtFilePopup(OptionList):
    def __init__(self, workspace_dir: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.index = FileIndexCache(workspace_dir)
        self._paths: list[str] = []
        self._query_len = 0

    def filter_files(self, text_before_cursor: str) -> None:
        m = re.search(r"(?:^|\s)@([^\s]*)$", text_before_cursor)
        if not m:
            self.dismiss()
            return
        query = m.group(1)
        matches = self.index.search(query, limit=10)
        if not matches:
            self.dismiss()
            return

        self._query_len = len(query) + 1
        self.clear_options()
        self._paths = matches
        for p in matches:
            self.add_option(Option(f"@{p}", id=p))
        self.highlighted = 0
        self.styles.display = "block"

    def move_highlight(self, delta: int) -> None:
        if not self._paths:
            return
        current = self.highlighted if self.highlighted is not None else 0
        self.highlighted = (current + delta) % len(self._paths)

    def selected_path(self) -> tuple[str, int] | None:
        if self.styles.display == "none" or not self._paths:
            return None
        idx = self.highlighted if self.highlighted is not None else 0
        if 0 <= idx < len(self._paths):
            return self._paths[idx], self._query_len
        return None

    def dismiss(self) -> None:
        self.styles.display = "none"


class PromptInput(TextArea):
    class Submitted(Message):
        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    class ToggleModeRequested(Message):
        pass

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            soft_wrap=True,
            show_line_numbers=False,
            highlight_cursor_line=False,
            placeholder='Ask anything... "Fix broken tests"',
            **kwargs,
        )

    def text_before_cursor(self) -> str:
        row, col = self.cursor_location
        lines = self.text.split("\n")
        if not lines:
            return ""
        prefix = "\n".join(lines[:row])
        cur_line = lines[row][:col] if row < len(lines) else ""
        return f"{prefix}\n{cur_line}" if row > 0 else cur_line

    def _popup(self) -> SlashPopup | None:
        try:
            return self.app.query_one("#slash-popup", SlashPopup)
        except Exception:
            return None

    def _at_popup(self) -> AtFilePopup | None:
        try:
            return self.app.query_one("#at-file-popup", AtFilePopup)
        except Exception:
            return None

    def on_key(self, event: events.Key) -> None:
        popup = self._popup()
        popup_visible = popup is not None and popup.styles.display != "none"
        at_popup = self._at_popup()
        at_visible = at_popup is not None and at_popup.styles.display != "none"

        if at_visible and at_popup is not None:
            if event.key == "up":
                at_popup.move_highlight(-1)
                event.prevent_default()
                event.stop()
                return
            if event.key == "down":
                at_popup.move_highlight(1)
                event.prevent_default()
                event.stop()
                return
            if event.key == "escape":
                at_popup.dismiss()
                event.prevent_default()
                event.stop()
                return
            if event.key in ("tab", "enter"):
                picked = at_popup.selected_path()
                if picked:
                    rel_path, q_len = picked
                    at_popup.dismiss()
                    row, col = self.cursor_location
                    lines = self.text.split("\n")
                    cur_line = lines[row] if row < len(lines) else ""
                    start_pos = max(0, col - q_len)
                    rep = f"@{rel_path} "
                    lines[row] = cur_line[:start_pos] + rep + cur_line[col:]
                    self.text = "\n".join(lines)
                    self.move_cursor((row, start_pos + len(rep)))
                    event.prevent_default()
                    event.stop()
                    return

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

        if event.key in ("tab", "shift+tab"):
            event.prevent_default()
            event.stop()
            self.post_message(self.ToggleModeRequested())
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
    def __init__(
        self,
        model: str,
        variant: str = "",
        mode: str = "build",
        provider: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.variant = variant
        self.mode = mode if mode in ("build", "plan") else "build"
        self.provider = provider
        self.border_title = "INPUT"
        if self.mode == "plan":
            self.add_class("-plan")

    @staticmethod
    def _provider_label(provider: str) -> str:
        if not provider:
            return "custom"
        from talos_harness.providers import PROVIDERS

        spec = PROVIDERS.get(provider)
        return spec.name if spec is not None else provider

    @staticmethod
    def format_footer(
        model: str, variant: str = "", mode: str = "build", provider: str = ""
    ) -> str:
        mode_tag = (
            "[bold #a78bfa]Plan[/bold #a78bfa]"
            if mode == "plan"
            else "[bold #5b8af5]Build[/bold #5b8af5]"
        )
        prov_label = PromptCard._provider_label(provider)
        base = f"{mode_tag} · [bold #e4e4e7]{model}[/bold #e4e4e7] [dim]{prov_label}[/dim]"
        if variant:
            return f"{base} · [bold #e5a553]{variant}[/bold #e5a553]"
        return base

    def set_model(
        self,
        model: str,
        variant: str = "",
        mode: str | None = None,
        provider: str | None = None,
    ) -> None:
        self.model = model
        self.variant = variant
        if mode in ("build", "plan"):
            self.mode = mode
        if provider is not None:
            self.provider = provider
        if self.mode == "plan":
            self.add_class("-plan")
        else:
            self.remove_class("-plan")
        self.query_one("#prompt-footer", Static).update(
            self.format_footer(self.model, self.variant, self.mode, self.provider)
        )

    def compose(self):
        with Horizontal(id="prompt-input-row"):
            yield Static("> ", id="prompt-caret")
            yield PromptInput(id="prompt-input")
        yield Rule(line_style="solid", id="prompt-divider")
        yield Static(
            self.format_footer(self.model, self.variant, self.mode, self.provider),
            id="prompt-footer",
        )


class MessageClicked(Message):
    """Emitted when the user clicks a conversation message."""

    def __init__(self, widget: Any, text: str, role: str) -> None:
        super().__init__()
        self.widget = widget
        self.text = text
        self.role = role


class UserMessage(Static):
    def __init__(self, text: str, **kwargs: Any) -> None:
        self.msg_text = text
        body = f"[bold #5b8af5]You[/bold #5b8af5]\n{text}"
        super().__init__(body, classes="user-msg", **kwargs)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.post_message(MessageClicked(self, self.msg_text, "user"))


class AssistantMessage(Vertical):
    def __init__(self, content: str, model: str = "", **kwargs: Any) -> None:
        super().__init__(classes="assistant-msg", **kwargs)
        self.content = content
        self.model = model

    def compose(self):
        yield Markdown(self.content)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        text = self.content
        if not text:
            try:
                text = self.query_one(Markdown).source
            except Exception:
                text = ""
        self.post_message(MessageClicked(self, text, "assistant"))


class ToolCard(Collapsible):
    def __init__(self, title: str, output: str = "", **kwargs: Any) -> None:
        self._body = Static(self._render_output(output))
        super().__init__(
            self._body,
            title=title,
            collapsed=True,
            collapsed_symbol="›",
            expanded_symbol="⌄",
            classes="tool-card",
            **kwargs,
        )

    @staticmethod
    def _render_output(output: str) -> Text:
        txt = Text()
        lines = output.splitlines()
        for i, ln in enumerate(lines):
            if i > 0:
                txt.append("\n")
            if ln.startswith("+") and not ln.startswith("+++"):
                txt.append(ln, style="#6ee7b7")
            elif ln.startswith("-") and not ln.startswith("---"):
                txt.append(ln, style="#fca5a5")
            elif ln.startswith("@@"):
                txt.append(ln, style="#71717a")
            else:
                txt.append(ln, style="#a1a1aa")
        return txt

    def set_output(self, output: str) -> None:
        self._body.update(self._render_output(output))
        self.add_class("done")


class ToolGroup(Collapsible):
    """Quiet, collapsible summary of a burst of tool calls."""

    def __init__(self, **kwargs: Any) -> None:
        self._list = Vertical(classes="tool-group-list")
        self._count = 0
        self._pending = 0
        self._queued: list[ToolCard] = []
        super().__init__(
            self._list,
            title="0 tools",
            collapsed=True,
            collapsed_symbol="+",
            expanded_symbol="-",
            classes="tool-group",
            **kwargs,
        )

    def on_mount(self) -> None:
        if self._queued:
            for card in self._queued:
                self._list.mount(card)
            self._queued.clear()

    def _refresh_title(self) -> None:
        noun = "tool" if self._count == 1 else "tools"
        suffix = " · running..." if self._pending > 0 else ""
        self.title = f"{self._count} {noun}{suffix}"

    def add_tool(self, card: ToolCard, pending: bool = True) -> None:
        self._count += 1
        if pending:
            self._pending += 1
        if self._list.is_mounted:
            self._list.mount(card)
        else:
            self._queued.append(card)
        self._refresh_title()

    def mark_tool_done(self) -> None:
        if self._pending > 0:
            self._pending -= 1
        self._refresh_title()


class TelemetryCard(Vertical):
    def __init__(self, data: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tel = data["telemetry"]
        self.border_title = "EXECUTION METRICS"

    def _render_summary_table(self) -> Table:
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
        return t

    def _render_flow_text(self) -> str:
        breakdown = []
        for s in self.tel.steps:
            tools_summary = ", ".join(f"{tool.name} ({tool.duration_ms}ms)" for tool in s.tools)
            if not tools_summary:
                tools_summary = "final response"
            breakdown.append(
                f"Step {s.step_idx}: LLM {s.llm_total_s}s (TTFT {s.llm_ttft_s}s) -> {tools_summary}"
            )
        return "\n".join(breakdown) or "No steps recorded."

    def compose(self):
        yield Static(self._render_summary_table(), classes="telemetry-summary")
        step_count = len(self.tel.steps)
        noun = "step" if step_count == 1 else "steps"
        yield Collapsible(
            Static(self._render_flow_text(), classes="telemetry-flow-body"),
            title=f"Flow ({step_count} {noun})",
            collapsed=True,
            collapsed_symbol="+",
            expanded_symbol="-",
            classes="telemetry-flow",
        )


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
