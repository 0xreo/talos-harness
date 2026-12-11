from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Static


class TabItem(Static):
    class Selected(Message):
        def __init__(self, session_id: str) -> None:
            super().__init__()
            self.session_id = session_id

    class Closed(Message):
        def __init__(self, session_id: str) -> None:
            super().__init__()
            self.session_id = session_id

    def __init__(self, session_id: str, title: str = "New Session") -> None:
        super().__init__(classes="tab-item")
        self.session_id = session_id
        self.tab_title = title
        self.busy = False

    def render(self) -> str:
        dot = "[#5b8af5]●[/#5b8af5] " if self.busy else ""
        return f" {dot}{self.tab_title} [dim]✕[/dim] "

    def set_busy(self, busy: bool) -> None:
        if self.busy != busy:
            self.busy = busy
            self.refresh()

    def on_click(self, event) -> None:
        if event.x >= self.size.width - 3:
            event.stop()
            self.post_message(self.Closed(self.session_id))
        else:
            self.post_message(self.Selected(self.session_id))

    def update_title(self, new_title: str) -> None:
        self.tab_title = new_title[:18]
        self.refresh()


def _get_app_version() -> str:
    """Return version from pyproject.toml in editable checkouts, else package metadata."""
    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if pyproject.is_file():
        try:
            with pyproject.open("rb") as f:
                ver = tomllib.load(f).get("project", {}).get("version")
            if isinstance(ver, str) and ver:
                return f"v{ver}"
        except Exception:
            pass
    try:
        return f"v{version('talos-harness')}"
    except PackageNotFoundError:
        return "dev"


class SessionTabBar(Horizontal):
    class NewTabRequested(Message):
        pass

    def compose(self) -> ComposeResult:
        with Horizontal(id="tabs-scroll-area"):
            yield Static("+", id="tab-add-btn", classes="tab-btn")
        yield Static(_get_app_version(), id="tab-version")

    def on_click(self, event) -> None:
        if getattr(event.widget, "id", None) == "tab-add-btn":
            self.post_message(self.NewTabRequested())

    def add_tab(self, session_id: str, title: str = "New Session") -> TabItem:
        scroll_area = self.query_one("#tabs-scroll-area", Horizontal)
        add_btn = self.query_one("#tab-add-btn", Static)
        tab = TabItem(session_id=session_id, title=title)
        scroll_area.mount(tab, before=add_btn)
        return tab

    def set_active(self, session_id: str) -> None:
        for tab in self.query(TabItem):
            if tab.session_id == session_id:
                tab.add_class("-active")
            else:
                tab.remove_class("-active")

    def set_tab_busy(self, session_id: str, busy: bool) -> None:
        for tab in self.query(TabItem):
            if tab.session_id == session_id:
                tab.set_busy(busy)
                break

    def update_title(self, session_id: str, title: str) -> None:
        for tab in self.query(TabItem):
            if tab.session_id == session_id:
                tab.update_title(title)
                break

    def remove_tab(self, session_id: str) -> None:
        for tab in self.query(TabItem):
            if tab.session_id == session_id:
                tab.remove()
                break
