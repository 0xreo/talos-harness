from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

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


class SessionTabBar(Horizontal):
    class NewTabRequested(Message):
        pass

    def compose(self) -> ComposeResult:
        with Horizontal(id="tabs-scroll-area"):
            yield Static("+", id="tab-add-btn", classes="tab-btn")
        try:
            ver = f"v{version('talos-harness')}"
        except PackageNotFoundError:
            ver = "dev"
        yield Static(ver, id="tab-version")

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

    def remove_tab(self, session_id: str) -> None:
        for tab in self.query(TabItem):
            if tab.session_id == session_id:
                tab.remove()
                break
