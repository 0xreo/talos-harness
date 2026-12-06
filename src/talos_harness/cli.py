from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status

from talos_harness.agent import Agent
from talos_harness.config import AgentConfig

SYSTEM_PROMPT = "You are a helpful coding assistant."
console = Console()


def print_banner(config: AgentConfig) -> None:
    body = (
        f"[bold]talos_harness[/bold]\n"
        f"Model: [cyan]{config.model}[/cyan]\n"
        f"Workspace: [dim]{config.workspace_dir}[/dim]"
    )
    console.print(Panel(body, border_style="cyan", expand=False))


def _format_args(arguments: dict[str, Any], limit: int = 80) -> str:
    parts = []
    for k, v in arguments.items():
        val = repr(v)
        if len(val) > limit:
            val = val[:limit] + "..."
        parts.append(f"{k}={val}")
    return ", ".join(parts)


def _truncate_output(text: str, max_lines: int = 10, max_chars: int = 500) -> str:
    lines = text.splitlines()
    truncated = False

    if len(lines) > max_lines:
        shown = "\n".join(lines[:max_lines])
        truncated = True
    else:
        shown = text

    if len(shown) > max_chars:
        shown = shown[:max_chars]
        truncated = True

    if truncated:
        remaining = len(text) - len(shown)
        return f"{shown}\n[dim]... ({remaining} more chars)[/dim]"
    return shown


def create_event_handler(console: Console):
    status: Status | None = None

    def on_event(event_type: str, data: dict[str, Any]) -> None:
        nonlocal status
        if event_type == "thinking":
            status = console.status("[dim]Thinking...[/dim]", spinner="dots")
            status.start()
            return

        if status is not None:
            status.stop()
            status = None

        if event_type == "tool_call":
            args_str = _format_args(data.get("arguments", {}))
            console.print(f"[dim]> {data['name']}({args_str})[/dim]")
        elif event_type == "tool_result":
            preview = _truncate_output(data.get("result", ""))
            console.print(Panel(preview, title=data["name"], border_style="dim"))
        elif event_type == "usage":
            console.print(f"[dim]{data['usage'].format_summary()}[/dim]")
        elif event_type == "assistant":
            content = data.get("content", "")
            console.print(Panel(Markdown(content), title="Assistant", border_style="green"))
        elif event_type == "steering":
            console.print(f"[yellow][steering] {data.get('content', '')}[/yellow]")
        elif event_type == "error":
            console.print(f"[red]Error: {data.get('error', '')}[/red]")

    return on_event


def main() -> None:
    config = AgentConfig.from_env()
    print_banner(config)

    on_event = create_event_handler(console)
    agent = Agent(config, on_event=on_event)

    messages: list[dict[str, Any]] = [{"role": "system", "content": agent.system_prompt}]

    while True:
        try:
            user_input = console.input("\n[bold cyan]You>[/bold cyan] ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/dim]")
            break

        cmd = user_input.strip()
        if not cmd:
            continue
        if cmd == "/exit":
            console.print("[dim]Bye.[/dim]")
            break
        if cmd == "/clear":
            messages = [{"role": "system", "content": agent.system_prompt}]
            console.print("[dim]Conversation cleared.[/dim]")
            continue

        messages.append({"role": "user", "content": user_input})
        try:
            agent.run_turn(messages)
        except Exception as e:
            on_event("error", {"error": str(e)})


if __name__ == "__main__":
    main()
