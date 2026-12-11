import argparse
import json
import shutil
import signal
import threading
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status

from talos_harness.agent import Agent
from talos_harness.checkpoints import CheckpointManager
from talos_harness.commands import handle_command
from talos_harness.config import AgentConfig
from talos_harness.prompt import InputPrompt
from talos_harness.session import SessionStore, new_session_id
from talos_harness.tui.session_view import repair_orphaned_tool_calls

console = Console()


def print_banner(config: AgentConfig, sandbox_backend: str = "windows-job-env-only") -> None:
    if sandbox_backend == "bwrap":
        sandbox_line = f"Sandbox: [green]{sandbox_backend}[/green]"
    elif sandbox_backend == "windows-job-env-only":
        sandbox_line = f"Sandbox: [yellow]{sandbox_backend} (secrets scrubbed)[/yellow]"
    else:
        sandbox_line = f"Sandbox: [dim]{sandbox_backend}[/dim]"

    body = (
        f"[bold]talos_harness[/bold]\n"
        f"Model: [cyan]{config.model}[/cyan]\n"
        f"Mode: [magenta]{config.mode}[/magenta]\n"
        f"Workspace: [dim]{config.workspace_dir}[/dim]\n"
        f"{sandbox_line}"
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

    def stop_spinner() -> None:
        nonlocal status
        if status is not None:
            status.stop()
            status = None

    def on_event(event_type: str, data: dict[str, Any]) -> None:
        nonlocal status
        if event_type == "thinking":
            new_status = console.status("[dim]Thinking...[/dim]", spinner="dots")
            new_status.start()
            status = new_status
            return

        stop_spinner()

        if event_type == "tool_call":
            if data.get("name") == "write_todos":
                return
            args_str = _format_args(data.get("arguments", {}))
            console.print(f"[dim]> {data['name']}({args_str})[/dim]")
        elif event_type == "tool_result":
            if data.get("name") == "write_todos":
                return
            preview = _truncate_output(data.get("result", ""))
            console.print(Panel(preview, title=data["name"], border_style="dim"))
        elif event_type == "usage":
            console.print(f"[dim]{data['usage'].format_summary()}[/dim]")
        elif event_type == "stream_start":
            pass
        elif event_type == "text_delta":
            print(data["delta"], end="", flush=True)
        elif event_type == "stream_end":
            print()
        elif event_type == "assistant":
            if data.get("streamed") is True:
                return
            content = data.get("content", "")
            console.print(Panel(Markdown(content), title="Assistant", border_style="green"))
        elif event_type == "steering":
            console.print(f"[yellow][steering] {data.get('content', '')}[/yellow]")
        elif event_type == "todos_updated":
            items = data.get("items", [])
            done = sum(1 for t in items if t.status == "done")
            icons = {
                "done": "[green]✓[/green]",
                "in_progress": "[yellow]▶[/yellow]",
                "pending": "[dim]○[/dim]",
            }
            lines = [f"{icons.get(t.status, '○')} {t.content}" for t in items]
            title = f"TODOs ({done}/{len(items)} done)"
            console.print(Panel("\n".join(lines), title=title, border_style="cyan", expand=False))
        elif event_type == "compacted":
            before = data.get("before", 0)
            after = data.get("after", 0)
            console.print(
                Panel(
                    f"{before} messages -> {after} messages",
                    title="Context compacted",
                    border_style="magenta",
                    expand=False,
                )
            )
        elif event_type == "subagent_start":
            console.print("[dim]  ↳ [sub-agent] started[/dim]")
        elif event_type == "subagent_tool":
            args_str = _format_args(data.get("arguments", {}))
            console.print(f"[dim]  ↳ [sub-agent] {data['name']}({args_str})[/dim]")
        elif event_type == "subagent_done":
            console.print("[dim]  ↳ [sub-agent] finished[/dim]")
        elif event_type == "error":
            console.print(f"[red]Error: {data.get('error', '')}[/red]")

    return on_event, stop_spinner


def make_approval_handler(stop_spinner):
    def prompt_approval(tool_name: str, args: dict[str, Any], reason: str) -> str:
        stop_spinner()
        args_str = _format_args(args)
        body = f"[bold]{tool_name}[/bold]({args_str})\n[dim]{reason}[/dim]"
        console.print(Panel(body, title="Permission Required", border_style="yellow", expand=False))
        choice = console.input("[bold yellow]Allow? [y]es / [n]o / [a]lways: [/bold yellow]").strip().lower()
        if choice == "y":
            return "yes"
        if choice == "a":
            return "always"
        return "no"

    return prompt_approval


def make_plan_approval_handler(stop_spinner):
    def prompt_plan_approval(title: str, plan: str, plan_path: Path) -> tuple[str, str]:
        stop_spinner()
        console.print(Panel(Markdown(plan), title=f"Plan: {title} ({plan_path.name})", border_style="magenta"))
        choice = console.input(
            "[bold magenta]Approve plan? [a]pprove & build / [c]onfirm edits / [k]eep planning: [/bold magenta]"
        ).strip().lower()
        if choice == "a":
            return "approve_build", ""
        if choice == "c":
            return "approve_confirm", ""
        feedback = console.input("[dim]Optional feedback (Enter to keep planning): [/dim]").strip()
        return "keep_planning", feedback

    return prompt_plan_approval


def _print_exit_summary(session_id: str, messages: list[dict[str, Any]]) -> None:
    from talos_harness.tui.widgets import HERO_ART

    console.print()
    console.print(HERO_ART)
    user_msgs = [m for m in messages if m.get("role") == "user"]
    if user_msgs:
        preview = str(user_msgs[0].get("content", "")).splitlines()[0][:56]
        console.print()
        console.print(f"  [dim]Session [/dim]  {preview}")
        console.print(f"  [dim]Continue[/dim]  talos -r {session_id}")
    console.print()


def main() -> None:
    parser = argparse.ArgumentParser(description="talos_harness CLI")
    parser.add_argument("-r", "--resume", help="Resume an existing session by ID")
    parser.add_argument("-m", "--model", help="Override LLM_MODEL for this run")
    parser.add_argument("-d", "--dir", type=Path, help="Override workspace directory")
    parser.add_argument("-p", "--prompt", help="Run non-interactively with a single prompt and exit")
    parser.add_argument(
        "--output-format",
        choices=("text", "json"),
        default="text",
        help="Output format for headless -p mode",
    )
    parser.add_argument("--plain", action="store_true", help="Use plain Rich REPL instead of Textual TUI")
    parser.add_argument(
        "--mode",
        choices=("build", "plan"),
        default=None,
        help="Start in build (default) or plan (read-only) mode",
    )
    args = parser.parse_args()

    workspace_dir = args.dir.resolve() if args.dir else None
    config = AgentConfig.from_env(workspace_dir=workspace_dir)
    if args.mode:
        config.mode = args.mode
    if args.model:
        config.model = args.model
        from talos_harness.providers import lookup_context_window

        ctx_win = lookup_context_window(config.provider, config.model)
        if ctx_win:
            config.context_window = ctx_win

    if args.prompt is not None:
        agent = Agent(config)
        try:
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": agent.system_prompt},
                {"role": "user", "content": args.prompt},
            ]
            reply = agent.run_turn(msgs)
            if args.output_format == "json":
                print(json.dumps({"model": config.model, "result": reply}))
            else:
                print(reply)
        finally:
            agent.close()
        return

    if not args.plain:
        from talos_harness.tui import TalosApp

        app = TalosApp(config, resume_id=args.resume)
        app.run()
        _print_exit_summary(app.session_id, app.messages)
        return

    on_event, stop_spinner = create_event_handler(console)
    agent = Agent(
        config,
        on_event=on_event,
        approval_handler=make_approval_handler(stop_spinner),
        plan_approval_handler=make_plan_approval_handler(stop_spinner),
    )
    print_banner(config, agent.sandbox_backend)
    store = SessionStore(config.workspace_dir / ".talos" / "sessions")
    checkpoints = CheckpointManager(config.workspace_dir)
    turn_checkpoints: list[dict[str, Any]] = []

    if args.resume:
        try:
            data = store.load(args.resume)
            session_id = data["id"]
            messages = data["messages"]
            turn_checkpoints = data.get("checkpoints", [])
            console.print(f"[dim]Resumed session {session_id}.[/dim]")
        except FileNotFoundError:
            console.print(f"[red]Session not found: {args.resume}[/red]")
            return
    else:
        session_id = new_session_id()
        messages = [{"role": "system", "content": agent.system_prompt}]

    prompt = InputPrompt()

    try:
        while True:
            try:
                user_input = prompt.read_line()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Bye.[/dim]")
                break

            if not user_input.strip():
                continue

            if user_input.strip().startswith("/plan ") and len(user_input.strip()) > 6:
                agent.set_mode("plan")
                console.print("[dim]Switched to Plan mode (read-only).[/dim]")
                user_input = user_input.strip()[6:].strip()

            result = handle_command(
                user_input,
                session_id,
                messages,
                agent,
                store,
                checkpoints=checkpoints,
                turn_checkpoints=turn_checkpoints,
            )
            if result.handled:
                if result.output:
                    console.print(f"[dim]{result.output}[/dim]")
                session_id = result.session_id
                if result.messages is not None:
                    messages = result.messages
                if result.checkpoints is not None:
                    turn_checkpoints = result.checkpoints
                if result.should_exit:
                    break
                continue

            step_trees: list[str] = []
            ckpts = checkpoints if shutil.which("git") and checkpoints.is_safe_workspace() else None
            messages.append({"role": "user", "content": user_input})
            cancel_event = threading.Event()
            prev_sigint = signal.getsignal(signal.SIGINT)

            def _on_sigint(signum: int, frame: Any, _ev: threading.Event = cancel_event) -> None:
                _ev.set()

            signal.signal(signal.SIGINT, _on_sigint)
            try:
                agent.run_turn(
                    messages,
                    cancel_event=cancel_event,
                    checkpoints=ckpts,
                    step_trees=step_trees,
                    turn_checkpoints=turn_checkpoints,
                )
                if step_trees:
                    turn_user_idx = max(
                        (i for i, m in enumerate(messages) if m.get("role") == "user"),
                        default=1,
                    )
                    turn_checkpoints.append(
                        {"user_idx": turn_user_idx, "tree_sha": step_trees[0], "steps": step_trees}
                    )
                repair_orphaned_tool_calls(messages)
                store.save(
                    session_id,
                    messages,
                    config.model,
                    checkpoints=turn_checkpoints,
                    mode=agent.config.mode,
                )
            except KeyboardInterrupt:
                cancel_event.set()
                repair_orphaned_tool_calls(messages)
                store.save(
                    session_id,
                    messages,
                    config.model,
                    checkpoints=turn_checkpoints,
                    mode=agent.config.mode,
                )
                console.print("\n[dim]Interrupted.[/dim]")
            except Exception as e:
                repair_orphaned_tool_calls(messages)
                on_event("error", {"error": str(e)})
            finally:
                signal.signal(signal.SIGINT, prev_sigint)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
