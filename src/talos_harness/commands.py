from dataclasses import dataclass
from typing import Any

from talos_harness.agent import Agent
from talos_harness.session import SessionStore, new_session_id, rewind

COMMANDS: dict[str, str] = {
    "/new": "Start a fresh session",
    "/clear": "Start a fresh session",
    "/sessions": "List saved sessions",
    "/resume": "Resume a session by ID",
    "/rewind": "Undo the last N turns",
    "/todos": "Show current TODO list",
    "/compact": "Summarize older history to free context",
    "/help": "Show available commands",
    "/exit": "Quit",
}


@dataclass
class CommandResult:
    handled: bool
    output: str = ""
    messages: list[dict[str, Any]] | None = None
    session_id: str = ""
    should_exit: bool = False


def handle_command(
    raw_input: str,
    session_id: str,
    messages: list[dict[str, Any]],
    agent: Agent,
    store: SessionStore,
) -> CommandResult:
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        return CommandResult(handled=False, messages=messages, session_id=session_id)

    cmd, *args = stripped.split()

    if cmd == "/help":
        help_text = "\n".join(f"{c:<12} {desc}" for c, desc in COMMANDS.items())
        return CommandResult(
            handled=True,
            output=help_text,
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/todos":
        formatted = agent.todos.format_for_context()
        return CommandResult(
            handled=True,
            output=formatted or "No active TODOs.",
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/compact":
        if len(messages) <= 2:
            return CommandResult(
                handled=True,
                output="Nothing to compact yet.",
                messages=messages,
                session_id=session_id,
            )
        new_msgs = agent.compact(messages)
        store.save(session_id, new_msgs, agent.config.model)
        return CommandResult(
            handled=True,
            output=f"Compacted context ({len(messages)} -> {len(new_msgs)} messages).",
            messages=new_msgs,
            session_id=session_id,
        )

    if cmd in ("/new", "/clear"):
        agent.context.reset()
        agent.todos.clear()
        return CommandResult(
            handled=True,
            output="Started a new session.",
            messages=[messages[0]],
            session_id=new_session_id(),
        )

    if cmd == "/sessions":
        sessions = store.list_sessions()
        if not sessions:
            return CommandResult(
                handled=True,
                output="No saved sessions found.",
                messages=messages,
                session_id=session_id,
            )
        lines = [
            f"{s['id']}  ({s['turns']} turns, {s['updated_at'][:19]})  {s['preview']}"
            for s in sessions
        ]
        return CommandResult(
            handled=True,
            output="\n".join(lines),
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/resume":
        if not args:
            return CommandResult(
                handled=True,
                output="Usage: /resume <session_id>",
                messages=messages,
                session_id=session_id,
            )
        try:
            data = store.load(args[0])
        except FileNotFoundError:
            return CommandResult(
                handled=True,
                output=f"Session not found: {args[0]}",
                messages=messages,
                session_id=session_id,
            )
        agent.context.reset()
        return CommandResult(
            handled=True,
            output=f"Resumed session {data['id']}.",
            messages=data["messages"],
            session_id=data["id"],
        )

    if cmd == "/rewind":
        steps = 1
        if args:
            try:
                steps = int(args[0])
            except ValueError:
                return CommandResult(
                    handled=True,
                    output="Usage: /rewind [n]",
                    messages=messages,
                    session_id=session_id,
                )
        updated = rewind(messages, steps=steps)
        store.save(session_id, updated, agent.config.model)
        agent.context.reset()
        return CommandResult(
            handled=True,
            output=f"Rewound {steps} turn(s).",
            messages=updated,
            session_id=session_id,
        )

    if cmd in ("/exit", "/quit"):
        return CommandResult(
            handled=True,
            output="Bye.",
            messages=messages,
            session_id=session_id,
            should_exit=True,
        )

    return CommandResult(
        handled=True,
        output=f"Unknown command: {cmd}. Type /help for options.",
        messages=messages,
        session_id=session_id,
    )
