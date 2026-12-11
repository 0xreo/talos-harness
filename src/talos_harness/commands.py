from dataclasses import dataclass
from typing import Any

from talos_harness.agent import Agent
from talos_harness.checkpoints import CheckpointManager
from talos_harness.session import SessionStore, new_session_id, rebase_checkpoints, rewind

COMMANDS: dict[str, str] = {
    "/new": "Start a fresh session",
    "/clear": "Start a fresh session",
    "/sessions": "List saved sessions",
    "/resume": "Resume a session by ID",
    "/rewind": "Undo the last N turns (and disk edits)",
    "/diff": "Show file changes since session start",
    "/todos": "Show current TODO list",
    "/skills": "List installed skills",
    "/install-skill": "Install a skill from GitHub",
    "/compact": "Summarize older history to free context",
    "/models": "Switch model",
    "/thinking": "Switch model variant",
    "/plan": "Switch to Plan mode (read-only)",
    "/build": "Switch to Build mode (full access)",
    "/mode": "Show or toggle Build / Plan mode",
    "/connect": "Connect a provider API key",
    "/help": "Show available commands",
    "/exit": "Quit",
}


@dataclass
class CommandResult:
    handled: bool
    output: str = ""
    messages: list[dict[str, Any]] | None = None
    session_id: str = ""
    checkpoints: list[dict[str, Any]] | None = None
    turn_telemetry: list[dict[str, Any]] | None = None
    should_exit: bool = False


def handle_command(
    raw_input: str,
    session_id: str,
    messages: list[dict[str, Any]],
    agent: Agent,
    store: SessionStore,
    checkpoints: CheckpointManager | None = None,
    turn_checkpoints: list[dict[str, Any]] | None = None,
) -> CommandResult:
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        return CommandResult(handled=False, messages=messages, session_id=session_id)

    cmd, *args = stripped.split()

    if cmd == "/build":
        agent.set_mode("build")
        return CommandResult(
            handled=True,
            output="Switched to Build mode.",
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/plan":
        agent.set_mode("plan")
        return CommandResult(
            handled=True,
            output="Switched to Plan mode (read-only).",
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/mode":
        if args and args[0].lower() in ("build", "plan"):
            target = args[0].lower()
        else:
            target = "plan" if agent.config.mode == "build" else "build"
        agent.set_mode(target)
        label = "Plan mode (read-only)" if target == "plan" else "Build mode"
        return CommandResult(
            handled=True,
            output=f"Switched to {label}.",
            messages=messages,
            session_id=session_id,
        )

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

    if cmd == "/skills":
        if not agent.skill_manager.skills:
            return CommandResult(
                handled=True,
                output="No skills installed. Use `/install-skill <repo> [skill-name]` to add one.",
                messages=messages,
                session_id=session_id,
            )
        lines = ["Installed Skills:"]
        for name, s in agent.skill_manager.skills.items():
            lines.append(f"  • {name:<22} {s.description}")
        return CommandResult(
            handled=True,
            output="\n".join(lines),
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/install-skill":
        if not args:
            return CommandResult(
                handled=True,
                output=(
                    "Usage: /install-skill <github-repo> [skill-name]\n"
                    "Example: /install-skill anthropics/skills frontend-design"
                ),
                messages=messages,
                session_id=session_id,
            )
        repo = args[0]
        skill_name = args[1] if len(args) > 1 else None
        output = agent.skill_manager.install_from_git(repo, skill_name)
        if output.startswith("Successfully installed"):
            agent.refresh_skills(messages)
        return CommandResult(
            handled=True,
            output=output,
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
        old_len = len(messages)
        new_msgs = agent.compact(messages)
        new_ckpts = rebase_checkpoints(old_len, new_msgs, turn_checkpoints)
        store.save(session_id, new_msgs, agent.config.model, checkpoints=new_ckpts)
        return CommandResult(
            handled=True,
            output=f"Compacted context ({old_len} -> {len(new_msgs)} messages).",
            messages=new_msgs,
            session_id=session_id,
            checkpoints=new_ckpts,
        )

    if cmd in ("/new", "/clear"):
        agent.context.reset()
        agent.todos.clear()
        return CommandResult(
            handled=True,
            output="Started a new session.",
            messages=[messages[0]],
            session_id=new_session_id(),
            checkpoints=[],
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
            checkpoints=data.get("checkpoints", []),
            turn_telemetry=data.get("turn_telemetry", []),
        )

    if cmd == "/rewind":
        steps = 1
        chat_only = False
        step_only = False
        for arg in args:
            if arg == "--chat":
                chat_only = True
            elif arg == "--step":
                step_only = True
            else:
                try:
                    steps = int(arg)
                except ValueError:
                    return CommandResult(
                        handled=True,
                        output="Usage: /rewind [n] [--chat] [--step]",
                        messages=messages,
                        session_id=session_id,
                    )

        updated, new_ckpts, target_tree_sha = rewind(
            messages, steps=steps, checkpoints=turn_checkpoints, step_only=step_only
        )

        if target_tree_sha and not chat_only and checkpoints is not None:
            summary = checkpoints.restore(target_tree_sha)
            errs = summary.get("errors") or []
            if errs:
                lines = ["Rewind aborted due to disk restore errors (chat unchanged):"]
                for err in errs:
                    lines.append(f"  Error: {err}")
                if summary.get("backup_sha"):
                    lines.append(f"  Backup tree: {summary['backup_sha']}")
                return CommandResult(
                    handled=True,
                    output="\n".join(lines),
                    messages=messages,
                    session_id=session_id,
                    checkpoints=turn_checkpoints,
                )
            lines = [f"Rewound {steps} turn(s) (chat + disk):"]
            for p in summary["restored"]:
                lines.append(f"  Restored: {p}")
            for p in summary["deleted"]:
                lines.append(f"  Removed:  {p}")
            if not summary["restored"] and not summary["deleted"]:
                lines.append("  No disk changes to revert.")
            output = "\n".join(lines)
        else:
            mode = "chat only" if chat_only else "chat"
            output = f"Rewound {steps} turn(s) ({mode})."

        store.save(session_id, updated, agent.config.model, checkpoints=new_ckpts)
        agent.context.reset()

        return CommandResult(
            handled=True,
            output=output,
            messages=updated,
            session_id=session_id,
            checkpoints=new_ckpts,
        )

    if cmd == "/diff":
        if checkpoints is None or not turn_checkpoints:
            return CommandResult(
                handled=True,
                output="No checkpoints available yet.",
                messages=messages,
                session_id=session_id,
            )
        output = checkpoints.diff_stat(turn_checkpoints[0]["tree_sha"])
        return CommandResult(
            handled=True,
            output=output,
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/connect":
        from talos_harness.auth import is_provider_connected, save_credential
        from talos_harness.providers import PROVIDERS, invalidate_model_cache

        if len(args) >= 2:
            pid, api_key = args[0].lower(), args[1]
            if pid not in PROVIDERS:
                avail = ", ".join(PROVIDERS.keys())
                return CommandResult(
                    handled=True,
                    output=f"Unknown provider '{pid}'. Available: {avail}",
                    messages=messages,
                    session_id=session_id,
                )
            save_credential(pid, api_key)
            agent.credential_pool.reload(pid)
            invalidate_model_cache()
            return CommandResult(
                handled=True,
                output=f"Saved API key for {PROVIDERS[pid].name}. Use /models to pick a model.",
                messages=messages,
                session_id=session_id,
            )

        lines = ["Providers (usage: /connect <provider_id> <api_key>):"]
        for pid, spec in PROVIDERS.items():
            status = "connected" if is_provider_connected(pid) else "not connected"
            lines.append(f"  {pid:<12} {spec.name:<20} [{status}]")
        return CommandResult(
            handled=True,
            output="\n".join(lines),
            messages=messages,
            session_id=session_id,
        )

    if cmd == "/models":
        from talos_harness.providers import discover_all_connected_models

        if len(args) >= 2:
            pid, mid = args[0].lower(), args[1]
            try:
                agent.switch_model(pid, mid)
                return CommandResult(
                    handled=True,
                    output=f"Switched to {pid} / {mid}",
                    messages=messages,
                    session_id=session_id,
                )
            except ValueError as e:
                return CommandResult(
                    handled=True,
                    output=str(e),
                    messages=messages,
                    session_id=session_id,
                )

        groups = discover_all_connected_models()
        if not groups:
            return CommandResult(
                handled=True,
                output="No connected models found. Use /connect <provider> <api_key> first.",
                messages=messages,
                session_id=session_id,
            )
        lines = ["Connected models (usage: /models <provider_id> <model_id>):"]
        for label, specs in groups:
            lines.append(f"  [{label}]")
            for m in specs[:12]:
                lines.append(f"    {m.provider_id:<11} {m.id}")
            if len(specs) > 12:
                lines.append(f"    ... (+{len(specs) - 12} more)")
        return CommandResult(
            handled=True,
            output="\n".join(lines),
            messages=messages,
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
