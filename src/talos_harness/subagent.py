import json
from collections.abc import Callable
from typing import Any

from talos_harness.config import AgentConfig
from talos_harness.history import ToolOutputSpiller
from talos_harness.llm import call_llm, create_client
from talos_harness.permissions import PermissionManager
from talos_harness.tools import Tool

WITHHELD_TOOLS = {"task", "write_todos", "write_file", "str_replace"}

SUBAGENT_SYSTEM_PROMPT = (
    "You are an isolated codebase exploration sub-agent. "
    "Use read-only tools (glob, grep, read_file, bash) to thoroughly answer the prompt, "
    "then return a clear, structured summary with exact file paths and findings. "
    "Do not attempt to modify files."
)


def run_subagent(
    prompt: str,
    config: AgentConfig,
    parent_tools: dict[str, Tool],
    permissions: PermissionManager,
    approval_handler: Callable[[str, dict[str, Any], str], str] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    max_steps: int = 15,
    model: str | None = None,
) -> str:
    def emit(event_type: str, data: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(event_type, data)

    sub_tools = {k: v for k, v in parent_tools.items() if k not in WITHHELD_TOOLS}
    tool_schemas = [t.to_openai_schema() for t in sub_tools.values()]

    client = create_client(config)
    active_model = model or config.model
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    emit("subagent_start", {"prompt": prompt, "model": active_model})
    spiller = ToolOutputSpiller(config.workspace_dir / ".talos" / "tmp")

    try:
        for _ in range(max_steps):
            message, _ = call_llm(client, active_model, messages, tools=tool_schemas)
            messages.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                content = message.content or "(sub-agent returned no content)"
                emit("subagent_done", {"content": content})
                return content

            for tc in message.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    result = f"Error: invalid JSON arguments: {e}"
                else:
                    emit("subagent_tool", {"name": name, "arguments": args})
                    tool = sub_tools.get(name)
                    if tool is None:
                        result = f"Error: unknown or withheld tool '{name}'"
                    else:
                        decision, reason = permissions.check(name, args)
                        try:
                            if decision == "deny":
                                result = f"Permission denied: {reason}"
                            elif decision == "ask":
                                if approval_handler is None:
                                    result = f"Permission denied (no approval handler configured): {reason}"
                                else:
                                    choice = approval_handler(name, args, reason)
                                    if choice == "always":
                                        key = name if name != "bash" else str(args.get("command", "")).strip()
                                        permissions.allow_for_session(key)
                                    if choice in ("yes", "always"):
                                        result = tool.fn(**args)
                                    else:
                                        result = "User denied permission to run this tool."
                            else:
                                result = tool.fn(**args)
                        except Exception as e:
                            result = f"Error running tool '{name}': {e}"

                capped = spiller.cap(str(result), name)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": capped,
                })

        emit("subagent_done", {"content": "(sub-agent reached max steps)"})
        return "(sub-agent reached max steps)"
    finally:
        spiller.cleanup()
