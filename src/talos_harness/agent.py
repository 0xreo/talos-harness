import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from talos_harness.compact import compact_messages
from talos_harness.config import AgentConfig
from talos_harness.context import ContextManager
from talos_harness.history import ToolOutputSpiller, strip_old_tool_outputs
from talos_harness.llm import ContextOverflowError, call_llm_stream, create_client
from talos_harness.permissions import PermissionManager
from talos_harness.sandbox import detect_backend, detect_shell, format_env_context
from talos_harness.skills import build_skills_prompt, discover_skills
from talos_harness.subagent import run_subagent
from talos_harness.todos import TodoManager
from talos_harness.tools import (
    Tool,
    create_default_tools,
    create_skill_tool,
    create_task_tool,
    create_todo_tool,
)


class Agent:
    def __init__(
        self,
        config: AgentConfig,
        extra_tools: list[Tool] | None = None,
        extra_system_prompt: str = "",
        extra_skill_dirs: list[Path] | None = None,
        extra_context_providers: list[Callable[[], str | None]] | None = None,
        permissions: PermissionManager | None = None,
        approval_handler: Callable[[str, dict[str, Any], str], str] | None = None,
        sandbox_enabled: bool = True,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        check_steering: Callable[[], str | None] | None = None,
    ) -> None:
        self.config = config
        self.extra_system_prompt = extra_system_prompt
        self.permissions = permissions or PermissionManager()
        self.approval_handler = approval_handler
        self.sandbox_backend = detect_backend() if sandbox_enabled else "disabled"
        self.shell_info = detect_shell(config.shell)
        self.on_event = on_event
        self.check_steering = check_steering
        self.client = create_client(config)

        base_prompt = (
            "You are a helpful coding assistant. "
            "Always read a file with read_file before editing it. "
            "Use glob to find files by pattern and grep to search file contents—prefer them over bash for code exploration. "
            "For large files, use read_file with offset and limit. "
            "Use str_replace for targeted edits to existing files; "
            "use write_file only for new files or full rewrites. "
            "For multi-step tasks (3+ steps), use write_todos to plan your work first. "
            "Keep at most one item in_progress at a time, and mark items done as soon as you finish them. "
            "For broad codebase exploration or multi-file research, use the task tool to delegate "
            "to a sub-agent so you keep your own context clean. "
            "Do not create a memory/ folder unless the user explicitly asks you to create such."
        )
        base_prompt = f"{base_prompt}\n\n{format_env_context(config.workspace_dir, self.shell_info)}"
        if extra_system_prompt:
            base_prompt = f"{base_prompt}\n\n{extra_system_prompt}"

        self.skills = discover_skills(config.workspace_dir, extra_skill_dirs)
        if self.skills:
            base_prompt = f"{base_prompt}\n\n{build_skills_prompt(self.skills)}"

        self.system_prompt = base_prompt
        self.todos = TodoManager()

        providers = [self.todos.format_for_context, *(extra_context_providers or [])]
        self.context = ContextManager(config.workspace_dir, providers)

        all_tools = create_default_tools(
            config.workspace_dir,
            context=self.context,
            sandbox_enabled=sandbox_enabled,
            shell=self.shell_info,
        ) + (extra_tools or [])
        all_tools.append(
            create_todo_tool(
                self.todos,
                on_update=lambda items: self._emit("todos_updated", {"items": items}),
            )
        )
        if self.skills:
            all_tools.append(create_skill_tool(self.skills))

        self.tools: dict[str, Tool] = {t.name: t for t in all_tools}
        task_tool = create_task_tool(
            lambda prompt: run_subagent(
                prompt=prompt,
                config=self.config,
                parent_tools=self.tools,
                permissions=self.permissions,
                approval_handler=self.approval_handler,
                on_event=self.on_event,
            )
        )
        self.tools[task_tool.name] = task_tool
        self.tool_schemas = [t.to_openai_schema() for t in self.tools.values()]

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event_type, data)

    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        before = len(messages)
        new_messages, summary = compact_messages(self.client, self.config.model, messages)
        self.context.reset()
        self._emit("compacted", {
            "before": before,
            "after": len(new_messages),
            "summary": summary,
        })
        return new_messages

    def _is_parallel_safe(self, tc: dict[str, Any]) -> bool:
        name = tc["function"]["name"]
        tool = self.tools.get(name)
        if tool is None or not tool.read_only:
            return False
        try:
            args = json.loads(tc["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            return False
        decision, _ = self.permissions.check(name, args)
        return decision == "allow"

    def _run_single_tool(
        self,
        tc: dict[str, Any],
        spiller: ToolOutputSpiller,
    ) -> dict[str, Any]:
        tc_id = tc["id"]
        fn = tc["function"]
        name = fn["name"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError as e:
            result = f"Error: invalid JSON arguments: {e}"
        else:
            self._emit("tool_call", {"id": tc_id, "name": name, "arguments": args})
            tool = self.tools.get(name)
            if tool is None:
                result = f"Error: unknown tool '{name}'"
            else:
                decision, reason = self.permissions.check(name, args)
                try:
                    if decision == "deny":
                        result = f"Permission denied: {reason}"
                    elif decision == "ask":
                        if self.approval_handler is None:
                            result = f"Permission denied (no approval handler configured): {reason}"
                        else:
                            choice = self.approval_handler(name, args, reason)
                            if choice == "always":
                                key = name if name != "bash" else str(args.get("command", "")).strip()
                                self.permissions.allow_for_session(key)
                            if choice in ("yes", "always"):
                                result = tool.fn(**args)
                            else:
                                result = "User denied permission to run this tool."
                    else:
                        result = tool.fn(**args)
                except Exception as e:
                    result = f"Error running tool '{name}': {e}"

        capped = spiller.cap(str(result), name)
        self._emit("tool_result", {"id": tc_id, "name": name, "result": capped})
        return {
            "role": "tool",
            "tool_call_id": tc_id,
            "content": capped,
        }

    def _execute_tool_batch(
        self,
        tool_calls: list[dict[str, Any]],
        spiller: ToolOutputSpiller,
    ) -> list[dict[str, Any]]:
        batches: list[tuple[bool, list[dict[str, Any]]]] = []
        for tc in tool_calls:
            safe = self._is_parallel_safe(tc)
            if safe and batches and batches[-1][0]:
                batches[-1][1].append(tc)
            else:
                batches.append((safe, [tc]))

        tool_messages: list[dict[str, Any]] = []
        for is_parallel, batch in batches:
            if is_parallel and len(batch) > 1:
                with ThreadPoolExecutor(max_workers=min(8, len(batch))) as pool:
                    futures = [pool.submit(self._run_single_tool, tc, spiller) for tc in batch]
                    tool_messages.extend(f.result() for f in futures)
            else:
                for tc in batch:
                    tool_messages.append(self._run_single_tool(tc, spiller))
        return tool_messages

    def run_turn(self, messages: list[dict[str, Any]], max_steps: int = 20) -> str:
        strip_old_tool_outputs(messages)
        spiller = ToolOutputSpiller(self.config.workspace_dir / ".talos" / "tmp")

        try:
            for step in range(max_steps):
                if self.check_steering is not None:
                    steered = self.check_steering()
                    if steered:
                        messages.append({"role": "user", "content": steered})
                        self._emit("steering", {"content": steered})

                self._emit("thinking", {"step": step + 1})
                streamed_any = False

                def handle_delta(text: str) -> None:
                    nonlocal streamed_any
                    if not streamed_any:
                        streamed_any = True
                        self._emit("stream_start", {})
                    self._emit("text_delta", {"delta": text})

                reminder = self.context.build_reminder()
                payload = messages + [reminder] if reminder else messages
                try:
                    assistant_msg, usage = call_llm_stream(
                        self.client,
                        self.config.model,
                        payload,
                        tools=self.tool_schemas,
                        on_delta=handle_delta,
                    )
                except ContextOverflowError:
                    messages[:] = self.compact(messages)
                    reminder = self.context.build_reminder()
                    payload = messages + [reminder] if reminder else messages
                    assistant_msg, usage = call_llm_stream(
                        self.client,
                        self.config.model,
                        payload,
                        tools=self.tool_schemas,
                        on_delta=handle_delta,
                    )

                if streamed_any:
                    self._emit("stream_end", {"content": assistant_msg.get("content") or ""})

                self._emit("usage", {"usage": usage})

                if usage.prompt_tokens >= self.config.context_window * self.config.compact_threshold:
                    messages[:] = self.compact(messages)

                messages.append(assistant_msg)

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    content = assistant_msg.get("content") or ""
                    self._emit("assistant", {"content": content, "streamed": streamed_any})
                    return content

                messages.extend(self._execute_tool_batch(tool_calls, spiller))

            return "Error: max steps reached"
        finally:
            spiller.cleanup()


if __name__ == "__main__":
    def print_event(event_type: str, data: dict[str, Any]) -> None:
        if event_type == "tool_call":
            print(f"[tool_call] {data['name']}({data['arguments']})")
        elif event_type == "tool_result":
            preview = data["result"][:200]
            print(f"[tool_result] {data['name']}: {preview}")
        elif event_type == "usage":
            print(f"[usage] {data['usage'].format_summary()}")

    agent = Agent(AgentConfig.from_env(), on_event=print_event)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful coding assistant."},
    ]

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input.strip():
            continue

        messages.append({"role": "user", "content": user_input})
        reply = agent.run_turn(messages)
        print(f"\nAssistant: {reply}\n")
