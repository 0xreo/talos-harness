import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

from talos_harness.auth import get_credential
from talos_harness.compact import compact_messages
from talos_harness.config import AgentConfig
from talos_harness.context import ContextManager
from talos_harness.history import ToolOutputSpiller, strip_old_tool_outputs
from talos_harness.llm import ContextOverflowError, call_llm_stream, create_client
from talos_harness.permissions import PermissionManager
from talos_harness.providers import PROVIDERS
from talos_harness.sandbox import detect_backend, detect_shell, format_env_context
from talos_harness.skills import SkillManager
from talos_harness.subagent import run_subagent
from talos_harness.todos import TodoManager
from talos_harness.tools import (
    Tool,
    create_default_tools,
    create_read_skill_tool,
    create_task_tool,
    create_todo_tool,
)


@dataclass
class ToolTelemetry:
    name: str
    duration_ms: float
    error: bool = False


@dataclass
class StepTelemetry:
    step_idx: int
    llm_ttft_s: float
    llm_total_s: float
    prompt_tokens: int
    completion_tokens: int
    tools: list[ToolTelemetry] = field(default_factory=list)


@dataclass
class TurnTelemetry:
    total_time_s: float
    llm_time_s: float
    tool_time_s: float
    total_llm_calls: int
    total_tool_calls: int
    final_prompt_tokens: int
    steps: list[StepTelemetry] = field(default_factory=list)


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
            "When the user asks you to inspect, compare, or research multiple components or directories, you MUST emit multiple task tool calls simultaneously in a single response so they execute in parallel."
        )
        base_prompt = f"{base_prompt}\n\n{format_env_context(config.workspace_dir, self.shell_info)}"
        if extra_system_prompt:
            base_prompt = f"{base_prompt}\n\n{extra_system_prompt}"

        self.skill_manager = SkillManager(config.workspace_dir, extra_dirs=extra_skill_dirs)
        self.skills = self.skill_manager.skills
        summary_prompt = self.skill_manager.get_summary_prompt()
        if summary_prompt:
            base_prompt = f"{base_prompt}\n\n{summary_prompt}"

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
        all_tools.append(create_read_skill_tool(self.skill_manager))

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

    def switch_model(self, provider_id: str, model_id: str) -> None:
        spec = PROVIDERS.get(provider_id)
        if spec:
            api_key = get_credential(provider_id)
            if not api_key:
                raise ValueError(
                    f"Provider {spec.name} is not connected. Use /connect to add your API key."
                )
            base_url = spec.base_url
            headers = spec.default_headers
            provider_name = spec.name
        elif provider_id == "custom":
            api_key = self.config.api_key
            base_url = self.config.base_url
            headers = {}
            provider_name = "Configured (.env)"
        else:
            raise ValueError(f"Unknown provider: {provider_id}")

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            default_headers=headers,
        )
        self.config.model = model_id
        self.config.provider = provider_id
        self._emit("model_switched", {"provider": provider_name, "model": model_id})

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
    ) -> tuple[dict[str, Any], ToolTelemetry]:
        tc_id = tc["id"]
        fn = tc["function"]
        name = fn["name"]
        t_start = time.perf_counter()
        has_error = False
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError as e:
            result = f"Error: invalid JSON arguments: {e}"
            has_error = True
        else:
            self._emit("tool_call", {"id": tc_id, "name": name, "arguments": args})
            tool = self.tools.get(name)
            if tool is None:
                result = f"Error: unknown tool '{name}'"
                has_error = True
            else:
                decision, reason = self.permissions.check(name, args)
                try:
                    if decision == "deny":
                        result = f"Permission denied: {reason}"
                        has_error = True
                    elif decision == "ask":
                        if self.approval_handler is None:
                            result = f"Permission denied (no approval handler configured): {reason}"
                            has_error = True
                        else:
                            choice = self.approval_handler(name, args, reason)
                            if choice == "always":
                                key = name if name != "bash" else str(args.get("command", "")).strip()
                                self.permissions.allow_for_session(key)
                            if choice in ("yes", "always"):
                                result = tool.fn(**args)
                            else:
                                result = "User denied permission to run this tool."
                                has_error = True
                    else:
                        result = tool.fn(**args)
                except Exception as e:
                    result = f"Error running tool '{name}': {e}"
                    has_error = True

        t_dur_ms = round((time.perf_counter() - t_start) * 1000, 1)
        capped = spiller.cap(str(result), name)
        self._emit("tool_result", {
            "id": tc_id,
            "name": name,
            "result": capped,
            "duration_ms": t_dur_ms,
        })
        msg = {
            "role": "tool",
            "tool_call_id": tc_id,
            "content": capped,
        }
        return msg, ToolTelemetry(name=name, duration_ms=t_dur_ms, error=has_error)

    def _execute_tool_batch(
        self,
        tool_calls: list[dict[str, Any]],
        spiller: ToolOutputSpiller,
    ) -> tuple[list[dict[str, Any]], list[ToolTelemetry]]:
        batches: list[tuple[bool, list[dict[str, Any]]]] = []
        for tc in tool_calls:
            safe = self._is_parallel_safe(tc)
            if safe and batches and batches[-1][0]:
                batches[-1][1].append(tc)
            else:
                batches.append((safe, [tc]))

        tool_messages: list[dict[str, Any]] = []
        tool_telemetries: list[ToolTelemetry] = []
        for is_parallel, batch in batches:
            if is_parallel and len(batch) > 1:
                with ThreadPoolExecutor(max_workers=min(8, len(batch))) as pool:
                    futures = [pool.submit(self._run_single_tool, tc, spiller) for tc in batch]
                    for f in futures:
                        msg, tel = f.result()
                        tool_messages.append(msg)
                        tool_telemetries.append(tel)
            else:
                for tc in batch:
                    msg, tel = self._run_single_tool(tc, spiller)
                    tool_messages.append(msg)
                    tool_telemetries.append(tel)
        return tool_messages, tool_telemetries

    def run_turn(self, messages: list[dict[str, Any]], max_steps: int = 20) -> str:
        strip_old_tool_outputs(messages)
        spiller = ToolOutputSpiller(self.config.workspace_dir / ".talos" / "tmp")
        turn_start = time.perf_counter()
        steps_telemetry: list[StepTelemetry] = []
        final_content = "Error: max steps reached"

        try:
            for step in range(max_steps):
                if self.check_steering is not None:
                    steered = self.check_steering()
                    if steered:
                        messages.append({"role": "user", "content": steered})
                        self._emit("steering", {"content": steered})

                self._emit("thinking", {"step": step + 1})
                llm_start = time.perf_counter()
                ttft_timestamp: float | None = None
                streamed_any = False

                def handle_delta(text: str) -> None:
                    nonlocal streamed_any, ttft_timestamp
                    if ttft_timestamp is None:
                        ttft_timestamp = time.perf_counter()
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

                llm_end = time.perf_counter()
                llm_duration = llm_end - llm_start
                ttft = (ttft_timestamp - llm_start) if ttft_timestamp else llm_duration

                if streamed_any:
                    self._emit("stream_end", {"content": assistant_msg.get("content") or ""})

                self._emit("usage", {"usage": usage})

                if usage.prompt_tokens >= self.config.context_window * self.config.compact_threshold:
                    messages[:] = self.compact(messages)

                messages.append(assistant_msg)

                step_rec = StepTelemetry(
                    step_idx=step + 1,
                    llm_ttft_s=round(ttft, 2),
                    llm_total_s=round(llm_duration, 2),
                    prompt_tokens=usage.prompt_tokens if usage else 0,
                    completion_tokens=usage.completion_tokens if usage else 0,
                )

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    steps_telemetry.append(step_rec)
                    final_content = assistant_msg.get("content") or ""
                    self._emit("assistant", {"content": final_content, "streamed": streamed_any})
                    break

                tool_msgs, step_tools_telemetry = self._execute_tool_batch(tool_calls, spiller)
                messages.extend(tool_msgs)
                step_rec.tools = step_tools_telemetry
                steps_telemetry.append(step_rec)

            turn_end = time.perf_counter()
            total_time = turn_end - turn_start
            total_llm_time = sum(s.llm_total_s for s in steps_telemetry)
            total_tool_time = sum(t.duration_ms for s in steps_telemetry for t in s.tools) / 1000.0
            total_tools_count = sum(len(s.tools) for s in steps_telemetry)

            turn_telemetry = TurnTelemetry(
                total_time_s=round(total_time, 2),
                llm_time_s=round(total_llm_time, 2),
                tool_time_s=round(total_tool_time, 2),
                total_llm_calls=len(steps_telemetry),
                total_tool_calls=total_tools_count,
                final_prompt_tokens=steps_telemetry[-1].prompt_tokens if steps_telemetry else 0,
                steps=steps_telemetry,
            )
            self._emit("turn_telemetry", {"telemetry": turn_telemetry})
            return final_content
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
