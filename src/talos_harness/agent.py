import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from talos_harness.auth import CredentialPool, _atomic_write_text, get_credential, save_last_model
from talos_harness.compact import compact_messages
from talos_harness.config import AgentConfig
from talos_harness.context import ContextManager, load_project_instructions
from talos_harness.history import ToolOutputSpiller, strip_old_tool_outputs, sweep_expired_spills
from talos_harness.llm import CancelledError, ContextOverflowError, call_llm_stream, create_client
from talos_harness.mcp_client import McpManager
from talos_harness.permissions import EDIT_TOOLS, PermissionManager, execute_tool_with_policy
from talos_harness.providers import PROVIDERS, get_model_variants, lookup_context_window
from talos_harness.pty_shell import InteractiveShellManager
from talos_harness.sandbox import (
    BackgroundJobRegistry,
    detect_backend,
    detect_shell,
    format_env_context,
)
from talos_harness.session import rebase_checkpoints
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
    tool_wall_s: float = 0.0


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
        plan_approval_handler: Callable[[str, str, Path], tuple[str, str]] | None = None,
        session_id: str = "default",
    ) -> None:
        self.config = config
        self.permissions = permissions or PermissionManager(
            confirm_edits=config.confirm_edits,
            workspace_dir=config.workspace_dir,
            mode=config.mode,
        )
        if permissions is not None:
            self.permissions.set_mode(config.mode)
        self.approval_handler = approval_handler
        self.plan_approval_handler = plan_approval_handler
        self.session_id = session_id
        self._just_switched_to_build = False
        self.sandbox_backend = detect_backend() if sandbox_enabled else "disabled"
        self.shell_info = detect_shell(config.shell)
        self.on_event = on_event
        self.check_steering = check_steering
        self.credential_pool = CredentialPool()
        if config.provider and not config.api_key:
            pooled = self.credential_pool.next(config.provider)
            if pooled:
                config.api_key = pooled
        self.client = create_client(config)
        self._tool_pool = ThreadPoolExecutor(max_workers=8)
        self._compact_failures = 0
        self._last_compact_fail = 0.0
        sweep_expired_spills(config.workspace_dir / ".talos" / "tmp")

        base_prompt = (
            "You are a helpful coding assistant. "
            "Always read a file with read_file before editing it. "
            "Use glob to find files by pattern and grep to search file contents—prefer them over bash for code exploration. "
            "For large files, use read_file with offset and limit. "
            "Use str_replace for targeted edits to existing files, apply_patch for multi-file or multi-hunk edits, "
            "and write_file only for new files or full rewrites. "
            "For multi-step tasks (3+ steps), use write_todos to plan your work first. "
            "Keep at most one item in_progress at a time, and mark items done as soon as you finish them. "
            "For broad codebase exploration or multi-file research, use the task tool to delegate "
            "to a sub-agent so you keep your own context clean. "
            "Do not create a memory/ folder unless the user explicitly asks you to create such. "
            "When the user asks you to inspect, compare, or research multiple components or directories, you MUST emit multiple task tool calls simultaneously in a single response so they execute in parallel. "
            "Format multi-part answers cleanly with short sections, concise bullet points, and **bold** key phrases for readability."
        )
        base_prompt = f"{base_prompt}\n\n{format_env_context(config.workspace_dir, self.shell_info)}"
        proj_docs = load_project_instructions(config.workspace_dir)
        if proj_docs:
            base_prompt = f"{base_prompt}\n\n<project-instructions>\n{proj_docs}\n</project-instructions>"
        if extra_system_prompt:
            base_prompt = f"{base_prompt}\n\n{extra_system_prompt}"

        self._base_prompt = base_prompt
        self.skill_manager = SkillManager(config.workspace_dir, extra_dirs=extra_skill_dirs)
        self.skills = self.skill_manager.skills
        summary_prompt = self.skill_manager.get_summary_prompt()
        self.system_prompt = f"{base_prompt}\n\n{summary_prompt}" if summary_prompt else base_prompt
        self.todos = TodoManager()
        self.job_registry = BackgroundJobRegistry(config.workspace_dir / ".talos" / "tmp")
        self.pty_manager = InteractiveShellManager(config.workspace_dir, shell_pref=config.shell)
        self.mcp_manager = McpManager(config.workspace_dir, trust_handler=approval_handler)
        if self.permissions.mcp_manager is None:
            self.permissions.mcp_manager = self.mcp_manager
        self._cancel_event: threading.Event | None = None

        providers = [
            self.todos.format_for_context,
            self.job_registry.format_completed_for_context,
            self._mode_context_provider,
            *(extra_context_providers or []),
        ]
        self.context = ContextManager(config.workspace_dir, providers)

        all_tools = create_default_tools(
            config.workspace_dir,
            context=self.context,
            sandbox_enabled=sandbox_enabled,
            shell=self.shell_info,
            job_registry=self.job_registry,
            get_cancel_event=lambda: self._cancel_event,
        ) + (extra_tools or [])
        all_tools.append(
            create_todo_tool(
                self.todos,
                on_update=lambda items: self._emit("todos_updated", {"items": items}),
            )
        )
        all_tools.append(create_read_skill_tool(self.skill_manager))
        all_tools.extend([
            Tool(
                name="shell_start",
                description="Start a persistent interactive terminal session (REPL, watcher, debugger) and return shell_id.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Command to start."},
                        "yield_ms": {"type": "integer", "description": "Initial wait in ms (default 1500)."},
                    },
                    "required": ["command"],
                },
                fn=self.pty_manager.start,
            ),
            Tool(
                name="shell_input",
                description="Send input to or poll output from a running interactive shell session.",
                parameters={
                    "type": "object",
                    "properties": {
                        "shell_id": {"type": "string", "description": "The shell_id from shell_start."},
                        "chars": {"type": "string", "description": "Text/keys to send (include \\n for Enter)."},
                        "yield_ms": {"type": "integer", "description": "Wait in ms (default 1000)."},
                        "close": {"type": "boolean", "description": "Close and kill the shell session."},
                    },
                    "required": ["shell_id"],
                },
                fn=self.pty_manager.send_input,
            ),
        ])
        if self.mcp_manager.has_servers:
            all_tools.extend([
                Tool(
                    name="mcp_search",
                    description="Search configured MCP servers for external tools and parameter schemas.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Keyword to filter MCP tools."},
                        },
                        "required": ["query"],
                    },
                    fn=self.mcp_manager.search_tools,
                    read_only=True,
                ),
                Tool(
                    name="mcp_call",
                    description="Call an MCP tool discovered via mcp_search.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "server": {"type": "string", "description": "MCP server name."},
                            "tool": {"type": "string", "description": "Tool name."},
                            "arguments": {"type": "object", "description": "Tool JSON arguments."},
                        },
                        "required": ["server", "tool"],
                    },
                    fn=self.mcp_manager.call_tool,
                ),
            ])

        self.tools: dict[str, Tool] = {t.name: t for t in all_tools}
        task_tool = create_task_tool(
            lambda prompt: run_subagent(
                prompt=prompt,
                config=self.config,
                parent_tools=self.tools,
                permissions=self.permissions,
                approval_handler=self.approval_handler,
                on_event=self.on_event,
                client=self.client,
                cancel_event=self._cancel_event,
                rotate_key=self._rotate_key,
            )
        )
        self.tools[task_tool.name] = task_tool
        self.tools["exit_plan_mode"] = Tool(
            name="exit_plan_mode",
            description=(
                "Save the finalized implementation plan and request user approval to switch "
                "from Plan mode to Build mode."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short plan title."},
                    "plan": {"type": "string", "description": "Full markdown implementation plan."},
                },
                "required": ["title", "plan"],
            },
            fn=self._exit_plan_mode,
        )
        self.tool_schemas = self._active_tool_schemas()

    def _mode_context_provider(self) -> str | None:
        if self.config.mode == "plan":
            return (
                "ACTIVE MODE: PLAN (READ-ONLY). Explore the codebase, analyze architecture, "
                "and design a clear step-by-step plan. Do NOT attempt to modify workspace files "
                "or run mutating shell commands. When your plan is ready for user review and "
                "execution, call exit_plan_mode(title, plan)."
            )
        if self._just_switched_to_build:
            self._just_switched_to_build = False
            return (
                "MODE SWITCHED TO BUILD. Plan mode read-only restrictions are now lifted. "
                "You may edit files and run commands to implement the approved plan."
            )
        return None

    def _exit_plan_mode(self, title: str, plan: str) -> str:
        plans_dir = self.config.workspace_dir / ".talos" / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)
        safe_sid = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.session_id) or "default"
        plan_path = plans_dir / f"{safe_sid}.md"
        _atomic_write_text(plan_path, f"# {title.strip() or 'Implementation Plan'}\n\n{plan.strip()}\n")
        if self.plan_approval_handler is None:
            return f"Plan saved to {plan_path}. Awaiting user switch to Build mode."
        decision, feedback = self.plan_approval_handler(title, plan, plan_path)
        if decision == "approve_build":
            self.set_mode("build", confirm_edits=False)
            return "Plan approved by user. Mode switched to Build. Proceed with implementation."
        if decision == "approve_confirm":
            self.set_mode("build", confirm_edits=True)
            return "Plan approved with manual edit confirmation. Mode switched to Build."
        note = feedback.strip() or "Stay in Plan mode and refine the plan."
        return f"User requested revisions in Plan mode: {note}"

    def set_mode(self, mode: str, *, confirm_edits: bool | None = None) -> None:
        if mode not in ("build", "plan"):
            raise ValueError(f"Unsupported mode: {mode}")
        prev = self.config.mode
        self.config.mode = mode
        self.permissions.set_mode(mode)
        if confirm_edits is not None:
            self.config.confirm_edits = confirm_edits
            self.permissions.confirm_edits = confirm_edits
        if prev == "plan" and mode == "build":
            self._just_switched_to_build = True
        self.tool_schemas = self._active_tool_schemas()
        self._emit("mode_changed", {"mode": mode})

    def _active_tool_schemas(self) -> list[dict[str, Any]]:
        if self.config.mode == "plan":
            blocked = EDIT_TOOLS | {"shell_start", "shell_input"}
            return [t.to_openai_schema() for name, t in self.tools.items() if name not in blocked]
        return [t.to_openai_schema() for name, t in self.tools.items() if name != "exit_plan_mode"]

    def refresh_skills(self, messages: list[dict[str, Any]] | None = None) -> None:
        self.skill_manager.reload()
        self.skills = self.skill_manager.skills
        summary = self.skill_manager.get_summary_prompt()
        self.system_prompt = f"{self._base_prompt}\n\n{summary}" if summary else self._base_prompt
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = self.system_prompt

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event_type, data)

    def switch_model(self, provider_id: str, model_id: str) -> None:
        spec = PROVIDERS.get(provider_id)
        if spec:
            self.credential_pool.reload(provider_id)
            api_key = self.credential_pool.next(provider_id) or get_credential(provider_id)
            if not api_key:
                raise ValueError(
                    f"Provider {spec.name} is not connected. Use /connect to add your API key."
                )
            base_url = spec.base_url
            headers = dict(spec.default_headers)
            provider_name = spec.name
        elif provider_id == "custom":
            api_key = self.config.api_key
            base_url = self.config.base_url
            headers = {}
            provider_name = "Configured (env)"
        else:
            raise ValueError(f"Unknown provider: {provider_id}")

        self.config.api_key = api_key
        self.config.base_url = base_url
        self.config.default_headers = headers
        self.config.model = model_id
        self.config.provider = provider_id
        if self.config.thinking_variant and self.config.thinking_variant not in get_model_variants(
            provider_id, model_id
        ):
            self.config.thinking_variant = ""
        ctx_win = lookup_context_window(provider_id, model_id)
        if ctx_win:
            self.config.context_window = ctx_win

        self.client = create_client(self.config)
        save_last_model(provider_id, model_id)
        self._emit("model_switched", {"provider": provider_name, "model": model_id})

    @staticmethod
    def _drop_oldest_safe_turn(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(messages) <= 4:
            return messages
        for idx in range(2, len(messages)):
            if messages[idx].get("role") in ("user", "assistant"):
                return [messages[0], *messages[idx:]]
        return messages

    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._compact_failures >= 2:
            if time.monotonic() - self._last_compact_fail <= 300.0:
                return self._drop_oldest_safe_turn(messages)
            self._compact_failures = 0
        before = len(messages)
        try:
            new_messages, summary = compact_messages(
                self.client,
                self.config.model,
                messages,
                provider=self.config.provider,
            )
            self._compact_failures = 0
        except Exception:
            self._compact_failures += 1
            self._last_compact_fail = time.monotonic()
            dropped = self._drop_oldest_safe_turn(messages)
            if len(dropped) < len(messages):
                new_messages = dropped
                summary = ""
            else:
                raise
        self.context.reset()
        self._emit("compacted", {
            "before": before,
            "after": len(new_messages),
            "summary": summary,
        })
        return new_messages

    def close(self) -> None:
        self.pty_manager.kill_all()
        self.job_registry.kill_all()
        self.mcp_manager.close()
        self._tool_pool.shutdown(wait=False, cancel_futures=True)

    def _is_parallel_safe(self, tc: dict[str, Any]) -> bool:
        name = tc["function"]["name"]
        tool = self.tools.get(name)
        if tool is None:
            return False
        try:
            args = json.loads(tc["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            return False
        if not tool.read_only:
            if name == "mcp_call" and self.mcp_manager.is_read_only(
                str(args.get("server", "")), str(args.get("tool", ""))
            ):
                return True
            return False
        decision, _ = self.permissions.check(name, args)
        return decision == "allow"

    def _run_single_tool(
        self,
        tc: dict[str, Any],
        spiller: ToolOutputSpiller,
        emit_events: bool = True,
    ) -> tuple[dict[str, Any], ToolTelemetry]:
        tc_id = tc["id"]
        fn = tc["function"]
        name = fn["name"]
        t_start = time.perf_counter()
        raw_str, parsed_args, has_error = execute_tool_with_policy(
            tool_name=name,
            raw_arguments=fn.get("arguments"),
            tools=self.tools,
            permissions=self.permissions,
            approval_handler=self.approval_handler,
            on_before_run=(
                (lambda n, a: self._emit("tool_call", {"id": tc_id, "name": n, "arguments": a}))
                if emit_events
                else None
            ),
        )
        t_dur_ms = round((time.perf_counter() - t_start) * 1000, 1)
        image_payload: dict[str, Any] | None = None
        img_parts = raw_str.split(":", 3) if name == "read_file" and raw_str.startswith("__TALOS_IMAGE__:") else []
        if len(img_parts) == 4:
            _, mime, b64, img_path = img_parts
            capped = f"Loaded image '{img_path}' ({mime})."
            image_payload = {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Attached image from read_file({img_path}):"},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        else:
            capped = spiller.cap(raw_str, name)
        if emit_events:
            self._emit("tool_result", {
                "id": tc_id,
                "name": name,
                "result": capped,
                "duration_ms": t_dur_ms,
            })
        msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": tc_id,
            "content": capped,
        }
        if not emit_events:
            msg["_deferred_events"] = [
                ("tool_call", {"id": tc_id, "name": name, "arguments": parsed_args}),
                ("tool_result", {"id": tc_id, "name": name, "result": capped, "duration_ms": t_dur_ms}),
            ]
        if image_payload is not None:
            msg["_image_followup"] = image_payload
        return msg, ToolTelemetry(name=name, duration_ms=t_dur_ms, error=has_error)

    def _execute_tool_batch(
        self,
        tool_calls: list[dict[str, Any]],
        spiller: ToolOutputSpiller,
        prefetched: dict[str, Future[tuple[dict[str, Any], ToolTelemetry]]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[ToolTelemetry]]:
        batches: list[tuple[bool, list[dict[str, Any]]]] = []
        for tc in tool_calls:
            tc_id = tc.get("id", "")
            if prefetched and tc_id in prefetched:
                batches.append((True, [tc]))
                continue
            safe = self._is_parallel_safe(tc)
            if safe and batches and batches[-1][0]:
                batches[-1][1].append(tc)
            else:
                batches.append((safe, [tc]))

        tool_messages: list[dict[str, Any]] = []
        tool_telemetries: list[ToolTelemetry] = []
        for is_parallel, batch in batches:
            if len(batch) == 1 and prefetched and batch[0].get("id", "") in prefetched:
                msg, tel = prefetched[batch[0]["id"]].result()
                for ev_type, ev_data in msg.pop("_deferred_events", []):
                    self._emit(ev_type, ev_data)
                tool_messages.append(msg)
                tool_telemetries.append(tel)
            elif is_parallel and len(batch) > 1:
                futures = [self._tool_pool.submit(self._run_single_tool, tc, spiller) for tc in batch]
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

    def _rotate_key(self, status_code: int) -> str | None:
        if not self.config.provider:
            return None
        cur_key = str(self.client.api_key or "")
        if status_code == 401:
            self.credential_pool.report_auth_error(self.config.provider, cur_key)
        else:
            self.credential_pool.report_rate_limit(self.config.provider, cur_key)
        nxt = self.credential_pool.next(self.config.provider)
        if nxt:
            self.config.api_key = nxt
        return nxt

    def _invoke_step_llm(
        self,
        messages: list[dict[str, Any]],
        cancel_event: threading.Event | None,
        step_runner: "_StepStreamRunner",
        turn_checkpoints: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], Any]:
        def _on_retry(attempt: int, delay: float, reason: str) -> None:
            self._emit("retry", {"attempt": attempt, "delay_s": round(delay, 1), "reason": reason})

        reminder = self.context.build_reminder()
        payload = messages + [reminder] if reminder else messages
        try:
            return call_llm_stream(
                self.client,
                self.config.model,
                payload,
                tools=self._active_tool_schemas(),
                on_delta=step_runner.handle_delta,
                cancel_event=cancel_event,
                on_tool_call_ready=step_runner.on_tool_ready,
                provider=self.config.provider,
                on_retry=_on_retry,
                rotate_key=self._rotate_key,
                thinking_variant=self.config.thinking_variant,
            )
        except ContextOverflowError:
            step_runner.cancel_and_reset()
            old_len = len(messages)
            messages[:] = self.compact(messages)
            if turn_checkpoints is not None:
                turn_checkpoints[:] = rebase_checkpoints(old_len, messages, turn_checkpoints)
            reminder = self.context.build_reminder()
            payload = messages + [reminder] if reminder else messages
            return call_llm_stream(
                self.client,
                self.config.model,
                payload,
                tools=self._active_tool_schemas(),
                on_delta=step_runner.handle_delta,
                cancel_event=cancel_event,
                on_tool_call_ready=step_runner.on_tool_ready,
                provider=self.config.provider,
                on_retry=_on_retry,
                rotate_key=self._rotate_key,
                thinking_variant=self.config.thinking_variant,
            )

    def _finalize_turn_telemetry(self, turn_start: float, steps_telemetry: list[StepTelemetry]) -> None:
        total_time = time.perf_counter() - turn_start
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

    def run_turn(
        self,
        messages: list[dict[str, Any]],
        max_steps: int = 20,
        cancel_event: threading.Event | None = None,
        checkpoints: Any = None,
        step_trees: list[str] | None = None,
        turn_checkpoints: list[dict[str, Any]] | None = None,
    ) -> str:
        if not self.config.api_key or not self.config.model:
            msg = "No provider API key or model configured. Run /connect and /models first."
            self._emit("error", {"error": msg})
            return msg

        self._cancel_event = cancel_event
        strip_old_tool_outputs(messages)
        spiller = ToolOutputSpiller(self.config.workspace_dir / ".talos" / "tmp")
        turn_start = time.perf_counter()
        steps_telemetry: list[StepTelemetry] = []
        final_content = "Error: max steps reached"
        streamed_any = False

        try:
            for step in range(max_steps):
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Cancelled by user")
                if self.check_steering is not None:
                    if steered := self.check_steering():
                        messages.append({"role": "user", "content": steered})
                        self._emit("steering", {"content": steered})

                self._emit("thinking", {"step": step + 1})
                llm_start = time.perf_counter()
                streamed_any = False
                runner = _StepStreamRunner(self, spiller, llm_start)
                try:
                    try:
                        assistant_msg, usage = self._invoke_step_llm(
                            messages,
                            cancel_event,
                            runner,
                            turn_checkpoints=turn_checkpoints,
                        )
                    except CancelledError:
                        runner.pool_cancel = True
                        raise

                    streamed_any = runner.streamed_any
                    if self.config.provider and self.client.api_key:
                        self.credential_pool.report_success(self.config.provider, str(self.client.api_key))

                    llm_duration = time.perf_counter() - llm_start
                    ttft = (runner.ttft_timestamp - llm_start) if runner.ttft_timestamp else llm_duration
                    if streamed_any:
                        self._emit("stream_end", {"content": assistant_msg.get("content") or ""})
                    self._emit("usage", {"usage": usage})

                    if usage.prompt_tokens >= self.config.context_window * self.config.compact_threshold:
                        old_len = len(messages)
                        messages[:] = self.compact(messages)
                        if turn_checkpoints is not None:
                            turn_checkpoints[:] = rebase_checkpoints(old_len, messages, turn_checkpoints)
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

                    if (
                        self.config.mode != "plan"
                        and checkpoints is not None
                        and step_trees is not None
                        and checkpoints.is_safe_workspace()
                    ):
                        if any(not self._is_parallel_safe(tc) for tc in tool_calls):
                            if sha := checkpoints.snapshot():
                                step_trees.append(sha)

                    tool_msgs, step_tools_telemetry = self._execute_tool_batch(
                        tool_calls, spiller, prefetched=runner.prefetched
                    )
                    image_followups = [m.pop("_image_followup") for m in tool_msgs if "_image_followup" in m]
                finally:
                    runner.shutdown()

                messages.extend(tool_msgs)
                messages.extend(image_followups)
                step_rec.tools = step_tools_telemetry
                steps_telemetry.append(step_rec)

            if final_content == "Error: max steps reached":
                self._emit("error", {"error": final_content})
            self._finalize_turn_telemetry(turn_start, steps_telemetry)
            return final_content
        except CancelledError:
            if streamed_any:
                self._emit("stream_end", {"content": ""})
            return "[Cancelled by user]"
        finally:
            self._cancel_event = None


class _StepStreamRunner:
    """Holds per-step streaming delta state and parallel read-only prefetch pool."""

    def __init__(self, agent: Agent, spiller: ToolOutputSpiller, llm_start: float) -> None:
        self.agent = agent
        self.spiller = spiller
        self.llm_start = llm_start
        self.ttft_timestamp: float | None = None
        self.streamed_any = False
        self.prefetched: dict[str, Future[tuple[dict[str, Any], ToolTelemetry]]] = {}
        self.barrier_seen = False
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.pool_cancel = False

    def handle_delta(self, text: str) -> None:
        if self.ttft_timestamp is None:
            self.ttft_timestamp = time.perf_counter()
        if not self.streamed_any:
            self.streamed_any = True
            self.agent._emit("stream_start", {})
        self.agent._emit("text_delta", {"delta": text})

    def on_tool_ready(self, tc: dict[str, Any]) -> None:
        if self.barrier_seen:
            return
        if self.agent._is_parallel_safe(tc) and tc.get("id"):
            self.prefetched[tc["id"]] = self.pool.submit(
                self.agent._run_single_tool, tc, self.spiller, False
            )
        else:
            self.barrier_seen = True

    def cancel_and_reset(self) -> None:
        for fut in self.prefetched.values():
            fut.cancel()
        self.prefetched.clear()
        self.barrier_seen = False

    def shutdown(self) -> None:
        self.pool.shutdown(wait=not self.pool_cancel, cancel_futures=self.pool_cancel)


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
