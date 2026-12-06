import json
from collections.abc import Callable
from typing import Any

from talos_harness.config import AgentConfig
from talos_harness.llm import call_llm, create_client
from talos_harness.tools import Tool, create_default_tools


class Agent:
    def __init__(
        self,
        config: AgentConfig,
        extra_tools: list[Tool] | None = None,
        extra_system_prompt: str = "",
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        check_steering: Callable[[], str | None] | None = None,
    ) -> None:
        self.config = config
        self.extra_system_prompt = extra_system_prompt
        self.on_event = on_event
        self.check_steering = check_steering
        self.client = create_client(config)

        all_tools = create_default_tools(config.workspace_dir) + (extra_tools or [])
        self.tools: dict[str, Tool] = {t.name: t for t in all_tools}
        self.tool_schemas = [t.to_openai_schema() for t in self.tools.values()]

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event_type, data)

    def run_turn(self, messages: list[dict[str, Any]], max_steps: int = 20) -> str:
        for _ in range(max_steps):
            if self.check_steering is not None:
                steered = self.check_steering()
                if steered:
                    messages.append({"role": "user", "content": steered})
                    self._emit("steering", {"content": steered})

            message, usage = call_llm(
                self.client,
                self.config.model,
                messages,
                tools=self.tool_schemas,
            )
            self._emit("usage", {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "cached_tokens": usage.cached_tokens,
            })

            messages.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                content = message.content or ""
                self._emit("assistant", {"content": content})
                return content

            for tc in message.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    args = {}
                    result = f"Error: invalid JSON arguments: {e}"
                else:
                    self._emit("tool_call", {"name": name, "arguments": args})
                    tool = self.tools.get(name)
                    if tool is None:
                        result = f"Error: unknown tool '{name}'"
                    else:
                        try:
                            result = tool.fn(**args)
                        except Exception as e:
                            result = f"Error running tool '{name}': {e}"

                self._emit("tool_result", {"name": name, "result": str(result)})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                })

        return "Error: max steps reached"


if __name__ == "__main__":
    def print_event(event_type: str, data: dict[str, Any]) -> None:
        if event_type == "tool_call":
            print(f"[tool_call] {data['name']}({data['arguments']})")
        elif event_type == "tool_result":
            preview = data["result"][:200]
            print(f"[tool_result] {data['name']}: {preview}")
        elif event_type == "usage":
            print(
                f"[usage] prompt={data['prompt_tokens']} "
                f"completion={data['completion_tokens']} "
                f"cached={data['cached_tokens']}"
            )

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
