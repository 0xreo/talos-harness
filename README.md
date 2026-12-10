# talos-harness

Lightweight, fast Python agentic coding harness with a Textual TUI, Rich plain REPL, multi-provider model discovery, bare-git checkpoints, and barrier-aware parallel tool execution.

## Installation

```bash
uv sync
uv run talos
```

## Configuration

Connect providers interactively inside Talos via `/connect` and `/models` (credentials are saved to `~/.talos/auth.json`), or pass standard environment variables (`OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `CEREBRAS_API_KEY`, `GITHUB_TOKEN`, `ANTHROPIC_API_KEY`, or `LLM_API_KEY` + `LLM_BASE_URL` + `LLM_MODEL`).

## CLI Usage

```bash
talos                  # Launch Textual TUI
talos --plain          # Launch Rich + prompt_toolkit REPL
talos -r <session_id>  # Resume a saved session
talos -m <model>       # Override active model
talos -d <path>        # Set workspace directory
```

## Library Usage

```python
from talos_harness import Agent, AgentConfig

config = AgentConfig.from_env()
agent = Agent(config)
messages = [{"role": "system", "content": agent.system_prompt}]
messages.append({"role": "user", "content": "Summarize this repository."})
reply = agent.run_turn(messages)
print(reply)
```

## Architecture

- `agent.py` — Headless `Agent` loop, parallel read-only tool batching, telemetry
- `llm.py` — Streaming/non-streaming OpenAI-compatible client, retries, usage stats
- `tools.py` — `bash`, `read_file`, `glob`, `grep`, `write_file`, `str_replace`, `apply_patch`, `task`
- `permissions.py` & `sandbox.py` — Command/path policy and OS process sandboxing
- `checkpoints.py` & `session.py` — Shadow bare-git snapshots and JSON session persistence
- `tui/` — Multi-tab Textual interface (`app.py`, `widgets.py`, `modals.py`, `tabs.py`)
