import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class AgentConfig:
    api_key: str
    base_url: str
    model: str
    workspace_dir: Path = field(default_factory=Path.cwd)

    @classmethod
    def from_env(cls, workspace_dir: Path | None = None) -> "AgentConfig":
        global_env = Path.home() / ".talos" / ".env"
        if global_env.exists():
            load_dotenv(global_env)
        load_dotenv(override=True)

        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY is missing from environment")

        base_url = os.getenv("LLM_BASE_URL", "")
        model = os.getenv("LLM_MODEL", "")

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            workspace_dir=workspace_dir or Path.cwd(),
        )
