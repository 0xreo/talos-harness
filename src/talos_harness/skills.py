from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Skill:
    name: str
    description: str
    path: Path


def _parse_frontmatter(text: str) -> dict[str, Any]:
    if not text.startswith("---"):
        return {}

    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}

    try:
        data = yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return {}

    return data if isinstance(data, dict) else {}


def discover_skills(
    workspace_dir: Path,
    extra_dirs: list[Path] | None = None,
) -> dict[str, Skill]:
    dirs = [
        Path.home() / ".agents" / "skills",
        workspace_dir / ".agents" / "skills",
        *(extra_dirs or []),
    ]

    skills: dict[str, Skill] = {}
    for directory in dirs:
        if not directory.is_dir():
            continue

        for skill_file in directory.glob("*/SKILL.md"):
            meta = _parse_frontmatter(skill_file.read_text(encoding="utf-8", errors="replace"))
            name = meta.get("name")
            description = meta.get("description")
            if isinstance(name, str) and isinstance(description, str) and name and description:
                skills[name] = Skill(name=name, description=description, path=skill_file)

    return skills


def build_skills_prompt(skills: dict[str, Skill]) -> str:
    if not skills:
        return ""

    lines = [
        "You have skills available. If a skill matches the user's request, "
        "call read_skill first and follow its instructions.",
        "",
    ]
    for s in skills.values():
        lines.append(f"- **{s.name}**: {s.description}")

    return "\n".join(lines)


def read_skill(name: str, skills: dict[str, Skill]) -> str:
    skill = skills.get(name)
    if skill is None:
        available = ", ".join(sorted(skills)) or "none"
        return f"Error: unknown skill '{name}'. Available: {available}"

    return skill.path.read_text(encoding="utf-8")
