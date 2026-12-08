from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

GLOBAL_SKILLS_DIR = Path.home() / ".talos" / "skills"


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    body: str = ""


def parse_skill_file(skill_md_path: Path) -> Skill | None:
    if not skill_md_path.is_file():
        return None
    try:
        content = skill_md_path.read_text(encoding="utf-8", errors="replace")
        match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", content, re.DOTALL)
        if not match:
            return None

        frontmatter, body = match.group(1), match.group(2).strip()
        try:
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError:
            metadata = {}

        if not isinstance(metadata, dict):
            metadata = {}

        name = str(metadata.get("name") or skill_md_path.parent.name).strip()
        description = str(metadata.get("description") or "No description provided.").strip()
        return Skill(name=name, description=description, path=skill_md_path, body=body)
    except Exception:
        return None


class SkillManager:
    def __init__(
        self,
        workspace_dir: Path,
        global_dir: Path = GLOBAL_SKILLS_DIR,
        extra_dirs: list[Path] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.global_dir = global_dir
        self.extra_dirs = extra_dirs or []
        self.skills: dict[str, Skill] = {}
        self.reload()

    def reload(self) -> None:
        self.skills.clear()
        search_dirs = [
            self.global_dir,
            Path.home() / ".agents" / "skills",
            self.workspace_dir / ".skills",
            self.workspace_dir / ".talos" / "skills",
            self.workspace_dir / ".agents" / "skills",
            *self.extra_dirs,
        ]
        for base in search_dirs:
            if not base.is_dir():
                continue
            for skill_file in base.glob("*/SKILL.md"):
                skill = parse_skill_file(skill_file)
                if skill:
                    self.skills[skill.name] = skill

    def get_summary_prompt(self) -> str:
        if not self.skills:
            return ""
        lines = ["Available specialized skills (call tool `read_skill` to load full instructions):"]
        for name, s in self.skills.items():
            lines.append(f"- {name}: {s.description}")
        return "\n".join(lines)

    def read_skill(self, name: str) -> str:
        skill = self.skills.get(name)
        if not skill:
            available = ", ".join(sorted(self.skills)) or "none"
            return f"Error: Skill '{name}' not found. Available: {available}"
        return f"# Skill: {skill.name}\n\n{skill.body}"

    def install_from_git(self, repo_url: str, skill_name: str | None = None) -> str:
        self.global_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = self.global_dir / "_temp_clone"
        try:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

            if not repo_url.startswith("http"):
                repo_url = f"https://github.com/{repo_url}.git"

            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(temp_dir)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            installed: list[str] = []
            if skill_name:
                target = temp_dir / skill_name
                if not (target / "SKILL.md").exists():
                    target = temp_dir / "skills" / skill_name
                if not (target / "SKILL.md").exists():
                    return f"Error: Could not find skill '{skill_name}' in repository."
                dest = self.global_dir / skill_name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(target, dest)
                installed.append(skill_name)
            else:
                for md in temp_dir.glob("**/SKILL.md"):
                    folder = md.parent
                    dest = self.global_dir / folder.name
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(folder, dest)
                    installed.append(folder.name)

            self.reload()
            if not installed:
                return "No SKILL.md files found in repository."
            return f"Successfully installed skills: {', '.join(installed)}"
        except Exception as e:
            return f"Installation failed: {e}"
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)


def discover_skills(
    workspace_dir: Path,
    extra_dirs: list[Path] | None = None,
) -> dict[str, Skill]:
    return SkillManager(workspace_dir, extra_dirs=extra_dirs).skills


def build_skills_prompt(skills: dict[str, Skill]) -> str:
    if not skills:
        return ""
    lines = ["Available specialized skills (call tool `read_skill` to load full instructions):"]
    for name, s in skills.items():
        lines.append(f"- {name}: {s.description}")
    return "\n".join(lines)


def read_skill(name: str, skills: dict[str, Skill]) -> str:
    skill = skills.get(name)
    if skill is None:
        available = ", ".join(sorted(skills)) or "none"
        return f"Error: unknown skill '{name}'. Available: {available}"
    return skill.path.read_text(encoding="utf-8")
