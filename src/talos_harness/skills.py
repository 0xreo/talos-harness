from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from talos_harness.logs import get_logger

_log = get_logger("skills")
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
    except Exception as e:
        _log.warning("Failed parsing skill %s: %s", skill_md_path, e)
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

    def _copy_no_symlinks(self, src: Path, dest: Path) -> None:
        src_root = src.resolve()
        for entry in [src, *src.rglob("*")]:
            if entry.is_symlink() or not entry.resolve().is_relative_to(src_root):
                raise ValueError(f"Symlink or path escape detected in skill source: {entry}")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, symlinks=True)

    def _safe_dest(self, name: str) -> Path:
        if not name or name in (".", "..") or "/" in name or "\\" in name or Path(name).is_absolute():
            raise ValueError(f"Unsafe skill name: {name!r}")
        base = self.global_dir.resolve()
        dest = (base / name).resolve()
        if not dest.is_relative_to(base) or dest == base:
            raise ValueError(f"Skill destination escapes skills directory: {name!r}")
        return dest

    def install_from_git(self, repo_url: str, skill_name: str | None = None) -> str:
        clean_url = repo_url.strip()
        if not clean_url or clean_url.startswith("-"):
            return f"Error: invalid repository URL '{repo_url}'."
        if "://" in clean_url and not clean_url.startswith("https://"):
            return "Error: only https:// repository URLs or owner/repo shorthands are supported."
        if skill_name is not None:
            try:
                self._safe_dest(skill_name)
            except ValueError as e:
                return f"Error: {e}"

        self.global_dir.mkdir(parents=True, exist_ok=True)
        try:
            if not clean_url.startswith("https://"):
                clean_url = f"https://github.com/{clean_url}.git"

            with tempfile.TemporaryDirectory(dir=self.global_dir, prefix="_tmp_clone_") as tmp_str:
                temp_dir = Path(tmp_str)
                subprocess.run(
                    ["git", "clone", "--depth", "1", "--", clean_url, str(temp_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                )

                temp_root = temp_dir.resolve()
                installed: list[str] = []
                if skill_name:
                    candidates = [temp_dir / skill_name, temp_dir / "skills" / skill_name]
                    target = next(
                        (
                            c for c in candidates
                            if not c.is_symlink()
                            and c.resolve().is_relative_to(temp_root)
                            and (c / "SKILL.md").is_file()
                            and not (c / "SKILL.md").is_symlink()
                        ),
                        None,
                    )
                    if target is None:
                        return f"Error: Could not find skill '{skill_name}' in repository."
                    dest = self._safe_dest(skill_name)
                    self._copy_no_symlinks(target, dest)
                    installed.append(skill_name)
                else:
                    repo_slug = clean_url.rstrip("/").removesuffix(".git").split("/")[-1]
                    for md in temp_dir.glob("**/SKILL.md"):
                        if md.is_symlink():
                            continue
                        folder = md.parent
                        if folder.is_symlink() or not folder.resolve().is_relative_to(temp_root):
                            continue
                        if folder.resolve() == temp_root:
                            parsed = parse_skill_file(md)
                            target_name = parsed.name if parsed and parsed.name else repo_slug
                        else:
                            target_name = folder.name
                        dest = self._safe_dest(target_name)
                        self._copy_no_symlinks(folder, dest)
                        installed.append(target_name)

            self.reload()
            if not installed:
                return "No SKILL.md files found in repository."
            return f"Successfully installed skills: {', '.join(installed)}"
        except Exception as e:
            return f"Installation failed: {e}"
