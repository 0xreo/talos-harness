import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import yaml


def check_file_diagnostics(path: Path) -> str | None:
    return check_files_diagnostics([path]).get(path)


def check_files_diagnostics(paths: list[Path]) -> dict[Path, str]:
    """Batch-check multiple edited files, running a single ruff invocation across all valid .py files."""
    per_file_errors: dict[Path, list[str]] = {}
    py_for_ruff: list[Path] = []

    for path in paths:
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        errs: list[str] = []
        if suffix == ".py":
            try:
                compile(text, str(path), "exec")
            except SyntaxError as e:
                errs.append(f"SyntaxError line {e.lineno}, col {e.offset}: {e.msg}")
            else:
                py_for_ruff.append(path)
        elif suffix == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as e:
                errs.append(f"JSONDecodeError line {e.lineno}, col {e.colno}: {e.msg}")
        elif suffix == ".toml":
            try:
                tomllib.loads(text)
            except tomllib.TOMLDecodeError as e:
                errs.append(f"TOMLDecodeError: {e}")
        elif suffix in (".yaml", ".yml"):
            try:
                yaml.safe_load(text)
            except yaml.YAMLError as e:
                errs.append(f"YAMLError: {e}")
        if errs:
            per_file_errors[path] = errs

    if py_for_ruff:
        ruff_exe = shutil.which("ruff")
        if ruff_exe:
            try:
                res = subprocess.run(
                    [ruff_exe, "check", "--select", "F,E9", "--output-format=concise", "--no-fix", *(str(p) for p in py_for_ruff)],
                    capture_output=True,
                    text=True,
                    timeout=2.5,
                )
                if res.returncode != 0 and res.stdout.strip():
                    by_resolved = {str(p.resolve()): p for p in py_for_ruff}
                    for ln in res.stdout.strip().splitlines():
                        matched = next((p for rstr, p in by_resolved.items() if ln.startswith(rstr) or p.name in ln), py_for_ruff[0])
                        bucket = per_file_errors.setdefault(matched, [])
                        if len(bucket) < 8:
                            bucket.append(ln)
            except (subprocess.SubprocessError, OSError):
                pass

    return {
        p: "[Diagnostics]:\n" + "\n".join(f"  {err}" for err in errs)
        for p, errs in per_file_errors.items()
        if errs
    }
