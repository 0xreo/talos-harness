from pathlib import Path

from talos_harness.context import ContextManager
from talos_harness.diagnostics import check_file_diagnostics, check_files_diagnostics
from talos_harness.path_utils import _format_diff_snippet, _resolve_path


def _normalize_quotes(s: str) -> str:
    return (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def _find_block_matches(content: str, old_str: str) -> tuple[list[tuple[int, int, str]], str]:
    """Return ([(start, end, indent_delta)], mode) using 4-tier matching on LF-normalized text."""
    if old_str in content:
        spans = []
        start = 0
        while True:
            idx = content.find(old_str, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(old_str), ""))
            start = idx + len(old_str)
        return spans, "exact"

    c_lines = content.splitlines(keepends=True)
    o_lines = old_str.splitlines()
    if not o_lines or len(o_lines) > len(c_lines):
        return [], "none"

    def _span_offsets(start_line: int, count: int) -> tuple[int, int]:
        s_off = sum(len(x) for x in c_lines[:start_line])
        e_off = s_off + sum(len(x) for x in c_lines[start_line : start_line + count])
        if not old_str.endswith("\n") and e_off > s_off and content[e_off - 1] == "\n":
            e_off -= 1
        return s_off, e_off

    # Tier 2: right-trimmed line match
    o_rtrim = [ln.rstrip() for ln in o_lines]
    spans = []
    for i in range(len(c_lines) - len(o_lines) + 1):
        cand = [c_lines[i + j].rstrip("\r\n").rstrip() for j in range(len(o_lines))]
        if cand == o_rtrim:
            s_off, e_off = _span_offsets(i, len(o_lines))
            spans.append((s_off, e_off, ""))
    if spans:
        return spans, "rtrim"

    # Tier 3: indent-flexible block match
    non_empty_o = [ln for ln in o_lines if ln.strip()]
    if non_empty_o:
        o_min_indent = min(len(ln) - len(ln.lstrip(" \t")) for ln in non_empty_o)
        o_dedent = [ln[o_min_indent:].rstrip() if ln.strip() else "" for ln in o_lines]
        spans = []
        for i in range(len(c_lines) - len(o_lines) + 1):
            raw_cand = [c_lines[i + j].rstrip("\r\n") for j in range(len(o_lines))]
            non_empty_c = [ln for ln in raw_cand if ln.strip()]
            if not non_empty_c:
                continue
            c_min_indent = min(len(ln) - len(ln.lstrip(" \t")) for ln in non_empty_c)
            c_dedent = [ln[c_min_indent:].rstrip() if ln.strip() else "" for ln in raw_cand]
            if c_dedent == o_dedent:
                indent_prefix = non_empty_c[0][:c_min_indent]
                s_off, e_off = _span_offsets(i, len(o_lines))
                spans.append((s_off, e_off, indent_prefix))
        if spans:
            return spans, "indent"

    # Tier 4: curly quotes + trailing whitespace
    o_norm = [_normalize_quotes(ln.rstrip()) for ln in o_lines]
    spans = []
    for i in range(len(c_lines) - len(o_lines) + 1):
        cand = [_normalize_quotes(c_lines[i + j].rstrip("\r\n").rstrip()) for j in range(len(o_lines))]
        if cand == o_norm:
            s_off, e_off = _span_offsets(i, len(o_lines))
            spans.append((s_off, e_off, ""))
    if spans:
        return spans, "quotes"

    return [], "none"


def _apply_indent_delta(new_str: str, indent_delta: str | None, old_str: str) -> str:
    if indent_delta is None:
        return new_str
    non_empty_o = [ln for ln in old_str.splitlines() if ln.strip()]
    o_min = min((len(ln) - len(ln.lstrip(" \t")) for ln in non_empty_o), default=0)
    out = []
    for ln in new_str.splitlines(keepends=True):
        if ln.strip():
            stripped = ln[o_min:] if len(ln) >= o_min and not ln[:o_min].strip() else ln.lstrip(" \t")
            out.append(indent_delta + stripped)
        else:
            out.append(ln)
    return "".join(out)


def str_replace(
    path: str,
    old_str: str,
    new_str: str,
    cwd: Path,
    allow_multi_edit: bool = False,
    context: ContextManager | None = None,
) -> str:
    target = _resolve_path(path, cwd, for_write=True)
    if not target.is_file():
        return f"Error: file not found: {path}"
    if context is not None:
        if err := context.assert_fresh(target):
            return err

    raw = target.read_bytes().decode("utf-8", errors="replace")
    uses_crlf = "\r\n" in raw
    content = raw.replace("\r\n", "\n")
    old_norm = old_str.replace("\r\n", "\n")
    new_norm = new_str.replace("\r\n", "\n")

    spans, mode = _find_block_matches(content, old_norm)
    count = len(spans)

    if count == 0:
        return f"Error: old_str not found in {path}."
    if count > 1 and not allow_multi_edit:
        line_nums = ", ".join(str(content[: s[0]].count("\n") + 1) for s in spans[:6])
        return (
            f"Error: old_str matched {count} times in {path} (lines {line_nums}). "
            "Include more surrounding lines to make it unique, or set allow_multi_edit=True."
        )

    parts: list[str] = []
    cursor = 0
    for s_off, e_off, delta in spans:
        parts.append(content[cursor:s_off])
        rep = _apply_indent_delta(new_norm, delta, old_norm) if mode == "indent" else new_norm
        parts.append(rep)
        cursor = e_off
    parts.append(content[cursor:])
    updated = "".join(parts)

    updated_bytes = (updated.replace("\n", "\r\n") if uses_crlf else updated).encode("utf-8")
    target.write_bytes(updated_bytes)
    if context is not None:
        context.record_file(target)
    suffix = f" ({mode} match)" if mode != "exact" else ""
    msg = f"Replaced {count} occurrence(s) in {path}{suffix}."
    diff = _format_diff_snippet(path, content, updated)
    diag = check_file_diagnostics(target)
    if diff:
        msg += diff
    if diag:
        msg += f"\n{diag}"
    return msg


def _parse_patch_ops(patch_text: str) -> list[tuple[str, str, list[str]]]:
    lines = patch_text.replace("\r\n", "\n").splitlines()
    if not lines or lines[0].strip() != "*** Begin Patch":
        return []

    ops: list[tuple[str, str, list[str]]] = []
    cur_op: str | None = None
    cur_path: str | None = None
    cur_body: list[str] = []

    for line in lines[1:]:
        if line.strip() == "*** End Patch":
            break
        if line.startswith("*** Update File: "):
            if cur_op and cur_path:
                ops.append((cur_op, cur_path, cur_body))
            cur_op, cur_path, cur_body = "update", line[17:].strip(), []
        elif line.startswith("*** Add File: "):
            if cur_op and cur_path:
                ops.append((cur_op, cur_path, cur_body))
            cur_op, cur_path, cur_body = "add", line[14:].strip(), []
        elif line.startswith("*** Delete File: "):
            if cur_op and cur_path:
                ops.append((cur_op, cur_path, cur_body))
            cur_op, cur_path, cur_body = "delete", line[17:].strip(), []
        elif cur_op is not None:
            cur_body.append(line)

    if cur_op and cur_path:
        ops.append((cur_op, cur_path, cur_body))
    return ops


def extract_patch_paths(patch_text: str) -> list[str]:
    """Extract all target file paths declared in an apply_patch payload."""
    return [rel_path for _, rel_path, _ in _parse_patch_ops(patch_text)]


def apply_patch(
    patch_text: str,
    cwd: Path,
    context: ContextManager | None = None,
) -> str:
    lines = patch_text.replace("\r\n", "\n").splitlines()
    if not lines or lines[0].strip() != "*** Begin Patch":
        return "Error: patch must start with '*** Begin Patch'."

    ops = _parse_patch_ops(patch_text)
    if not ops:
        return "Error: no file operations found in patch."

    planned_writes: list[tuple[Path, bytes | None, str]] = []
    for op, rel_path, body in ops:
        target = _resolve_path(rel_path, cwd, for_write=True)
        if op == "delete":
            if not target.is_file():
                return f"Error: file not found for delete: {rel_path}"
            if context is not None:
                if err := context.assert_fresh(target):
                    return err
            planned_writes.append((target, None, f"Deleted {rel_path}"))
            continue
        if op == "add":
            if target.exists():
                return f"Error: file already exists for add: {rel_path}"
            content_lines = [ln[1:] if ln.startswith("+") else ln for ln in body]
            new_text = "\n".join(content_lines) + ("\n" if content_lines else "")
            planned_writes.append((target, new_text.encode("utf-8"), f"Added {rel_path}"))
            continue

        if not target.is_file():
            return f"Error: file not found for update: {rel_path}"
        if context is not None:
            if err := context.assert_fresh(target):
                return err
        raw = target.read_bytes().decode("utf-8", errors="replace")
        uses_crlf = "\r\n" in raw
        updated = raw.replace("\r\n", "\n")

        hunks: list[list[str]] = []
        for ln in body:
            if ln.startswith("@@"):
                hunks.append([])
            else:
                if not hunks:
                    hunks.append([])
                hunks[-1].append(ln)

        search_pos = 0
        for hunk in hunks:
            old_lines: list[str] = []
            new_lines: list[str] = []
            for ln in hunk:
                if ln.startswith("-"):
                    old_lines.append(ln[1:])
                elif ln.startswith("+"):
                    new_lines.append(ln[1:])
                elif ln.startswith(" "):
                    old_lines.append(ln[1:])
                    new_lines.append(ln[1:])
                elif ln == "":
                    old_lines.append("")
                    new_lines.append("")
            old_block = "\n".join(old_lines)
            new_block = "\n".join(new_lines)
            if not old_block:
                continue
            spans, mode = _find_block_matches(updated[search_pos:], old_block)
            if len(spans) == 1:
                s_off, e_off, delta = spans[0]
                s_off += search_pos
                e_off += search_pos
            else:
                spans, mode = _find_block_matches(updated, old_block)
                if len(spans) != 1:
                    return f"Error: patch hunk in {rel_path} matched {len(spans)} times."
                s_off, e_off, delta = spans[0]
            rep = _apply_indent_delta(new_block, delta, old_block) if mode == "indent" else new_block
            updated = updated[:s_off] + rep + updated[e_off:]
            search_pos = s_off + len(rep)

        if uses_crlf:
            updated = updated.replace("\n", "\r\n")
        planned_writes.append((target, updated.encode("utf-8"), f"Updated {rel_path}"))

    summaries: list[str] = []
    written_targets: list[Path] = []
    for target, payload, label in planned_writes:
        if payload is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            if context is not None:
                context.record_file(target)
            written_targets.append(target)
        summaries.append(label)

    diags_map = check_files_diagnostics(written_targets)
    diags = [f"{t.name}: {diags_map[t]}" for t in written_targets if t in diags_map]

    res = "Applied patch:\n" + "\n".join(f"- {s}" for s in summaries)
    if diags:
        res += "\n" + "\n".join(diags)
    return res
