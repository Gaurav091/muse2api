"""Code-block extraction and file-edit application helpers."""

import re
import subprocess
import sys
from pathlib import Path

from ._workspace_index import EXT_PY, MIN_CODE_LINES, UTF_8, get_default_workspace


def extract_code_block(text: str) -> str | None:
    """Extract code from python markdown block in text."""
    m = re.search(r"```(?:python|py)?[^\n]*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else None


# Edit-extraction patterns (kept at module scope for testability).
_RE_EDIT_BLOCK = re.compile(
    r"```(?:python|py)?[:\s]+([\w/\\-]+\.\w+)[^\S\r\n]*\n(.*?)```",
    re.DOTALL,
)
_RE_EDIT_FILE = re.compile(
    r"(?:###?\s*File:\s*|File:\s*|\*\*File\*\*:\s*)(`?[\w/\\-]+\.\w+`?)"
    r"[^\S\r\n]*\n+```(?:[\w-]+)?\n(.*?)```",
    re.DOTALL,
)
_RE_EDIT_SAVE = re.compile(r"(?:Save with:\s*)?/save\s+(`?[\w/\\-]+\.\w+`?)")
_RE_EDIT_PATH = re.compile(r"\b([\w/\\-]+\.(?:py|json|toml|yaml|md))\b")
_EDIT_INTENT_KEYWORDS = (
    "fix",
    "edit",
    "save",
    "update",
    "patch",
    "refactor",
    "rewrite",
    "correct",
    "replace",
    "add",
    "implement",
    "todo",
)


def _collect_simple_matches(
    regex: re.Pattern, reply: str, seen_targets: set[str], *, strip_ticks: bool = False
) -> list[tuple[str, str]]:
    """Collect non-duplicate (target, code) matches from a regex over reply."""
    out: list[tuple[str, str]] = []
    for m in regex.finditer(reply):
        tgt = m.group(1).strip()
        if strip_ticks:
            tgt = tgt.strip("`*")
        code = m.group(2).strip()
        if tgt and code and tgt not in seen_targets:
            seen_targets.add(tgt)
            out.append((tgt, code))
    return out


def _resolve_fallback_target(prompt: str, reply: str, paths: list[Path] | None) -> str | None:
    """Resolve the single target file for the fallback extraction pattern."""
    py_matches = _RE_EDIT_PATH.findall(f"{prompt} {reply}")
    valid_py = [f for f in py_matches if _is_editable_py_path(f)]
    if valid_py:
        return valid_py[0]
    if paths:
        file_paths = [p for p in paths if p.is_file()]
        if len(file_paths) == 1:
            return str(file_paths[0])
    return None


def _is_editable_py_path(path: str) -> bool:
    """A path that names a real file (not a language tag)."""
    return not path.startswith("python") and ("/" in path or path.endswith(EXT_PY))


def _collect_save_match(reply: str, seen_targets: set[str]) -> list[tuple[str, str]]:
    """Edits from a ``/save <path>`` marker plus the following code block."""
    save_match = _RE_EDIT_SAVE.search(reply)
    if not save_match:
        return []
    tgt = save_match.group(1).strip().strip("`*")
    code = extract_code_block(reply)
    if tgt and code and tgt not in seen_targets:
        seen_targets.add(tgt)
        return [(tgt, code)]
    return []


def _has_edit_intent(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(word in lowered for word in _EDIT_INTENT_KEYWORDS)


def _collect_fallback_edit(
    reply: str, prompt: str, paths: list[Path] | None, seen_targets: set[str]
) -> list[tuple[str, str]]:
    """One edit when a single target file was requested and a code block exists."""
    code = extract_code_block(reply)
    if not code or len(code.splitlines()) < MIN_CODE_LINES:
        return []
    target_file = _resolve_fallback_target(prompt, reply, paths)
    if target_file and target_file not in seen_targets and _has_edit_intent(prompt):
        seen_targets.add(target_file)
        return [(target_file, code)]
    return []


def extract_file_edits(
    reply: str,
    prompt: str = "",
    paths: list[Path] | None = None,
) -> list[tuple[str, str]]:
    """Extract (file_path, code) pairs from assistant reply."""
    edits: list[tuple[str, str]] = []
    seen_targets: set[str] = set()

    # Pattern 1: ```python:path/to/file.ext or ```python path/to/file.ext
    edits += _collect_simple_matches(_RE_EDIT_BLOCK, reply, seen_targets)

    # Pattern 2: ### File: path/to/file.ext or File: path/to/file.ext before code block
    edits += _collect_simple_matches(_RE_EDIT_FILE, reply, seen_targets, strip_ticks=True)

    # Pattern 3: Save with: /save path/to/file.ext or /save path/to/file.ext in text
    edits += _collect_save_match(reply, seen_targets)

    # Pattern 4: Fallback if single target file was requested in prompt or passed in paths
    if not edits:
        edits += _collect_fallback_edit(reply, prompt, paths, seen_targets)

    return edits


def save_code_to_file(path_str: str, code: str) -> tuple[bool, str]:
    """Write code to file, strip prohibited annotations, and verify with py_compile."""
    p = Path(path_str.strip())
    if not p.is_absolute():
        p = getattr(sys.modules.get("muse2api.workspace.workspace_helper"), "get_default_workspace", get_default_workspace)() / p

    if p.suffix == EXT_PY:
        code = re.sub(
            r"^[ \t]*from\s+__future__\s+import\s+annotations[^\n]*\n?",
            "",
            code,
            flags=re.MULTILINE,
        )

    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding=UTF_8)
    except OSError as e:
        return False, str(e)

    if p.suffix == EXT_PY:
        res = subprocess.run(
            [sys.executable, "-m", "py_compile", str(p)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return False, f"Syntax error in {p.name}: {res.stderr}"

    return True, f"Saved successfully to {p}"
