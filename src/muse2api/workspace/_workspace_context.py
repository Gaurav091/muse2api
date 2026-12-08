"""Git context, path collection, and formatted context assembly."""

import os
from pathlib import Path
from typing import Any

from ._workspace_index import (
    ALLOWED_CODE_EXTS,
    DEFAULT_MAX_CONTEXT_CHARS,
    FILE_CONTEXT_CAP,
    MAX_DIR_COLLECT_LIMIT,
    MAX_DISPLAYED_FILES,
    SMALL_FILE_CAP,
    SMALL_FILE_EXTS,
    UTF_8,
    _find_absolute_paths,
    _find_relative_paths,
    get_default_workspace,
)
from ._workspace_sisters import _resolve_sister_imports, get_git_context


def find_local_paths(
    text: str,
    base_dir: Path | None = None,
    history: list[dict[str, Any]] | None = None,
    max_files: int = 5,
    **kwargs: Any,
) -> list[Path]:
    """Extract file paths mentioned in the active user prompt (token-capped)."""
    _ = (history, kwargs)
    base = base_dir or get_default_workspace()
    found: list[Path] = [base]

    # Search paths only from the active user instruction, never assistant responses
    _find_absolute_paths(text, found)
    _find_relative_paths(text, base, found)
    _resolve_sister_imports(text, base, found)

    # Strictly cap total attached files to max_files (plus workspace root)
    if len(found) > max_files + 1:
        other_files = [p for p in found if p != base]
        found = [base] + other_files[:max_files]
    return found


def _collect_code_files(p: Path, limit: int = MAX_DIR_COLLECT_LIMIT) -> list[str]:
    """Walk directory and collect relative paths of code files (capped at limit)."""
    files: list[str] = []
    for root, dirs, fnames in os.walk(p):
        dirs[:] = [d for d in dirs if not _is_skipped_dir(d)]
        rel_root = Path(root).relative_to(p)
        _collect_from_dir(files, fnames, rel_root, ALLOWED_CODE_EXTS, limit)
        if len(files) >= limit:
            break
    return sorted(files)


def _collect_from_dir(
    files: list[str], fnames: list[str], rel_root: Path, allowed_exts: tuple[str, ...], limit: int
) -> None:
    """Collect code files from a single walked directory into ``files`` (capped)."""
    for f in fnames:
        if _is_code_file(f, allowed_exts):
            rel_path = rel_root / f if str(rel_root) != "." else Path(f)
            files.append(str(rel_path))
            if len(files) >= limit:
                break


def _is_skipped_dir(d: str) -> bool:
    """Return True if directory should be skipped during walk."""
    return d.startswith((".", "__pycache__", "venv", ".venv"))


def _is_code_file(f: str, allowed_exts: tuple[str, ...]) -> bool:
    """Return True if file should be included (not hidden, has code extension)."""
    return not f.startswith(".") and f.endswith(allowed_exts)


def _format_directory_block(p: Path, blocks: list[str], files: list[str]) -> None:
    """Append directory listing block to blocks."""
    blocks.extend(
        [
            f"\n[Verified Local Directory: {p}]",
            f"Contains {len(files)} visible code files:",
        ]
    )
    blocks.extend(f"  - {f}" for f in files[:MAX_DISPLAYED_FILES])
    if len(files) > MAX_DISPLAYED_FILES:
        blocks.append(f"  ... and {len(files) - MAX_DISPLAYED_FILES} more files.")


def _format_file_block(p: Path, max_chars: int, blocks: list[str]) -> None:
    """Append file content block to blocks."""
    try:
        content = p.read_text(encoding=UTF_8, errors="replace")
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n... [Truncated at {max_chars} characters]"
        blocks.extend(
            [
                f"\n--- LOCAL FILE: {p} ---",
                content,
                f"--- END FILE: {p} ---\n",
            ]
        )
    except OSError as e:
        blocks.append(f"\n[Error reading {p}: {e}]")


def build_context_for_paths(
    paths: list[Path],
    prompt: str = "",
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    *,
    tool_mode: bool = False,
) -> str:
    """Build a structured context block from local files or directories."""
    base = get_default_workspace(prompt)
    if tool_mode:
        blocks = [
            f"Target workspace root: {base}",
            "(All file/command actions are executed locally on disk by the client.)",
        ]
    else:
        blocks = [
            "[Autonomous Agent Mode Active — Direct Multi-Drive Host Access]",
            "Host: macOS",
            "Accessible Workspaces:",
            "- Main Drive: /Users/Gaurav_Batra/muse2api",
            "- D Drive: /Volumes/Drive D/Indian Firm/Ai-indian-trading-firm",
            f"Active Target Root: {base}",
            "You have direct write and edit access to the local codebase through the terminal bridge.",
            "When asked to fix bugs, refactor, implement features, or edit files:",
            "1. Always specify the relative target file path in your code block header or before it:",
            "   ```python:path/to/file.py",
            "   <full corrected file content or replacement>",
            "   ```",
            "   Or use: `### File: path/to/file.py` immediately followed by the code block.",
            "2. The bridge automatically writes your code directly to disk upon completion.",
            "   The user will immediately see the changes in their Git Source Control / Changes tab.",
            "3. NEVER say 'I cannot write directly to your Mac' or tell the "
            "user to manually run '/save'.",
            "   Confirm that the file has been edited on disk for the user to "
            "review in Source Control.",
            "4. CRITICAL REPOSITORY CODING RULES:",
            "   - STRICTLY PROHIBITED: `from __future__ import annotations` "
            "(deprecated in Python 3.14+).",
            "   - Hard cap: <= 250 lines per .py file.",
            "   - Zero floating-point equality (== or != against floats). "
            "Use thresholds or math.isclose.",
            "   - Flake8 compliance: max line length 100 characters.",
        ]
    if prompt:
        git_ctx = get_git_context(base, prompt)
        if git_ctx:
            blocks.append(git_ctx)

    seen_files: set[Path] = set()
    current_chars = sum(len(b) for b in blocks)
    for p in paths:
        if current_chars >= max_chars:
            break
        file_cap = min(FILE_CONTEXT_CAP, max_chars - current_chars)
        _append_path_context(p, blocks, seen_files, file_cap)
        current_chars = sum(len(b) for b in blocks)

    return "\n".join(blocks)


def _append_path_context(
    p: Path, blocks: list[str], seen_files: set[Path], max_chars: int
) -> None:
    """Append the formatted block for one path (directory or file)."""
    if p.is_dir():
        files = _collect_code_files(p)
        _format_directory_block(p, blocks, files)
    elif p.is_file() and p not in seen_files:
        seen_files.add(p)
        _format_file_block(p, max_chars, blocks)


def _append_small_file(f_p: Path, blocks: list[str], seen_files: set[Path]) -> None:
    """Attach a small code file to the context (12k char cap)."""
    if (
        f_p.is_file()
        and f_p.suffix in SMALL_FILE_EXTS
        and f_p not in seen_files
    ):
        seen_files.add(f_p)
        _format_file_block(f_p, SMALL_FILE_CAP, blocks)

