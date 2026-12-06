"""Tool argument normalization and resilient JSON parsing."""

from __future__ import annotations

import json
import re
from typing import Any

from ._tools_constants import _ARG_KEY_RE
from ._tools_prompt import _pick_tool


def _normalize_tool_name(name: str, available_tools: list[str] | None) -> str | None:
    """Map tool name aliases bidirectionally (e.g. bash<->shell<->terminal) or check validity."""
    if not name:
        return None
    if not available_tools:
        return name
    return _pick_tool(available_tools, name)

def _adapt_cmd_args(norm_name: str, adapted: dict[str, Any]) -> dict[str, Any]:
    """Normalize shell/terminal argument names to `command`."""
    low = norm_name.lower()
    if low not in ("shell", "terminal", "bash", "sh") or "command" in adapted:
        return adapted
    for alt in ("cmd", "script", "code"):
        if isinstance(adapted.get(alt), str):
            adapted["command"] = adapted.pop(alt)
            break
    return adapted

def _adapt_path_args(norm_name: str, adapted: dict[str, Any]) -> dict[str, Any]:
    """Normalize read/write/edit argument names to `path`."""
    low = norm_name.lower()
    if low not in ("read", "read_file", "write", "write_file", "edit", "edit_file", "patch") or "path" in adapted:
        return adapted
    for alt in ("file_path", "filePath", "filepath", "file"):
        if isinstance(adapted.get(alt), str):
            adapted["path"] = adapted.pop(alt)
            break
    return adapted

def _adapt_edit_args(adapted: dict[str, Any]) -> dict[str, Any]:
    """Rename snake_case edit keys to camelCase."""
    for src, dst in (("old_string", "oldString"), ("new_string", "newString"),
                     ("replace_all", "replaceAll")):
        if dst not in adapted and src in adapted:
            adapted[dst] = adapted.pop(src)
    return adapted

def _adapt_patch_args(adapted: dict[str, Any]) -> dict[str, Any]:
    """Rename camelCase patch keys to snake_case."""
    for src, dst in (("oldString", "old_string"), ("newString", "new_string"),
                     ("replaceAll", "replace_all")):
        if dst not in adapted and src in adapted:
            adapted[dst] = adapted.pop(src)
    return adapted

def _adapt_search_files_args(adapted: dict[str, Any]) -> dict[str, Any]:
    """Rename `include` to `file_glob` for search_files."""
    if "file_glob" not in adapted and isinstance(adapted.get("include"), str):
        adapted["file_glob"] = adapted.pop("include")
    return adapted

def _adapt_grep_args(adapted: dict[str, Any]) -> dict[str, Any]:
    """Rename `file_glob` to `include` for grep."""
    if "include" not in adapted and isinstance(adapted.get("file_glob"), str):
        adapted["include"] = adapted.pop("file_glob")
    return adapted

def _adapt_string_args(norm_name: str, adapted: dict[str, Any]) -> dict[str, Any]:
    """Normalize edit (camelCase) vs patch (snake_case) and search_files/grep parameters."""
    low = norm_name.lower()
    if low in ("edit", "edit_file"):
        return _adapt_edit_args(adapted)
    if low == "patch":
        return _adapt_patch_args(adapted)
    if low == "search_files":
        return _adapt_search_files_args(adapted)
    if low == "grep":
        return _adapt_grep_args(adapted)
    return adapted

def _adapt_tool_args(norm_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Normalize common cross-harness argument names (e.g. file_path -> path, cmd -> command)."""
    adapted = dict(args)
    adapted = _adapt_cmd_args(norm_name, adapted)
    adapted = _adapt_path_args(norm_name, adapted)
    adapted = _adapt_string_args(norm_name, adapted)
    return adapted

def _unescape_loose_json_str(raw: str) -> str:
    """Best-effort unescape of a JSON string body recovered from malformed tool-call JSON."""
    return (
        raw.replace('\\"', '"')
        .replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
        .replace("\\\\", "\\")
    )

def _parse_loose_value(chunk: str) -> Any:
    """Coerce one raw JSON fragment into a typed value (string / JSON / raw)."""
    if chunk.startswith('"') and chunk.endswith('"') and len(chunk) >= 2:
        return _unescape_loose_json_str(chunk[1:-1])
    try:
        return json.loads(chunk, strict=False)
    except (ValueError, TypeError):
        return chunk

def _extract_loose_args(args_body: str) -> dict[str, Any] | None:
    """Parse a JSON object body whose string values may contain unescaped quotes/newlines."""
    matches = list(_ARG_KEY_RE.finditer(args_body))
    if not matches:
        return None
    out: dict[str, Any] = {}
    for idx, m in enumerate(matches):
        key = m.group(1)
        val_start = m.end()
        val_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(args_body)
        chunk = args_body[val_start:val_end].strip()
        if idx + 1 >= len(matches) and chunk.endswith("}"):
            chunk = chunk[:-1].rstrip()
        if chunk.endswith(","):
            chunk = chunk[:-1].rstrip()
        out[key] = _parse_loose_value(chunk)
    return out or None

def _repair_tool_call_json(text: str) -> dict[str, Any] | None:
    """Recover a single tool-call dict when code strings contain unescaped quotes/newlines."""
    m_name = re.search(r'"(?:name|action|tool)"\s*:\s*"([^"]+)"', text)
    if not m_name:
        return None
    m_args = re.search(r'"(?:arguments|args|input|parameters)"\s*:\s*\{', text)
    if not m_args:
        return None
    args_body = text[m_args.end() - 1:].strip()
    if args_body.endswith("}"):
        args_body = args_body[:-1].rstrip()
    parsed_args = _extract_loose_args(args_body)
    if parsed_args is None:
        return None
    return {"name": m_name.group(1), "arguments": parsed_args}

def _safe_json_loads(text: str) -> Any | None:
    """Parse JSON without raising; tolerates raw newlines and unescaped quotes in tool args."""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    try:
        return json.loads(text, strict=False)
    except (ValueError, TypeError):
        return _repair_tool_call_json(text)

