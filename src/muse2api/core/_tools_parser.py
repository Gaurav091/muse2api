"""Tool-call block extraction from XML, fenced code, and embedded JSON."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable

from ._tools_adapt import _adapt_tool_args, _normalize_tool_name, _safe_json_loads
from ._tools_constants import (
    _ACTION_ARGS_KEYS,
    _ACTION_META_KEYS,
    _DICT_STR_ANY,
    _FENCE,
    _LIST_ANY,
    _XML_CLOSE,
    _XML_OPEN,
)


def _build_call_entry(
    name: str,
    args: Any,
    available_tools: list[str] | None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> dict[str, Any] | None:
    """Build an OpenAI-style tool-call entry, or None when the tool is unknown."""
    norm_name = _normalize_tool_name(name, available_tools)
    if not norm_name:
        return None

    if isinstance(args, dict):
        schema_keys = (tool_schemas or {}).get(norm_name)
        adapted = _adapt_tool_args(norm_name, cast(_DICT_STR_ANY, args), schema_keys=schema_keys)
        args_str = json.dumps(adapted, ensure_ascii=False)
    elif isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args or {})

    return {
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {
            "name": norm_name,
            "arguments": args_str,
        },
    }

def _extract_dict_entry(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a single action/tool dict ({name|action|tool, arguments|args|input|...})."""
    tool_name = next(
        (payload[k] for k in ("name", "action", "tool") if isinstance(payload.get(k), str)),
        None,
    )
    if not tool_name:
        return None
    for arg_k in _ACTION_ARGS_KEYS:
        if arg_k in payload:
            return {"name": tool_name, "arguments": payload[arg_k]}
    extra_args = {k: v for k, v in payload.items() if k not in _ACTION_META_KEYS}
    return {"name": tool_name, "arguments": extra_args}

def _single_tool_entry(payload: dict[str, Any]) -> list[dict[str, Any]] | None:
    """A single {name|action|tool, ...} payload, or None when it carries a batch list."""
    if isinstance(payload.get("tool_calls"), list) or isinstance(payload.get("actions"), list):
        return None
    entry = _extract_dict_entry(payload)
    return [entry] if entry is not None else None

def _entry_from_item(tc: Any) -> dict[str, Any] | None:
    """Normalize one tool-call item; None when it is not usable."""
    if not isinstance(tc, dict):
        return None
    return _extract_dict_entry(cast(_DICT_STR_ANY, tc))

def _tool_list_items(data: Any) -> list[Any]:
    """Coerce a payload into a list of tool-call items."""
    if isinstance(data, list):
        return cast(_LIST_ANY, data)
    if not isinstance(data, dict):
        return []
    payload = cast(_DICT_STR_ANY, data)
    for key in ("tool_calls", "actions"):
        raw_calls = payload.get(key)
        if isinstance(raw_calls, list):
            return cast(_LIST_ANY, raw_calls)
    return []

def _tool_entries(data: Any) -> list[dict[str, Any]]:
    """Normalize a parsed JSON payload into a list of {name, arguments} entries."""
    if isinstance(data, dict):
        single = _single_tool_entry(cast(_DICT_STR_ANY, data))
        if single is not None:
            return single
    return [
        entry
        for entry in (_entry_from_item(tc) for tc in _tool_list_items(data))
        if entry is not None
    ]

def _calls_from_payload(
    data: Any,
    available_tools: list[str] | None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for tc in _tool_entries(data):
        c = _build_call_entry(
            tc.get("name", ""), tc.get("arguments", {}), available_tools, tool_schemas=tool_schemas,
        )
        if c:
            calls.append(c)
    return calls

def _xml_blocks(text: str) -> list[tuple[int, int]]:
    """Non-overlapping spans of ``<tool_call>...</tool_call>`` blocks.

    Deterministic linear scan (``str.find``) instead of a lazy-DOTALL regex,
    which is O(n^2) on input with many unclosed tags (backtracking).
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        start = text.find(_XML_OPEN, pos)
        if start < 0:
            break
        end = text.find(_XML_CLOSE, start + len(_XML_OPEN))
        if end < 0:
            break
        spans.append((start, end + len(_XML_CLOSE)))
        pos = spans[-1][1]
    return spans

def _fence_lang_end(text: str, body_start: int) -> int:
    """Advance past an optional ```json / ```action language tag."""
    for lang in ("action", "json"):
        if text.startswith(lang, body_start):
            tag_end = body_start + len(lang)
            if tag_end >= len(text) or text[tag_end].isspace():
                return tag_end
    return body_start

def _json_code_blocks(text: str) -> list[tuple[int, int]]:
    """Non-overlapping spans of ```json / ```action blocks whose body is JSON."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        start = text.find(_FENCE, pos)
        if start < 0:
            break
        body_start = _fence_lang_end(text, start + len(_FENCE))
        end = text.find(_FENCE, body_start)
        if end < 0:
            break
        body = text[body_start:end].strip()
        if body.startswith(("{", "[")):
            spans.append((start, end + len(_FENCE)))
        pos = end + len(_FENCE)
    return spans

def _xml_content(text: str, start: int, end: int) -> str:
    return text[start + len(_XML_OPEN):end - len(_XML_CLOSE)].strip()

def _fence_content(text: str, start: int, end: int) -> str:
    inner = text[start + len(_FENCE):end - len(_FENCE)].strip()
    for lang in ("action", "json"):
        if inner.startswith(lang) and (len(inner) == len(lang) or inner[len(lang)].isspace()):
            return inner[len(lang):].lstrip()
    return inner

def _extract_blocks(
    locate: Callable[[str], list[tuple[int, int]]],
    content_at: Callable[[str, int, int], str],
    text: str,
    available_tools: list[str] | None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> tuple[list[dict[str, Any]], str] | None:
    """Parse every located block; return (calls, remaining) or None."""
    spans = locate(text)
    if not spans:
        return None
    calls: list[dict[str, Any]] = []
    remaining_parts: list[str] = []
    prev = 0
    for start, end in spans:
        payload = _safe_json_loads(content_at(text, start, end))
        if payload is not None:
            calls.extend(_calls_from_payload(payload, available_tools, tool_schemas=tool_schemas))
        remaining_parts.append(text[prev:start])
        prev = end
    remaining_parts.append(text[prev:])
    if not calls:
        return None
    return calls, "".join(remaining_parts).strip()

def _extract_from_blocks(
    text: str,
    available_tools: list[str] | None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None] | None:
    """Parse XML <tool_call> and markdown JSON blocks; return (calls, remaining) or None."""
    for locate, content_at in (
        (_xml_blocks, _xml_content),
        (_json_code_blocks, _fence_content),
    ):
        found = _extract_blocks(
            locate, content_at, text, available_tools, tool_schemas=tool_schemas,
        )
        if found is not None:
            calls, remaining = found
            return calls, remaining or None
    return None
