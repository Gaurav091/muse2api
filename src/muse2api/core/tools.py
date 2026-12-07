"""Emulated tool calling and workspace grounding facade for muse2api."""

from __future__ import annotations

import json
import re
from typing import Any

from ._tools_adapt import _adapt_tool_args, _normalize_tool_name, _safe_json_loads
from ._tools_constants import GIT_STATUS_SHORT, MUSE2API_ROOT, TRADING_FIRM_ROOT, is_refusal
from ._tools_fallback import _clean_git_command, _fallback_tool_from_refusal, _terminal_command
from ._tools_nudge import get_workspace_grounding, needs_tool_nudge
from ._tools_parser import (
    _build_call_entry,
    _calls_from_payload,
    _extract_from_blocks,
    _json_code_blocks,
    _xml_blocks,
)
from ._tools_prompt import format_tool_reminder, format_tools_prompt, tool_param_map
from ._tools_sanitize import sanitize_response_text, synthesize_tool_response

__all__ = [
    "GIT_STATUS_SHORT",
    "MUSE2API_ROOT",
    "TRADING_FIRM_ROOT",
    "_adapt_tool_args",
    "_bare_json_calls",
    "_build_call_entry",
    "_clean_git_command",
    "_embedded_json_calls",
    "_extract_from_blocks",
    "_fallback_tool_from_refusal",
    "_json_code_blocks",
    "_normalize_tool_name",
    "_safe_json_loads",
    "_terminal_command",
    "_xml_blocks",
    "extract_tool_calls",
    "format_tool_reminder",
    "format_tools_prompt",
    "get_workspace_grounding",
    "is_refusal",
    "needs_tool_nudge",
    "sanitize_response_text",
    "synthesize_tool_response",
    "tool_param_map",
]


def _bare_json_calls(
    text: str,
    available_tools: list[str] | None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]] | None:
    """Tool calls from a top-level JSON object or array, or None when not one."""
    stripped = text.strip()
    if not ((stripped.startswith("{") and stripped.endswith("}"))
            or (stripped.startswith("[") and stripped.endswith("]"))):
        return None
    payload = _safe_json_loads(stripped)
    if payload is None:
        return None
    calls = _calls_from_payload(payload, available_tools, tool_schemas=tool_schemas)
    return calls or None

def _embedded_json_calls(
    text: str,
    available_tools: list[str] | None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> tuple[list[dict[str, Any]], str | None] | None:
    """Extract JSON action objects/arrays rendered without ``` fences (e.g. DOM innerText)."""
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    kept: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        brace = text.find("{", pos)
        bracket = text.find("[", pos)
        candidates = [i for i in (brace, bracket) if i >= 0]
        if not candidates:
            kept.append(text[pos:])
            break
        idx = min(candidates)
        try:
            payload, end_idx = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            kept.append(text[pos:idx + 1])
            pos = idx + 1
            continue
        found = _calls_from_payload(payload, available_tools, tool_schemas=tool_schemas)
        if not found:
            kept.append(text[pos:end_idx])
            pos = end_idx
            continue
        prefix = text[pos:idx]
        # Strip rendered code-block label lines like "action\n" or "json\n" or "<tool_call>"
        prefix = re.sub(
            r"(?:^|\n)\s*(?:Copy\s+)?(?:action|json|<tool_call>)\s*$",
            "",
            prefix,
            flags=re.IGNORECASE,
        )
        kept.append(prefix)
        calls.extend(found)
        pos = end_idx

    if not calls:
        return None
    remaining = re.sub(
        r"</?tool_call>|^\s*_call>\s*$",
        "",
        "".join(kept),
        flags=re.IGNORECASE | re.MULTILINE,
    ).strip() or None
    return calls, remaining



def extract_tool_calls(
    text: str,
    available_tools: list[str] | None = None,
    user_query: str = "",
    tool_schemas: dict[str, set[str]] | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Parse tool calls from model output, with optional fallback synthesis on refusal."""
    if not text:
        return None, text

    found = _extract_from_blocks(text, available_tools, tool_schemas=tool_schemas)
    if found is not None:
        return found

    calls = _bare_json_calls(text, available_tools, tool_schemas=tool_schemas)
    if calls:
        return calls, None

    embedded = _embedded_json_calls(text, available_tools, tool_schemas=tool_schemas)
    if embedded is not None:
        return embedded

    if user_query and available_tools:
        fallback = _fallback_tool_from_refusal(
            text, user_query, available_tools, tool_schemas=tool_schemas,
        )
        if fallback:
            return fallback, None

    return None, text
