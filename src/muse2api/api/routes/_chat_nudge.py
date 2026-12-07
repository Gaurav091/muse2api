"""Tool-nudge retry and fallback helpers for chat completions."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, cast

from ...core.models import resolve_model
from ...core.prompt import flatten_messages, message_turns
from ...core.tools import (
    extract_tool_calls,
    is_refusal,
    needs_tool_nudge,
    tool_param_map,
)
from ...drivers.base import ChatRequest
from ...services.container import Services
from ..schemas import ChatCompletionRequest

log = logging.getLogger(__name__)

def _available_tool_names(body: ChatCompletionRequest) -> list[str]:
    return [t.get("function", t).get("name") for t in (body.tools or [])]


def _message_has_tool_run(m: Any) -> bool:
    """A message that either returned a tool result or requested tool calls."""
    return m.role == "tool" or bool(getattr(m, "tool_calls", None))


def _user_text_from_message(m: Any) -> str | None:
    """Plain text of a user message, or None when it carries none."""
    content = getattr(m, "content", None)
    text: str | None = None
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for p in cast(list[Any], content):
            if isinstance(p, dict):
                val = cast(dict[str, Any], p).get("text")
                if val is not None:
                    parts.append(str(val))
        text = " ".join(parts)
    if text is not None and "<system-reminder>" in text:
        text = re.sub(r"<system-reminder>[\s\S]*?</system-reminder>\s*", "", text).strip()
    return text


def _last_user_query_from_body(body: ChatCompletionRequest) -> str:
    has_tool_run = False
    for m in reversed(body.messages):
        if _message_has_tool_run(m):
            has_tool_run = True
        elif m.role == "user":
            if has_tool_run:
                return ""
            text = _user_text_from_message(m)
            if text is not None:
                return text
    return ""


async def _run_nudge_once(
    svc: Services,
    body: ChatCompletionRequest,
    request_hint: str | None,
    raw_msgs: list[dict[str, Any]],
    prior_reply: str,
    nudge: str,
    cancel: asyncio.Event | None,
) -> str:
    """Send one in-thread nudge turn to Muse and return its raw text."""
    spec = resolve_model(body.model, "chat")
    nudged_msgs = raw_msgs + [
        {"role": "assistant", "content": prior_reply},
        {"role": "user", "content": nudge},
    ]
    nudged_flat = flatten_messages(nudged_msgs, tools=body.tools)
    req = ChatRequest(
        prompt=nudged_flat.text or nudge,
        model=spec.id,
        images=[],
        timeout=svc.settings.chat_timeout,
        first_token_timeout=svc.settings.first_token_timeout,
        conversation_hint=request_hint,
        turns=message_turns(raw_msgs),
        cancel=cancel or asyncio.Event(),
    )
    return "".join([d async for d in svc.gateway.chat_stream(req)])


def _latest_user_text(body: ChatCompletionRequest) -> str:
    """Return the most recent non-empty user message text, even after tool turns."""
    for m in reversed(body.messages):
        if m.role == "user":
            text = _user_text_from_message(m)
            if text:
                return text
    return ""


def _parse_tool_args(fn: dict[str, Any]) -> tuple[str, str]:
    """Parse tool name and target from a function dict.

    Returns: (name_lower, normalized_target) or (\"\", \"\") when unavailable.
    """
    name = str(fn.get("name", "")).lower()
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except (TypeError, ValueError):
        args = {}
    target = str(
        args.get("file_path")
        or args.get("filePath")
        or args.get("path")
        or args.get("command")
        or "",
    ).strip()
    return name, target


def _already_called_keys(raw_msgs: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Return (tool_name_lower, normalized_target) pairs already run in the current turn."""
    seen: set[tuple[str, str]] = set()
    for m in reversed(raw_msgs):
        if m.get("role") == "user":
            break
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name, target = _parse_tool_args(fn)
            if name and target:
                seen.add((name, target))
    return seen


def _is_duplicate_fallback(
    calls: list[dict[str, Any]], seen: set[tuple[str, str]],
) -> bool:
    """True when every synthesized call repeats one already executed this turn."""
    if not seen:
        return False
    for tc in calls:
        name, target = _parse_tool_args(tc.get("function") or {})
        if (name, target) not in seen:
            return False
    return True


def _fallback_from_candidates(
    candidates: tuple[str, ...],
    tool_names: list[str],
    effective_q: str,
    raw_msgs: list[dict[str, Any]] | None = None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> tuple[list[dict[str, Any]], str | None, str] | None:
    """Try synthesizing non-duplicate fallback tool calls from candidate responses."""
    if not effective_q:
        return None
    seen = _already_called_keys(raw_msgs or [])
    for candidate in candidates:
        calls, rem = extract_tool_calls(
            candidate, tool_names, user_query=effective_q, tool_schemas=tool_schemas,
        )
        if calls and not _is_duplicate_fallback(calls, seen):
            return calls, rem, candidate
    return None


async def _try_tool_nudge(
    svc: Services,
    body: ChatCompletionRequest,
    request_hint: str | None,
    produced: str,
    user_q: str,
    cancel: asyncio.Event | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None, str]:
    """If Muse promised a tool call, refused, or faked an edit in prose, nudge in-thread."""
    raw_msgs = [m.model_dump() for m in body.messages]
    tool_names = _available_tool_names(body)
    schemas = tool_param_map(body.tools)
    nudge = needs_tool_nudge(produced, raw_msgs, tool_names)
    if not nudge:
        return None, None, produced

    log.info("tool_nudge triggered (produced len=%d)", len(produced))
    nudged_text = await _run_nudge_once(svc, body, request_hint, raw_msgs, produced, nudge, cancel)

    calls, remaining = extract_tool_calls(
        nudged_text, tool_names, user_query=user_q, tool_schemas=schemas,
    )
    if calls:
        return calls, remaining, nudged_text

    seen = _already_called_keys(raw_msgs)
    if seen and nudged_text.strip() and not is_refusal(nudged_text):
        return None, None, nudged_text

    if not (seen and is_refusal(nudged_text)):
        if retry_nudge := needs_tool_nudge(nudged_text, raw_msgs, tool_names):
            log.info("tool_nudge retry after incomplete turn (len=%d)", len(nudged_text))
            nudged_text = await _run_nudge_once(
                svc, body, request_hint, raw_msgs, nudged_text, retry_nudge, cancel,
            )
            calls, remaining = extract_tool_calls(
                nudged_text, tool_names, user_query=user_q, tool_schemas=schemas,
            )
            if calls:
                return calls, remaining, nudged_text

    fb = _fallback_from_candidates(
        (nudged_text, produced), tool_names, user_q or _latest_user_text(body),
        raw_msgs, tool_schemas=schemas,
    )
    if fb is not None:
        return fb

    if nudged_text.strip() and not is_refusal(nudged_text):
        return None, None, nudged_text

    return None, None, produced

