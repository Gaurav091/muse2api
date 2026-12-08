"""Convert OpenAI-style message lists into a single prompt for the muse web chat.

muse.ai's web UI is a single text box, so multi-turn context and system prompts
are serialised into one message. Image parts are extracted separately so that
drivers can attach them as files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

from ._prompt_render import render_blocks
from ._tools_constants import _XML_OPEN
from .tools import (
    format_tool_reminder,
    format_tools_prompt,
    get_workspace_grounding,
)


@dataclass
class FlatPrompt:
    text: str
    images: list[str] = field(default_factory=list[str])
    """Image references (data URLs or http(s) URLs) found in the messages, in order."""


def _part_text(part: dict[str, Any]) -> str:
    """Plain text of a single content part (empty for non-text parts)."""
    if part.get("type") in ("text", "input_text", "output_text"):
        return part.get("text", "")
    return ""


def _part_image_ref(part: dict[str, Any]) -> list[str]:
    """Image reference URLs carried by a content part (empty when none)."""
    if part.get("type") not in ("image_url", "input_image"):
        return []
    ref = part.get("image_url")
    if isinstance(ref, dict):
        ref = cast(dict[str, Any], ref).get("url")
    return [ref] if ref else []


def _content_to_text(content: Any, images: list[str]) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            parts.append(str(part))
            continue
        p = cast(dict[str, Any], part)
        images.extend(_part_image_ref(p))
        parts.append(_part_text(p))
    return "\n".join(p for p in parts if p)


def _tool_call_text(tc: Any, *, action_style: bool = False) -> str | None:
    """Render a single tool_call entry as an action block or XML tool-call line."""
    if not isinstance(tc, dict):
        return None
    fn = cast(dict[str, Any], tc).get("function", {})
    fn_dict = cast(dict[str, Any], fn) if isinstance(fn, dict) else None
    if fn_dict is None:
        return None
    name = fn_dict.get("name", "")
    args = fn_dict.get("arguments", "{}")
    if isinstance(args, dict):
        args = json.dumps(args, ensure_ascii=False)
    if action_style:
        return f'```action\n{{"action": "{name}", "args": {args}}}\n```'
    return f'<tool_call>\n{{"name": "{name}", "arguments": {args}}}\n</tool_call>'


def _message_to_text(
    msg: dict[str, Any], images: list[str], *, action_style: bool = False,
) -> str:
    content_text = _content_to_text(msg.get("content"), images).strip()
    role = msg.get("role", "user")
    tool_calls = msg.get("tool_calls")

    parts: list[str] = []
    if content_text:
        parts.append(content_text)

    if isinstance(tool_calls, list):
        for tc in cast(list[Any], tool_calls):
            line = _tool_call_text(tc, action_style=action_style)
            if line is not None:
                parts.append(line)

    if role == "tool":
        name = msg.get("name") or msg.get("tool_call_id") or "tool"
        prefix = (
            f"Client Execution Output ({name}):"
            if action_style
            else f"[Tool Output ({name})]"
        )
        return f"{prefix}\n" + "\n".join(parts)

    return "\n\n".join(parts)


def message_turns(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Role/text pairs, using the same text extraction as ``flatten_messages``."""
    turns: list[tuple[str, str]] = []
    for msg in messages:
        text = _message_to_text(msg, []).strip()
        if text:
            turns.append((msg.get("role", "user"), text))
    return turns


def _carries_tool_call(role: str, text: str) -> bool:
    """True for an assistant turn that rendered a tool-call/action block."""
    return role == "assistant" and (_XML_OPEN in text or "```action" in text)


def followup_text(previous: list[tuple[str, str]], incoming: list[tuple[str, str]]) -> str | None:
    """Text to send when ``incoming`` continues a conversation already on the page.

    Plain-text assistant turns are skipped (they are already on the page), but
    turns that rendered a tool call are re-stated: without them the tool result
    arrives as an orphan message and the model treats it as pasted content —
    "the output you pasted is from it, not from a run here" — and the task
    stalls mid-way. ``None`` means the histories do not line up, so the caller
    must open a fresh thread and send the full prompt instead.
    """
    if not previous or len(incoming) <= len(previous):
        return None
    if incoming[: len(previous)] != list(previous):
        return None
    extra = list(incoming[len(previous) :])
    followup_parts: list[str] = []
    for role, text in extra:
        if role == "assistant" and not _carries_tool_call(role, text):
            continue
        if role not in ("user", "tool") and not _carries_tool_call(role, text):
            return None
        followup_parts.append(text)
    return "\n\n".join(followup_parts) or None


def _is_verbatim_single_turn(turns: list[tuple[str, str]], tool_section: str,
                              grounding_section: str) -> bool:
    """A lone user turn without tools or workspace context is sent verbatim."""
    return (
        len(turns) == 1
        and turns[0][0] == "user"
        and not tool_section
        and not grounding_section
    )


def _folded_system_text(turns: list[tuple[str, str]], grounding_section: str) -> str | None:
    """Fold system/developer turns into a leading delimited block.

    muse's web chat has no system role: buried mid-transcript as ``[System]``
    turns the model ignored them. Returns ``None`` when there is nothing to
    fold, so the caller can fall through to the normal render path.
    """
    system = [text for role, text in turns if role in ("system", "developer")]
    if not system:
        return None
    rest = [(role, text) for role, text in turns if role not in ("system", "developer")]
    instructions = "<system_instructions>\n" + "\n\n".join(system) + "\n</system_instructions>"
    if not rest:
        return instructions
    if _is_verbatim_single_turn(rest, "", ""):
        body = rest[0][1]
    else:
        body = "\n\n".join(render_blocks(rest, "", grounding_section, ""))
    return f"{instructions}\n\n{body}"


def flatten_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> FlatPrompt:
    """Flatten OpenAI-style messages into a single Muse web prompt."""
    images: list[str] = []
    action_style = bool(tools)
    turns: list[tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = _message_to_text(msg, images, action_style=action_style).strip()
        if text:
            turns.append((role, text))

    if not turns:
        return FlatPrompt(text="", images=images)

    tool_section = format_tools_prompt(tools) if tools else ""
    tool_reminder = format_tool_reminder(tools) if tools else ""
    # Grounding runs in tool mode too (restored from 4ad51de): suppressing it
    # for tool requests left the model with no repo paths, so `@file#L92`
    # references became bare-filename reads ("File does not exist") and the
    # task stalled. tool_mode gives the compact rendering for that case.
    grounding_section = get_workspace_grounding(messages, tool_mode=bool(tools))

    if _is_verbatim_single_turn(turns, tool_section, grounding_section):
        return FlatPrompt(text=turns[0][1], images=images)

    if not tools:
        folded = _folded_system_text(turns, grounding_section)
        if folded is not None:
            return FlatPrompt(text=folded, images=images)

    return FlatPrompt(
        text="\n\n".join(render_blocks(turns, tool_section, grounding_section, tool_reminder)),
        images=images,
    )
