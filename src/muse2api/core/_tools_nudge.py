"""Mid-task tool nudging and workspace grounding."""

from __future__ import annotations

import logging
import re
from typing import Any, cast

from ._tools_constants import (
    _ACTION_TOOL_NAMES,
    _CODE_WORDS,
    _DICT_STR_ANY,
    _EDIT_TOOL_NAMES,
    _EDIT_WRITE_TOOL_PHRASE,
    _FAKE_EDIT_PHRASES,
    _GIT_WORDS,
    _INTENT_WITHOUT_TOOL_RE,
    _LIST_ANY,
    _MIDTASK_PROGRESS_RE,
    _PROMISE_SUFFIX_RE,
    _WORKSPACE_FILE_RE,
    _XML_OPEN,
    is_refusal,
)
from ._tools_fallback import _mentions
from ._tools_prompt import _pick_tool, _preferred_action_tools
from ._tools_sanitize import _collect_tool_history

log = logging.getLogger(__name__)

try:
    from ..workspace import workspace_helper
except ImportError:
    workspace_helper = None

def _load_workspace_helper() -> Any:
    """Workspace helper module (resolved once at import time), or None."""
    return workspace_helper


def _last_user_query(messages: list[dict[str, Any]]) -> str:
    """Return the most recent user message rendered as plain text."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            texts = [
                cast(_DICT_STR_ANY, part).get("text", "")
                for part in cast(_LIST_ANY, c)
                if isinstance(part, dict)
            ]
            return " ".join(texts)
    return ""


def _is_workspace_query(query: str) -> bool:
    """Return True if query refers to repository files, git, tests, or code."""
    q = query.lower()
    if _WORKSPACE_FILE_RE.search(q):
        return True
    if "/" in q or "\\" in q:
        return True
    return _mentions(q, _GIT_WORDS) or _mentions(q, _CODE_WORDS)


def _current_turn_used_edit_tool(messages: list[dict[str, Any]]) -> bool:
    for m in reversed(messages):
        if m.get("role") == "user":
            break
        for tc in m.get("tool_calls") or []:
            name = (tc.get("function") or {}).get("name", "").lower()
            if name in _EDIT_TOOL_NAMES:
                return True
    return False


def _compute_tool_context(
    available_tools: list[str],
    stripped: str,
    messages: list[dict[str, Any]],
) -> tuple[str, str, str, str, list[str] | None]:
    """Compute tool context for needs_tool_nudge.

    Returns: (action_list, edit_list, example_tool, example_args, tool_outputs_or_None)
    """
    action = _preferred_action_tools(available_tools)
    action_list = ", ".join(f"`{t}`" for t in action)
    edit_tools = [t for c in ("patch", "write_file") if (t := _pick_tool(available_tools, c))]
    edit_list = " or ".join(f"`{t}`" for t in edit_tools) or _EDIT_WRITE_TOOL_PHRASE
    example_tool = _pick_tool(available_tools, "terminal") or action[0]
    example_args = '{"command": "..."}' if example_tool in ("terminal", "shell", "bash") else "{}"

    tool_outputs, _ = _collect_tool_history(messages) if is_refusal(stripped) else (None, None)

    return action_list, edit_list, example_tool, example_args, tool_outputs


def needs_tool_nudge(
    text: str,
    messages: list[dict[str, Any]],
    available_tools: list[str] | None = None,
) -> str | None:
    """Return a correction prompt if Muse promised an action, refused mid-task, or faked an edit."""
    if not text or not available_tools:
        return None
    norm = {t.lower() for t in available_tools}
    if not (norm & _ACTION_TOOL_NAMES):
        return None
    stripped = text.strip()
    low = stripped.lower()
    if _PROMISE_SUFFIX_RE.search(stripped):
        return (
            "You stopped after promising a next step without outputting the action JSON. "
            "Output ONLY a ```action JSON block with the next action right now."
        )

    action_list, edit_list, example_tool, example_args, tool_outputs = _compute_tool_context(
        available_tools, stripped, messages,
    )

    if "ran into a problem while responding" in low:
        return (
            "Please continue the user's request above: emit a ```action JSON block if a tool call "
            f"({action_list}) is needed, or answer the user's question directly."
        )
    if is_refusal(stripped):
        if tool_outputs:
            return (
                "The user's local Mac runner already executed the tool and returned "
                "Client Execution Output above. Do NOT claim /Volumes or the repo is "
                "inaccessible. Answer the user's request directly using the Client "
                "Execution Output above, or emit a `<tool_call>` JSON block using "
                f"({action_list}) if another step is needed."
            )
        return (
            "The client API harness has the repository mounted and executes `<tool_call>` "
            "requests directly. "
            f"Output the next `<tool_call>` JSON block using ({action_list}), for example:\n"
            f"{_XML_OPEN}\n"
            f'{{"name": "{example_tool}", "arguments": {example_args}}}\n'
            "</tool_call>"
        )
    if (
        len(stripped) < 600
        and _XML_OPEN not in low
        and (_INTENT_WITHOUT_TOOL_RE.search(stripped) or _MIDTASK_PROGRESS_RE.match(stripped))
    ):
        return (
            "You narrated your next step without emitting a `<tool_call>` block, which ends your "
            f"turn immediately. Output the `<tool_call>` JSON block now using ({action_list}), "
            "for example:\n"
            f"{_XML_OPEN}\n"
            f'{{"name": "{example_tool}", "arguments": {example_args}}}\n'
            "</tool_call>"
        )
    if _current_turn_used_edit_tool(messages):
        return None
    has_fake_claim = any(p in low for p in _FAKE_EDIT_PHRASES)
    has_prose_file_dump = bool(re.search(r"(?:^|\n)File:\s*\S+", stripped) and "```" in stripped)
    if has_fake_claim or has_prose_file_dump:
        return (
            f"No files were modified yet because no {edit_list} ```action block was emitted. "
            f"Output ONLY a ```action JSON block for {edit_list} right now instead of pasting code."
        )
    return None


def get_workspace_grounding(
    messages: list[dict[str, Any]],
    *,
    tool_mode: bool = False,
) -> str:
    """Fetch relevant local git & workspace context (files + commits) for the user query."""
    user_query = _last_user_query(messages)
    if not user_query or not _is_workspace_query(user_query):
        return ""

    helper = _load_workspace_helper()
    if helper is None:
        return ""

    try:
        base = helper.get_default_workspace(user_query)
        paths = helper.find_local_paths(user_query, base_dir=base)
        ctx = helper.build_context_for_paths(paths, prompt=user_query, tool_mode=tool_mode)
    except (AttributeError, TypeError, ValueError, OSError):
        log.debug("Workspace grounding fetch failed")
    else:
        return ctx or ""
    return ""

