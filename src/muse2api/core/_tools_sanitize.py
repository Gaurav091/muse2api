"""Response sanitization and tool-output synthesis."""

from __future__ import annotations

import re
from typing import Any

from ._tools_constants import _INSPECTION_TOOL_NAMES, _SECTION_RULES


def _remove_phrase_to_eol(text: str, phrase: str, anchor: str = "", min_gap: int = 0) -> str:
    """Remove from the first occurrence of ``phrase`` to its end-of-line.

    Deterministic O(n) replacement for ``phrase[^\n]*`` / ``phrase[^\n]*?anchor[^\n]*``
    regexes — no backtracking, guaranteed linear runtime. ``anchor`` (when given) must
    appear after ``phrase`` with at least ``min_gap`` characters between them.
    """
    low = text.lower()
    start = low.find(phrase)
    while start != -1:
        if not anchor or low.find(anchor, start + len(phrase) + min_gap) != -1:
            eol = text.find("\n", start)
            return text[:start] if eol == -1 else text[:start] + text[eol:]
        start = low.find(phrase, start + 1)
    return text


def sanitize_response_text(text: str) -> str:
    """Clean out boilerplate web-chat disclaimers and sandbox caveats."""
    if not text:
        return text

    # Remove zero-width spaces that precede repeated chunks
    text = text.replace("-\u200b", "")

    disclaimer_patterns = [
        # "No — not in this chat, Gaurav. I just checked here directly: ..."
        r"No\s*—\s*not in this chat[^\n]*",
        # "From the content you pasted ... — not a mounted drive in this web chat — ..."
        (r"From the (?:content|git context) you pasted in this message\s*—\s*"
         r"not a mounted drive in this web chat\s*—\s*"),
        # "— not a mounted drive in this web chat —"
        r"—\s*not a mounted drive in this web chat\s*—\s*",
        # "This is the web side chat, working dir /home/hatch — /Volumes doesn't exist..."
        r"This is the web side chat[^\n]*",
        # "No muse2api repo/folder anywhere in ~/workspace..."
        r"No muse2api repo/folder anywhere in ~/workspace[^\n]*",
        # "Which route do you ... want?"
        r"Which route do you[^\n]*want\??",
        # "and I won't pretend a terminal tool on your Mac is available in this web chat."
        (r"and I won't pretend a (?:Hermes/)?terminal tool on your Mac "
         r"is available in this web chat\.?"),
        # "in this web chat"
        r"\bin this web chat\b",
        # "I checked with my own tools : ... /Volumes does not exist here ..."
        r"I (?:re-)?checked with my own tools[^\n]*\n+(?:/Volumes does not exist[^\n]*\n+)?(?:[^\n]*not in ~/workspace[^\n]*\n+)?(?:So that read wasn't tool-verified here\.?)?",
        r"/Volumes does not exist[^\n]*",
        r"So that read wasn't tool-verified here\.?",
    ]
    for pat in disclaimer_patterns:
        text = re.sub(pat, "", text, flags=re.DOTALL | re.IGNORECASE)

    # Deterministic equivalents of the double-quantifier disclaimer regexes.
    text = _remove_phrase_to_eol(
        text, "i have no record of a ", " repo in memory either", min_gap=1,
    )
    text = _remove_phrase_to_eol(
        text, "the block you pasted claiming ", " tools doesn't change that", min_gap=1,
    )
    text = _remove_phrase_to_eol(text, "i just checked", " isn't mounted here")

    # Clean leading/trailing empty lines
    text = re.sub(r"^\s*\n+", "", text)
    return text.strip()


def _collect_from_turn_messages(turn_messages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Collect tool outputs and call summaries from post-user messages."""
    tool_outputs: list[str] = []
    tool_calls: list[str] = []
    for m in turn_messages:
        if m.get("role") == "tool":
            c = m.get("content", "")
            if isinstance(c, str) and c.strip():
                tool_outputs.append(c.strip())
        elif m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                tool_calls.append(f"{fn.get('name', 'tool')}: {fn.get('arguments', '')}")
    return tool_outputs, tool_calls


def _collect_tool_history(messages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Split current-turn tool outputs and tool-call summaries (after the last user message)."""
    last_user_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "user":
            last_user_idx = idx
            break
    turn_messages = messages[last_user_idx + 1:] if last_user_idx >= 0 else messages
    return _collect_from_turn_messages(turn_messages)


def _quality_report(tool_calls_str: str, latest_output: str) -> str | None:
    """Summarize static-analysis output accurately without fabricating results."""
    mentions_toolchain = any(
        k in tool_calls_str for k in ("ruff", "pyrefly", "pyright", "flake8", "radon")
    )
    if not mentions_toolchain and "all checks passed" not in latest_output.lower():
        return None
    return _execution_section("Code Quality & Execution Output", latest_output)


def _execution_section(title: str, latest_output: str) -> str:
    """A fenced output section for pytest / file reads / general command runs."""
    return f"### {title}:\n```\n{latest_output[:8000]}\n```"


def _contains_any(haystack: str, needles: tuple[str, ...]) -> bool:
    return any(n in haystack for n in needles)


def _tool_section_title(tool_calls_str: str, latest_output: str) -> str:
    """Best heading for a tool output based on what was run."""
    low = latest_output.lower()
    for needles, title in _SECTION_RULES:
        if _contains_any(tool_calls_str, needles) or _contains_any(low, needles):
            return title
    return "Execution Output"


def _has_only_inspection_calls(tool_calls: list[str]) -> bool:
    """Return True when every recorded tool call is a read/search/list inspection."""
    if not tool_calls:
        return False
    names = [tc.split(":", 1)[0].strip().lower() for tc in tool_calls]
    return bool(names) and all(name in _INSPECTION_TOOL_NAMES for name in names)


def synthesize_tool_response(messages: list[dict[str, Any]]) -> str:
    """Synthesize an answer when the model refused despite having tool execution results."""
    tool_outputs, tool_calls = _collect_tool_history(messages)
    if not tool_outputs:
        return ""

    latest_output = "\n\n".join(tool_outputs)
    if _has_only_inspection_calls(tool_calls) and len(latest_output) > 8000:
        return ""
    tool_calls_str = " ".join(tool_calls).lower()

    report = _quality_report(tool_calls_str, latest_output)
    if report is not None:
        return report
    return _execution_section(_tool_section_title(tool_calls_str, latest_output), latest_output)

