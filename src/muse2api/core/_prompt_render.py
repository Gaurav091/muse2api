"""Prompt block rendering, harness condensing, and budget compaction helpers."""

from __future__ import annotations

import re

from .tools import is_refusal

ROLE_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool Result",
}

_MAX_TOOL_PROMPT_CHARS = 48_000
_MAX_RECENT_TOOL_CHARS = 12_000
_MAX_OLD_TOOL_CHARS = 600


def _is_poisoned_assistant_reply(text: str) -> bool:
    """True for stale refusal/apology/canned-report turns that poison subsequent turns."""
    return (
        is_refusal(text)
        or text.startswith("I have accessed the repository on your machine and verified the code quality:")
    )


_HARNESS_SYSTEM_MARKERS = (
    "running in opencode",
    "you are hermes agent",
    "you are claude code",
    "anthropic's official cli",
    "you are cline",
    "you are cursor",
    "you are codex",
    "you are roo",
    "you are windsurf",
)


def _is_harness_system_prompt(text: str) -> bool:
    """True when ``text`` is an agent harness preamble rather than a short user instruction."""
    low = text.lower()
    if any(m in low for m in _HARNESS_SYSTEM_MARKERS):
        return True
    return len(text) > 1500 and "you are " in low and any(
        w in low for w in ("agent", "cli", "assistant", "coding", "ide")
    )


def _condense_harness_system(text: str) -> str:
    """Keep concise cwd/project guidance while dropping conflicting agent preambles."""
    if not _is_harness_system_prompt(text):
        return text
    low = text.lower()
    if "you are hermes agent" in low:
        for line in text.splitlines():
            if line.strip().lower().startswith("current working directory:"):
                return line.strip()
        return ""
    markers = (
        "Primary working directory:",
        "Current working directory:",
        "Working directory:",
        "Workspace:",
        "<env>",
        "# CLAUDE.md",
        "# AGENTS.md",
        "# Instructions",
        "Project Rules",
    )
    for marker in markers:
        idx = text.find(marker)
        if idx >= 0:
            return text[idx:idx + 4000].strip()
    return ""


def _strip_claude_reminders(text: str) -> str:
    """Drop Claude Code <system-reminder> blocks that bloat prompts and trigger VM refusals."""
    if "<system-reminder>" not in text:
        return text
    return re.sub(r"<system-reminder>[\s\S]*?</system-reminder>\s*", "", text).strip()


def _render_single_block(role: str, text: str, tool_section: str) -> str | None:
    """Render one turn block; return None when the turn should be skipped."""
    if tool_section and role == "assistant" and _is_poisoned_assistant_reply(text):
        return None
    if tool_section and role == "user":
        text = _strip_claude_reminders(text)
        if not text:
            return None
    if tool_section and role in ("system", "developer"):
        condensed = _condense_harness_system(text)
        if not condensed:
            return None
        return f"[Project Guidelines]\n{condensed}"
    label = ROLE_LABELS.get(role, role.title())
    return f"[{label}]\n{text}"


def _final_instruction(tool_section: str, tool_reminder: str = "") -> str:
    """Build the closing instruction block."""
    if tool_section:
        instruction = (
            "### Next Step\n"
            "Continue the API tool-calling workflow above. Tool results returned by the client "
            "harness appear in `Client Execution Output` blocks above; emit the next `<tool_call>` "
            "JSON block(s) if further inspection, edits, or tests are needed, or write the final "
            "summary once everything requested is verified."
        )
        if tool_reminder:
            instruction = f"{instruction}\n{tool_reminder}"
        return instruction
    return "[Instruction]\nContinue the conversation above as the Assistant."


def _clip_middle(text: str, max_chars: int) -> str:
    """Keep head and tail of an oversized block within ``max_chars``."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head - 40
    omitted = len(text) - head - max(0, tail)
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}" if tail > 0 else text[:max_chars]


def _collect_head_and_tail(middle: list[str]) -> tuple[list[str], list[str], str]:
    """Collect header blocks and tail instruction from middle."""
    head: list[str] = []
    if middle and middle[0].startswith("### Available Tools"):
        head.append(middle.pop(0))
    while middle and middle[0].startswith("[Project Guidelines]"):
        head.append(middle.pop(0))
    tail_instr = middle.pop() if middle and middle[-1].startswith("### Next Step") else ""
    return head, middle, tail_instr


def _keep_prior_within_budget(
    prior: list[str], used: int, budget: int
) -> tuple[list[str], int]:
    """Keep prior turns within remaining budget, returning kept blocks and final used count."""
    kept_prior: list[str] = []
    omitted = 0
    for b in reversed(prior):
        clipped = _clip_middle(b, _MAX_OLD_TOOL_CHARS) if b.startswith("Client Execution Output") else b
        if used + len(clipped) + 2 <= budget:
            kept_prior.append(clipped)
            used += len(clipped) + 2
        else:
            omitted += 1
    kept_prior.reverse()
    if omitted:
        kept_prior.insert(0, f"[Earlier conversation: {omitted} older message(s) omitted for length]")
    return kept_prior, used


def _compact_tool_blocks(blocks: list[str], budget: int) -> list[str]:
    """Keep tool header, project guidelines, current turn, and newest prior turns within budget."""
    if sum(len(b) for b in blocks) <= budget or len(blocks) <= 3:
        return blocks
    middle = list(blocks)
    head, middle, tail_instr = _collect_head_and_tail(middle)

    last_user_idx = max((i for i, b in enumerate(middle) if b.startswith("[User]\n")), default=-1)
    prior = middle[:last_user_idx] if last_user_idx > 0 else []
    current = middle[last_user_idx:] if last_user_idx >= 0 else middle

    current = [
        _clip_middle(b, _MAX_RECENT_TOOL_CHARS) if b.startswith("Client Execution Output") else b
        for b in current
    ]
    used = sum(len(b) for b in head) + sum(len(b) for b in current) + len(tail_instr) + 200

    kept_prior, used = _keep_prior_within_budget(prior, used, budget)

    out = head + kept_prior + current
    if tail_instr:
        out.append(tail_instr)
    return out


def render_blocks(
    turns: list[tuple[str, str]],
    tool_section: str,
    grounding_section: str,
    tool_reminder: str = "",
) -> list[str]:
    """Render the full multi-turn prompt block list."""
    blocks: list[str] = []
    if tool_section:
        blocks.append(tool_section)
    if grounding_section:
        blocks.append(
            f"### Local Workspace Context\n{grounding_section}"
            if tool_section
            else f"[System: Local Workspace Context]\n{grounding_section}"
        )

    for role, text in turns:
        block = _render_single_block(role, text, tool_section)
        if block is not None:
            blocks.append(block)

    blocks.append(_final_instruction(tool_section, tool_reminder))
    if tool_section:
        return _compact_tool_blocks(blocks, _MAX_TOOL_PROMPT_CHARS)
    return blocks
