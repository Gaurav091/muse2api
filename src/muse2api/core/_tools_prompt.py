"""Prompt formatting helpers for tool declarations and reminders."""

from __future__ import annotations

import json
from typing import Any, cast

from ._tools_constants import (
    _CORE_CODING_TOOLS,
    _DICT_STR_ANY,
    _EDIT_WRITE_TOOL_PHRASE,
    _LIST_ANY,
    _TOOL_GROUP_BY_NAME,
    _XML_OPEN,
)


def _format_param_line(p_name: str, p_spec: dict[str, Any], req_list: list[Any], compact: bool) -> str:
    """Render a single parameter line for a tool definition."""
    spec = p_spec if isinstance(p_spec, dict) else {}
    ptype = spec.get("type", "any")
    pdesc = str(spec.get("description", "") or "")
    if compact and len(pdesc) > 140:
        pdesc = pdesc[:140].rstrip() + "..."
    req_tag = " (required)" if p_name in req_list else ""
    return f"    * {p_name} ({ptype}{req_tag}): {pdesc}"


def _format_tool_lines(tool: dict[str, Any], *, compact: bool = False) -> list[str]:
    """Render the prompt lines for a single tool definition."""
    fn = cast(_DICT_STR_ANY, tool.get("function", tool))
    name = str(fn.get("name", ""))
    params = cast(_DICT_STR_ANY, fn.get("parameters", {}))
    props = cast(_DICT_STR_ANY, params.get("properties", {}))
    req_raw: Any = params.get("required", [])
    req_list: list[Any] = []
    if isinstance(req_raw, list):
        req_list = cast(_LIST_ANY, req_raw)

    if compact and name.lower() not in _CORE_CODING_TOOLS:
        p_keys = ", ".join(props.keys())
        return [f"- Tool: `{name}`" + (f" (params: {p_keys})" if p_keys else "")]

    lines = [f"- Tool: `{name}`"]
    desc = str(fn.get("description", "") or "")
    if compact and len(desc) > 220:
        desc = desc[:220].rstrip() + "..."
    if desc:
        lines.append(f"  Description: {desc}")
    if not props:
        return lines

    lines.append("  Parameters:")
    for p_name, p_spec in props.items():
        lines.append(_format_param_line(p_name, p_spec, req_list, compact))
    return lines


def _tool_names(tools: list[dict[str, Any]]) -> list[str]:
    """Return non-empty declared tool names in declaration order."""
    out: list[str] = []
    for t in tools:
        fn = cast(_DICT_STR_ANY, t.get("function", t))
        name = str(fn.get("name", "")).strip()
        if name:
            out.append(name)
    return out


def _pick_tool(available_tools: list[str] | None, canonical: str) -> str | None:
    """Pick the client tool name matching ``canonical`` (or one of its aliases)."""
    if not available_tools:
        return None
    names_map = {t.lower(): t for t in available_tools}
    low = canonical.lower()
    if low in names_map:
        return names_map[low]
    group = _TOOL_GROUP_BY_NAME.get(low)
    if not group:
        return None
    for candidate in group:
        if candidate in names_map:
            return names_map[candidate]
    return None


def _preferred_action_tools(tool_names: list[str]) -> list[str]:
    """Ordered subset of client action tools (shell/read/search/edit/write)."""
    picks: list[str] = []
    for canonical in ("terminal", "read_file", "glob", "search_files", "patch", "write_file"):
        t = _pick_tool(tool_names, canonical)
        if t and t not in picks:
            picks.append(t)
    return picks or tool_names[:6]


def format_tool_reminder(tools: list[dict[str, Any]]) -> str:
    """Short end-of-prompt reminder naming active tools and the <tool_call> syntax."""
    names = _tool_names(tools)
    if not names:
        return ""
    action = _preferred_action_tools(names)
    example_tool = _pick_tool(names, "terminal") or action[0]
    example_args = '{"command": "<cmd>"}' if example_tool in ("terminal", "shell", "bash") else "{}"
    edit_tools = [t for c in ("patch", "write_file") if (t := _pick_tool(names, c))]
    edit_str = " or ".join(f"`{t}`" for t in edit_tools) if edit_tools else _EDIT_WRITE_TOOL_PHRASE
    return (
        f"Available tools: {', '.join(f'`{t}`' for t in action)}. "
        "To call a tool, output a <tool_call> JSON block (for example: "
        f'<tool_call>{{"name": "{example_tool}", "arguments": {example_args}}}</tool_call>). '
        "Use `Client Execution Output` blocks as the tool results. "
        f"Only report files edited after {edit_str} returns a success result, "
        "and keep chaining tool calls until the task is complete."
    )


_EXAMPLE_FILE_PATH = "README.md"

_EXAMPLE_ARG_BY_PARAM = {
    "command": "git status -s",
    "cmd": "git status -s",
    "path": _EXAMPLE_FILE_PATH,
    "file_path": _EXAMPLE_FILE_PATH,
    "filepath": _EXAMPLE_FILE_PATH,
    "pattern": "README",
    "query": "README",
}


def _example_args(example_tool: str, tools: list[dict[str, Any]]) -> str:
    """Schema-driven example arguments for ``example_tool``.

    The example MUST use the declared parameter names: a hardcoded
    ``{"path": ...}`` taught the model an argument name Claude Code's
    ``Read`` does not declare (``file_path``), so the emitted tool call
    never executed and the task stalled mid-way. Falls back to ``{}`` when
    the tool declares no parameters.
    """
    for tool in tools:
        fn = cast(_DICT_STR_ANY, tool.get("function", tool))
        if str(fn.get("name", "")) != example_tool:
            continue
        props = cast(_DICT_STR_ANY, fn.get("parameters", {}).get("properties", {}))
        first = next(iter(props), None)
        if first is None:
            return "{}"
        value = _EXAMPLE_ARG_BY_PARAM.get(first.lower(), "...")
        return json.dumps({first: value}, ensure_ascii=False)
    return "{}"


def format_tools_prompt(tools: list[dict[str, Any]]) -> str:
    """Format OpenAI tool definitions into a collaborative client-runner workflow prompt."""
    if not tools:
        return ""

    names = _tool_names(tools)
    action = _preferred_action_tools(names)
    edit_tools = [t for c in ("patch", "write_file") if (t := _pick_tool(names, c))]
    edit_examples = " or ".join(f"`{t}`" for t in edit_tools) or _EDIT_WRITE_TOOL_PHRASE
    example_tool = _pick_tool(names, "terminal") or (action[0] if action else "shell")
    example_args = _example_args(example_tool, tools)

    lines = [
        "### Available Tools",
        ("To call a tool, output a `<tool_call>` JSON block (the API client executes it "
         "and returns the result in the next message). "
         "For greetings or questions that do not need tools, reply normally."),
        "",
        "Declared tools & parameters:",
        "",
    ]

    compact = len(tools) > 12
    extra_names: list[str] = []
    for t in tools:
        fn = cast(_DICT_STR_ANY, t.get("function", t))
        t_name = str(fn.get("name", ""))
        if compact and t_name.lower() not in _CORE_CODING_TOOLS:
            if t_name:
                extra_names.append(f"`{t_name}`")
            continue
        lines.extend(_format_tool_lines(t, compact=compact))
        if not compact:
            lines.append("")
    if extra_names:
        lines.append(f"- Other optional tools: {', '.join(extra_names)}")
        lines.append("")

    lines.extend([
        "### Tool Calling Rules",
        "0. CRITICAL: You are serving as an API backend for a local client. NEVER use your own "
        "built-in/sandbox/VM tools or inspect `~/workspace` or `/home/hatch` — your VM does not "
        "have the user's local files. Delegate ALL inspections, commands, and edits to the client "
        "via `<tool_call>` blocks.",
        "1. Whenever you need to inspect files, search, run commands/tests/linters, or edit/write "
        "files, output a `<tool_call>` block:",
        _XML_OPEN,
        f'{{"name": "{example_tool}", "arguments": {example_args}}}',
        "</tool_call>",
        "1b. NEVER reply with only an intent/progress message (like 'I\\'ll check...', "
        "'I\\'m digging into...', or 'Let me run...') without a `<tool_call>` block — any "
        "reply without `<tool_call>` ends your turn immediately. Always include the "
        "`<tool_call>` block in the same message.",
        "1c. Inside `<tool_call>` JSON strings, always escape double quotes (`\\\"`) and "
        "newlines (`\\n`), or keep `edit` snippets small and single-quoted where possible.",
        "2. You may output multiple `<tool_call>` blocks when inspecting multiple items.",
        "3. After each `Client Execution Output` arrives, review it and emit the next "
        "`<tool_call>` block(s) to continue (inspect -> read -> edit -> run tests/checks -> verify).",
        f"4. Never claim a file was edited unless {edit_examples} succeeded in `Client Execution "
        "Output`, and never paste full-file markdown dumps instead of calling edit/write.",
        "5. Do not stop after 1 read/status check when fixes or full-repo checks were requested — "
        "keep emitting `<tool_call>` blocks across turns until all fixes and checks are verified.",
        "6. Only after everything requested is verified complete, write the final response in "
        "plain markdown with NO `<tool_call>` block.",
    ])
    return "\n".join(lines)


def tool_param_map(tools: list[dict[str, Any]] | None) -> dict[str, set[str]]:
    """Map each declared tool name to its JSON-schema parameter property keys."""
    out: dict[str, set[str]] = {}
    for t in tools or []:
        fn = cast(_DICT_STR_ANY, t.get("function", t))
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        params = cast(_DICT_STR_ANY, fn.get("parameters", {}))
        props = params.get("properties")
        if isinstance(props, dict):
            out[name] = set(cast(_DICT_STR_ANY, props))
    return out

