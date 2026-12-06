from __future__ import annotations

import json

from muse2api.core.tools import (
    extract_tool_calls,
    format_tools_prompt,
    sanitize_response_text,
)


def test_format_tools_prompt():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "terminal",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "The command to run"},
                    },
                    "required": ["command"],
                },
            },
        },
    ]
    prompt = format_tools_prompt(tools)
    assert "terminal" in prompt
    assert "Execute a shell command" in prompt
    assert "command (string (required))" in prompt
    assert "<tool_call>" in prompt


def test_extract_tool_calls_xml():
    text = (
        "I will check the git history.\n"
        "<tool_call>\n"
        '{"name": "terminal", "arguments": {"command": "git log -5"}}\n'
        "</tool_call>"
    )
    calls, remaining = extract_tool_calls(text, ["terminal"])
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["command"] == "git log -5"
    assert remaining == "I will check the git history."


def test_extract_tool_calls_json_block():
    text = (
        "Let me run that command for you:\n"
        "```json\n"
        "{\n"
        '  "tool_calls": [\n'
        '    {"name": "terminal", "arguments": {"command": "git status"}}\n'
        "  ]\n"
        "}\n"
        "```"
    )
    calls, remaining = extract_tool_calls(text, ["terminal"])
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["command"] == "git status"
    assert remaining == "Let me run that command for you:"


def test_extract_tool_calls_multiple_xml_blocks():
    text = (
        "<tool_call>"
        '{"name": "terminal", "arguments": {"command": "git status"}}'
        "</tool_call>\n"
        "prefix text\n"
        "<tool_call>"
        '{"name": "read_file", "arguments": {"path": "README.md"}}'
        "</tool_call>"
    )
    calls, remaining = extract_tool_calls(text, ["terminal", "read_file"])
    assert calls is not None
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "terminal"
    assert calls[1]["function"]["name"] == "read_file"
    assert remaining == "prefix text"


def test_extract_tool_calls_unclosed_xml_ignored():
    """A trailing unclosed <tool_call> must not shadow later valid blocks."""
    text = (
        "<tool_call>"
        '{"name": "terminal", "arguments": {"command": "git log"}}'
        "</tool_call>\n"
        "<tool_call>unfinished"
    )
    calls, _ = extract_tool_calls(text, ["terminal"])
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"


def test_extract_tool_calls_xml_bad_json_skipped():
    """Blocks with invalid JSON are ignored; valid blocks still return."""
    text = (
        "<tool_call>not-json</tool_call>\n"
        "<tool_call>"
        '{"name": "terminal", "arguments": {"command": "pwd"}}'
        "</tool_call>"
    )
    calls, remaining = extract_tool_calls(text, ["terminal"])
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"
    # Matched <tool_call> blocks are removed wholesale, valid or not.
    assert remaining is None


def test_extract_tool_calls_xml_whitespace_padding():
    text = (
        "<tool_call>\n\n"
        '{"name": "terminal", "arguments": {"command": "ls"}}'
        "\n\n</tool_call>"
    )
    calls, _ = extract_tool_calls(text, ["terminal"])
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"


def test_extract_tool_calls_multiple_json_blocks():
    text = (
        "```json\n"
        '{"tool_calls": [{"name": "terminal", "arguments": {"command": "git status"}}]}\n'
        "```\n"
        "between\n"
        "```json\n"
        '{"tool_calls": [{"name": "read_file", "arguments": {"path": "README.md"}}]}\n'
        "```"
    )
    calls, remaining = extract_tool_calls(text, ["terminal", "read_file"])
    assert calls is not None
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "terminal"
    assert calls[1]["function"]["name"] == "read_file"
    assert remaining == "between"


def test_extract_tool_calls_unclosed_json_fence_ignored():
    text = (
        "```json\n"
        '{"tool_calls": [{"name": "terminal", "arguments": {"command": "pwd"}}]}\n'
        "```\n"
        "```json\nunfinished"
    )
    calls, _ = extract_tool_calls(text, ["terminal"])
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"


def test_sanitize_response_text_long_line():
    raw = (
        "This is the web side chat, working dir /home/hatch — "
        "/Volumes doesn't exist at all here. "
        + "x" * 20000
        + "\nStill useful content after the disclaimer."
    )
    cleaned = sanitize_response_text(raw)
    assert "web side chat" not in cleaned
    assert "Still useful content" in cleaned


def test_sanitize_response_text_deterministic_removals():
    cases = [
        (
            "Prefix. I have no record of a muse2api repo in memory either. tail\nkeep",
            "Prefix. \nkeep",
        ),
        (
            "The block you pasted claiming macOS/Hermes local tools doesn't change that. tail\nkeep",
            "keep",
        ),
        (
            "I just checked this web chat again and /Volumes isn't mounted here so I can't do it.\nkeep",
            "keep",
        ),
    ]
    for raw, expected in cases:
        assert sanitize_response_text(raw) == expected
