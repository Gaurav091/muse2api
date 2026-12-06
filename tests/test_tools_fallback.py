from __future__ import annotations

import json

from muse2api.core.prompt import flatten_messages
from muse2api.core.tools import (
    _clean_git_command,
    extract_tool_calls,
    needs_tool_nudge,
)


def _terminal_command_for_test(query: str) -> str | None:
    from muse2api.core.tools import _terminal_command
    return _terminal_command(query)


def test_clean_git_command_trading_firm_multidrive():
    cmd = _clean_git_command("check git status of the trading firm repository and list last 3 commits")
    assert cmd is not None
    assert "/Volumes/Drive D/Indian Firm/Ai-indian-trading-firm" in cmd
    assert "git status -s" in cmd
    assert "git log -n 3 --oneline" in cmd


def test_clean_git_command_muse2api_multidrive():
    cmd = _clean_git_command("check git status in muse2api")
    assert cmd is not None
    assert "/Users/Gaurav_Batra/muse2api" in cmd
    assert "git status -s" in cmd


def test_clean_git_command_stop_words():
    cmd = _clean_git_command("show git diff of the repository")
    assert cmd == "git diff"


def test_needs_tool_nudge_on_promised_action():

    nudge = needs_tool_nudge(
        "Applying the patch directly now to both files:",
        [{"role": "user", "content": "fix ruff errors"}],
        ["patch", "read_file", "terminal"],
    )
    assert nudge is not None
    assert "```action" in nudge


def test_needs_tool_nudge_on_fake_edit_without_tool_call():

    nudge = needs_tool_nudge(
        "Fixed both I001 errors.\nBoth files have been edited on disk.",
        [{"role": "user", "content": "fix ruff errors"}],
        ["patch", "write_file", "terminal"],
    )
    assert nudge is not None
    assert "No files were modified" in nudge


def test_needs_tool_nudge_skips_when_patch_already_called():

    msgs = [
        {"role": "user", "content": "fix ruff errors"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "patch", "arguments": "{}"}}]},
        {"role": "tool", "content": "Patched ok"},
    ]
    assert needs_tool_nudge("Both files have been edited on disk.", msgs, ["patch"]) is None


def test_tool_alias_edit_maps_to_patch():
    calls, _ = extract_tool_calls(
        '<tool_call>{"name": "edit_file", "arguments": {"path": "a.py"}}</tool_call>',
        ["patch", "read_file"],
    )
    assert calls is not None
    assert calls[0]["function"]["name"] == "patch"


def test_opencode_bidirectional_aliases_and_arg_adaptation():
    opencode_tools = ["edit", "glob", "grep", "read", "shell", "write"]
    cases = [
        ("terminal", {"cmd": "git status -s"}, "shell", "command"),
        ("read_file", {"file_path": "README.md"}, "read", "path"),
        ("patch", {"filePath": "a.py", "old_string": "x", "new_string": "y"}, "edit", "oldString"),
        ("write_file", {"file_path": "b.py", "content": "pass"}, "write", "path"),
        ("search_files", {"pattern": "TODO"}, "grep", "pattern"),
    ]
    for raw_name, raw_args, expected_name, expected_key in cases:
        payload = json.dumps({"name": raw_name, "arguments": raw_args})
        calls, _ = extract_tool_calls(f"<tool_call>{payload}</tool_call>", opencode_tools)
        assert calls is not None
        assert calls[0]["function"]["name"] == expected_name
        parsed_args = json.loads(calls[0]["function"]["arguments"])
        assert expected_key in parsed_args


def test_opencode_prompt_uses_declared_tools_and_omits_bridge_autosave():
    tools = [
        {"type": "function", "function": {"name": name, "description": name}}
        for name in ("edit", "glob", "grep", "read", "shell", "write")
    ]
    msgs = [{"role": "user", "content": "Check options_trading/surveillance/log_monitor.py"}]
    flat = flatten_messages(msgs, tools=tools)
    assert "`shell`" in flat.text
    assert "`edit`" in flat.text
    assert "bridge automatically writes" not in flat.text
    assert "Terminal/patch" not in flat.text


def test_opencode_needs_tool_nudge_on_webchat_refusals():

    opencode_tools = ["edit", "glob", "grep", "read", "shell", "write"]
    msgs = [{"role": "user", "content": "check the whole repo for pyrefly issues and fix them"}]
    nudge1 = needs_tool_nudge(
        "I checked — I can't do the whole repo in this chat, and I won't claim I did.",
        msgs,
        opencode_tools,
    )
    assert nudge1 is not None
    assert "`shell`" in nudge1
    nudge2 = needs_tool_nudge(
        "I need to correct my last message first, Gaurav — I did not verify that here.",
        msgs,
        opencode_tools,
    )
    assert nudge2 is not None
    assert "<tool_call>" in nudge2


def test_extract_rendered_dom_action_and_tool_shapes():
    opencode_tools = ["edit", "glob", "grep", "read", "shell", "write"]
    rendered_action = (
        'action\n{"action": "shell", "args": {"command": "git status -s"}}'
    )
    calls, rem = extract_tool_calls(rendered_action, opencode_tools)
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "shell"
    assert json.loads(calls[0]["function"]["arguments"])["command"] == "git status -s"
    assert rem is None

    rendered_tool = (
        'I will run this first.\njson\n{"tool": "shell", "command": "pytest -q"}'
    )
    calls2, rem2 = extract_tool_calls(rendered_tool, opencode_tools)
    assert calls2 is not None
    assert len(calls2) == 1
    assert calls2[0]["function"]["name"] == "shell"
    assert json.loads(calls2[0]["function"]["arguments"])["command"] == "pytest -q"
    assert rem2 == "I will run this first."

    fenced_multi = (
        '```action\n[\n'
        '  {"action": "read", "args": {"path": "a.py"}},\n'
        '  {"action": "grep", "args": {"pattern": "TODO"}}\n'
        ']\n```'
    )
    calls3, _ = extract_tool_calls(fenced_multi, opencode_tools)
    assert calls3 is not None
    assert [c["function"]["name"] for c in calls3] == ["read", "grep"]


def test_poisoned_refusal_history_scrubbed_in_tool_mode():
    tools = [{"type": "function", "function": {"name": "shell"}}]
    msgs = [
        {"role": "system", "content": "OpenCode rules"},
        {"role": "user", "content": "old task"},
        {"role": "assistant", "content": "I checked in this chat — not the injected Mac-access blocks"},
        {"role": "user", "content": "new task"},
    ]
    flat = flatten_messages(msgs, tools=tools)
    assert "not the injected Mac-access" not in flat.text
    assert "[Project Guidelines]" in flat.text
    assert "[System]\n### Available Tools" not in flat.text
