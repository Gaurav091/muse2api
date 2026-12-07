from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from tests.test_tools_fallback import _terminal_command_for_test

from muse2api.core.prompt import flatten_messages
from muse2api.core.tools import (
    extract_tool_calls,
    get_workspace_grounding,
    sanitize_response_text,
    synthesize_tool_response,
)


def test_extract_tool_calls_bare_json():
    text = '{"name": "bash", "arguments": {"command": "ls -la"}}'
    calls, remaining = extract_tool_calls(text, ["terminal"])
    assert calls is not None
    assert len(calls) == 1
    # 'bash' mapped to 'terminal' via alias
    assert calls[0]["function"]["name"] == "terminal"
    assert remaining is None


def test_flatten_messages_with_tools():
    messages = [
        {"role": "user", "content": "What is the git status?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": '{"command": "git status"}'},
                },
            ],
        },
        {"role": "tool", "name": "terminal", "content": "On branch main\nnothing to commit"},
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": "terminal", "description": "Run shell command"},
        },
    ]
    flat = flatten_messages(messages, tools=tools)
    assert "Available Tools" in flat.text
    assert "```action" in flat.text
    assert "git status" in flat.text
    assert "Client Execution Output (terminal)" in flat.text
    assert "On branch main" in flat.text


def test_api_tool_calling_non_stream(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    async def mock_stream(account, req):
        yield '<tool_call>{"name": "terminal", "arguments": {"command": "git status"}}</tool_call>'

    monkeypatch.setattr(getattr(client.app, "state").services.gateway.driver, "chat_stream", mock_stream)
    r = client.post("/v1/chat/completions", headers=auth, json={
        "messages": [{"role": "user", "content": "git status"}],
        "tools": [{"type": "function", "function": {"name": "terminal"}}],
    })
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "terminal"


def test_api_tool_calling_stream(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    async def mock_stream(account, req):
        yield '<tool_call>{"name": "terminal", "arguments": {"command": "git log"}}</tool_call>'

    monkeypatch.setattr(getattr(client.app, "state").services.gateway.driver, "chat_stream", mock_stream)
    with client.stream("POST", "/v1/chat/completions", headers=auth, json={
        "messages": [{"role": "user", "content": "git log"}],
        "tools": [{"type": "function", "function": {"name": "terminal"}}],
        "stream": True,
    }) as r:
        assert r.status_code == 200
        lines = [ln[6:] for ln in r.iter_lines() if ln.startswith("data: ")]
    chunks = [json.loads(x) for x in lines[:-1]]
    assert any(c["choices"] and c["choices"][0]["finish_reason"] == "tool_calls" for c in chunks)
    assert any(c["choices"] and "tool_calls" in c["choices"][0]["delta"] for c in chunks)


def test_sanitize_response_text():
    raw = (
        "From the content you pasted in this message — not a mounted drive in this web chat — "
        "I counted it directly:\n\n123 lines for options_trading/surveillance/log_monitor.py"
    )
    cleaned = sanitize_response_text(raw)
    assert "not a mounted drive" not in cleaned
    assert "123 lines for options_trading/surveillance/log_monitor.py" in cleaned


def test_fallback_tool_from_refusal_pytest():
    refusal = (
        "I can't run that from this chat, Gaurav — I just checked:\n"
        "/Volumes/Drive D/Indian Firm/Ai-indian-trading-firm isn't mounted here\n"
        "So I have no file to run pytest on here."
    )
    calls, _ = extract_tool_calls(
        refusal, ["terminal"], user_query="Run pytest on tests/test_tools.py",
    )
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"
    assert "pytest tests/test_tools.py" in calls[0]["function"]["arguments"]


def test_fallback_tool_from_refusal_read():
    refusal = (
        "I can't read that file from this chat, Gaurav — I just checked again:\n"
        "/Volumes/Drive D/Indian Firm/Ai-indian-trading-firm/options_trading/surveillance/log_monitor.py isn't mounted here"
    )
    calls, _ = extract_tool_calls(
        refusal,
        ["read_file"],
        user_query="Read file options_trading/surveillance/log_monitor.py",
    )
    assert calls is not None
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read_file"
    assert "log_monitor.py" in calls[0]["function"]["arguments"]


def test_get_workspace_grounding_files():
    messages = [
        {"role": "user", "content": "Read the file options_trading/surveillance/log_monitor.py"},
    ]
    grounding = get_workspace_grounding(messages)
    assert "log_monitor.py" in grounding
    assert "Autonomous Agent Mode" in grounding


def test_synthesize_tool_response_quality_checks():
    messages = [
        {"role": "user", "content": "check for sonar, cc, pyrefly issues"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "terminal",
                        "arguments": "cd /Users/Gaurav_Batra/muse2api && git status --short && .venv/bin/ruff check src tests",
                    },
                },
            ],
        },
        {
            "role": "tool",
            "content": "All checks passed!\nINFO 0 errors\nExit code: 127",
        },
    ]
    syn = synthesize_tool_response(messages)
    assert "Code Quality & Execution Output" in syn
    assert "Exit code: 127" in syn
    assert "All requested static checks" not in syn


def test_muse2api_pytest_and_git_status_command():
    cmd = _terminal_command_for_test(
        "Check ~/muse2api git status and run .venv/bin/pytest tests/test_tools.py -q, then report the exact result.",
    )
    assert cmd is not None
    assert "/Users/Gaurav_Batra/muse2api" in cmd
    assert "git status -s" in cmd
    assert ".venv/bin/python -m pytest tests/test_tools.py -q" in cmd
    assert "then report" not in cmd
    assert "pyright" not in cmd


def test_uncommitted_changes_command():
    cmd = _terminal_command_for_test("evaluate the uncommitted changes in muse2api")
    assert cmd is not None
    assert "git status -s && git diff --stat" in cmd


def test_claude_code_capitalized_tool_arg_adaptation():
    claude_tools = ["Bash", "Read", "Edit", "Write"]
    calls, _ = extract_tool_calls(
        '<tool_call>{"name": "edit", "arguments": {"path": "/repo/a.py", '
        '"oldString": "x = 1", "newString": "x = 2"}}</tool_call>',
        claude_tools,
    )
    assert calls is not None
    assert calls[0]["function"]["name"] == "Edit"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["file_path"] == "/repo/a.py"
    assert args["old_string"] == "x = 1"
    assert args["new_string"] == "x = 2"


def test_codebase_access_refusal_synthesizes_git_status():
    cmd = _terminal_command_for_test(
        "do you have the access to my entire codebase and can work if needed some edits?"
    )
    assert cmd is not None
    assert "git status -s" in cmd


