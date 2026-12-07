from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from muse2api.core.prompt import flatten_messages
from muse2api.core.tools import (
    extract_tool_calls,
    format_tools_prompt,
    synthesize_tool_response,
)


def test_synthesize_tool_response_ignores_previous_turns():
    messages = [
        {"role": "user", "content": "old turn check ruff"},
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "shell", "arguments": '{"command": "ruff check src"}'}},
            ],
        },
        {"role": "tool", "content": "All checks passed!\nINFO 0 errors"},
        {"role": "assistant", "content": "Previous checks passed."},
        {"role": "user", "content": "evaluate uncommitted changes and run tests"},
    ]
    assert synthesize_tool_response(messages) == ""


def test_run_command_fallback_rejects_english_prose():
    calls, _ = extract_tool_calls(
        "I can't do that in this chat, and I won't pretend I did.",
        ["shell", "read", "edit"],
        user_query="check again, run tests and let me know",
    )
    assert calls is None


def test_opencode_stream_nudge_recovery_and_no_fake_completion(
    client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch,
):
    responses = [
        "I checked — I can't do the whole repo in this chat, and I won't claim I did.",
        '<tool_call>{"name": "shell", "arguments": {"command": "git status -s"}}</tool_call>',
    ]

    async def mock_stream(account, req):
        yield responses.pop(0)

    monkeypatch.setattr(getattr(client.app, "state").services.gateway.driver, "chat_stream", mock_stream)
    opencode_tools = [
        {"type": "function", "function": {"name": n}}
        for n in ("edit", "glob", "grep", "read", "shell", "write")
    ]
    with client.stream("POST", "/v1/chat/completions", headers=auth, json={
        "model": "muse-chat",
        "messages": [
            {"role": "user", "content": "old turn"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "shell", "arguments": "{}"}}]},
            {"role": "tool", "content": "All checks passed!\n0 errors"},
            {"role": "user", "content": "evaluate uncommitted changes"},
        ],
        "tools": opencode_tools,
        "stream": True,
    }) as r:
        assert r.status_code == 200
        lines = [ln[6:] for ln in r.iter_lines() if ln.startswith("data: ")]
    chunks = [json.loads(x) for x in lines[:-1]]
    assert any(c["choices"] and c["choices"][0]["finish_reason"] == "tool_calls" for c in chunks)
    tc = next(
        c["choices"][0]["delta"]["tool_calls"][0]
        for c in chunks
        if c["choices"] and "tool_calls" in c["choices"][0]["delta"]
    )
    assert tc["function"]["name"] == "shell"
    assert "Ruff / Flake8" not in json.dumps(chunks)


def test_opencode_nudge_preserves_full_context_when_no_hint(
    client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch,
):
    seen_prompts: list[str] = []

    async def mock_stream(account, req):
        seen_prompts.append(req.prompt)
        if len(seen_prompts) == 1:
            yield "I re-checked in this chat, Gaurav — and I need to be straight about scope."
        else:
            yield 'action\n{"action": "shell", "args": {"command": ".venv/bin/pyrefly check src/"}}'

    monkeypatch.setattr(getattr(client.app, "state").services.gateway.driver, "chat_stream", mock_stream)
    opencode_tools = [{"type": "function", "function": {"name": n}} for n in ("shell", "read", "edit")]
    r = client.post("/v1/chat/completions", headers=auth, json={
        "model": "muse-chat",
        "messages": [{"role": "user", "content": "check repo for pyrefly issues"}],
        "tools": opencode_tools,
        "stream": False,
    })
    assert r.status_code == 200
    assert len(seen_prompts) == 2
    assert "check repo for pyrefly issues" in seen_prompts[1]
    body = r.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "shell"


def test_hermes_patch_snake_case_and_compact_33_tools():
    hermes_tools = [
        {"type": "function", "function": {"name": name, "description": "x" * 400}}
        for name in (
            "terminal", "read_file", "write_file", "patch", "search_files",
            *[f"kanban_extra_{i}" for i in range(28)],
        )
    ]
    prompt = format_tools_prompt(hermes_tools)
    assert "`terminal`" in prompt
    assert "`patch`" in prompt
    assert "kanban_extra_" in prompt
    assert "Other optional tools:" in prompt
    assert prompt.count("x" * 350) == 0

    # Hermes `patch` expects snake_case old_string/new_string even if Muse emits camelCase
    calls, _ = extract_tool_calls(
        'action\n{"action": "edit", "args": {"filePath": "a.py", "oldString": "1", "newString": "2"}}',
        ["terminal", "read_file", "write_file", "patch", "search_files"],
    )
    assert calls is not None
    assert calls[0]["function"]["name"] == "patch"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args == {"path": "a.py", "old_string": "1", "new_string": "2"}

    # Hermes system prompt preamble is condensed down to clean working directory line
    hermes_sys = "You are Hermes Agent, built by Nous Research.\n" + ("noise\n" * 100) + (
        "# Hermes runtime environment\nHost: macOS\nCurrent working directory: /Users/Gaurav_Batra/muse2api\nScratch directory: /tmp"
    )
    flat = flatten_messages(
        [{"role": "system", "content": hermes_sys}, {"role": "user", "content": "run pytest"}],
        tools=hermes_tools,
    )
    assert "Nous Research" not in flat.text
    assert "Scratch directory" not in flat.text
    assert "Current working directory: /Users/Gaurav_Batra/muse2api" in flat.text


def test_hermes_compound_read_and_git_refusal_synthesizes_both():
    refusal = "I checked with my own tools in this web chat — /Volumes doesn't exist here."
    query = (
        "Read the first 15 lines of options_trading/intraday_momentum/audit/_audit_signal_stats_impl.py "
        "and check git status -s in /Volumes/Drive D/Indian Firm/Ai-indian-trading-firm, then summarize both."
    )
    calls, _ = extract_tool_calls(refusal, ["terminal", "read_file", "patch"], user_query=query)
    assert calls is not None
    names = [c["function"]["name"] for c in calls]
    assert names == ["read_file", "terminal"]
    read_args = json.loads(calls[0]["function"]["arguments"])
    assert read_args["path"].endswith("options_trading/intraday_momentum/audit/_audit_signal_stats_impl.py")
    assert read_args["limit"] == 15


def test_long_170_message_opencode_session_compacts_under_budget():
    tools = [{"type": "function", "function": {"name": n}} for n in ("shell", "read", "edit")]
    msgs: list[dict[str, object]] = [
        {"role": "system", "content": "You are an AI agent running in OpenCode.\nWorking directory: /tmp"},
    ]
    for i in range(85):
        msgs.append({"role": "user", "content": f"step {i}"})
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"function": {"name": "read", "arguments": f'{{"path": "f{i}.py"}}'}},
        ]})
        msgs.append({"role": "tool", "tool_call_id": f"c_{i}", "content": ("line\n" * 600)})
    msgs.append({"role": "user", "content": "are you done?"})
    flat = flatten_messages(msgs, tools=tools)
    assert len(flat.text) <= 50_000
    assert "### Available Tools" in flat.text
    assert "are you done?" in flat.text
    assert "### Next Step" in flat.text
    assert "older message(s) omitted for length" in flat.text


def test_synthesize_tool_response_skips_raw_read_only_outputs():
    msgs = [
        {"role": "user", "content": "are you done?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "read", "arguments": '{"filePath": "a.py"}'}},
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "1: def foo():\n" + ("2:     pass\n" * 900)},
    ]
    assert synthesize_tool_response(msgs) == ""


def test_claude_code_system_prompt_is_condensed():
    big_preamble = "You are Claude Code, Anthropic's official CLI for Claude.\n" + ("noise\n" * 600)
    sys_msg = big_preamble + "Primary working directory: /Volumes/Drive D/Indian Firm/Ai-indian-trading-firm\n"
    flat = flatten_messages(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "check git status"},
        ],
        tools=[{"type": "function", "function": {"name": "Bash"}}],
    )
    assert "Anthropic's official CLI" not in flat.text
    assert "Primary working directory: /Volumes/Drive D/Indian Firm/Ai-indian-trading-firm" in flat.text


def test_nudge_with_existing_tool_outputs_asks_for_direct_answer():
    from muse2api.core._tools_nudge import needs_tool_nudge

    msgs = [
        {"role": "user", "content": "check git status"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "Bash", "arguments": '{"command": "git status -s"}'}},
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "M foo.py"},
    ]
    nudge = needs_tool_nudge(
        "/Volumes doesn't exist here and isn't mounted in this VM.",
        msgs,
        ["Bash", "Read", "Edit"],
    )
    assert nudge is not None
    assert "Answer the user's request directly using the Client Execution Output above" in nudge

