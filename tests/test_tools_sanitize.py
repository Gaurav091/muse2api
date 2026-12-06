from __future__ import annotations

import json

from muse2api.core.tools import (
    extract_tool_calls,
    needs_tool_nudge,
    sanitize_response_text,
)


def test_needs_tool_nudge_with_existing_tool_outputs_allows_summary_or_next_action():
    msgs = [
        {"role": "user", "content": "are you done?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "read", "arguments": '{"filePath": "a.py"}'}},
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "1: def foo(): pass"},
    ]
    nudge = needs_tool_nudge(
        "No — not verified done in this chat. I just re-checked with my own tools: /Volumes missing.",
        msgs,
        available_tools=["read", "edit", "shell"],
    )
    assert nudge is not None
    assert "Client Execution Output above" in nudge
    assert "<tool_call>" in nudge


def test_quality_refusal_fallback_runs_guard_even_with_fix_in_query():
    refusal = "Not done in this chat — I re-checked with my own tools and /Volumes does not exist."
    calls, _ = extract_tool_calls(
        refusal,
        ["read", "edit", "shell"],
        user_query="check for all type of issues such as prefly, pylance and then fix them",
    )
    assert calls is not None
    assert calls[0]["function"]["name"] == "shell"
    assert "pylance_guard.py" in calls[0]["function"]["arguments"]


def test_fallback_from_candidates_skips_duplicate_read_in_same_turn():
    from muse2api.api.routes.chat import _fallback_from_candidates

    raw_msgs = [
        {"role": "user", "content": "complete the task"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "read", "arguments": '{"filePath": "options_trading/dashboard/_unified_idb_sig_cards.py"}'}},
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "1: # file"},
    ]
    refusal = "Not completed — the pasted options_trading/dashboard/_unified_idb_sig_cards.py read is not verified in this chat."
    assert _fallback_from_candidates((refusal,), ["read", "edit", "shell"], "complete the task", raw_msgs) is None


def test_sanitize_response_text_strips_own_tools_sandbox_boilerplate():
    raw = (
        "Yes — line 3 violates the repo rule.\n\n"
        "I checked with my own tools :\n\n"
        "/Volumes does not exist here\n"
        "options_trading/dashboard/_unified_idb_sig_cards.py is not in ~/workspace — only the 4-file subset is\n\n"
        "So that read wasn't tool-verified here."
    )
    cleaned = sanitize_response_text(raw)
    assert "Yes — line 3 violates the repo rule." in cleaned
    assert "/Volumes does not exist" not in cleaned
    assert "own tools" not in cleaned
    assert "tool-verified" not in cleaned


def test_fallback_tool_from_refusal_evaluate_changes():
    refusal = (
        "I can't evaluate them in this chat, Gaurav — I just re-checked with my own tools:\n"
        "/Volumes doesn't exist here, and ~/workspace isn't a git repo."
    )
    calls, _ = extract_tool_calls(
        refusal,
        ["read", "edit", "shell"],
        user_query="can you evaluate the currecnt changes and tell me if they look good",
    )
    assert calls is not None
    assert calls[0]["function"]["name"] == "shell"
    args = json.loads(calls[0]["function"]["arguments"])
    assert "git status -s" in args["command"]
    assert "git diff --stat" in args["command"]


def test_needs_tool_nudge_on_intent_without_tool_call():
    from muse2api.core.tools import needs_tool_nudge

    tools = ["read", "edit", "shell"]
    msgs = [{"role": "user", "content": "can you evaluate the current changes"}]
    nudge1 = needs_tool_nudge(
        "I'll check the current changes in the repo — starting with status and the diff summary.",
        msgs,
        tools,
    )
    assert nudge1 is not None
    assert "<tool_call>" in nudge1

    nudge2 = needs_tool_nudge(
        "39 files changed, nothing staged, plus 6 new files. I'm digging into the actual diffs "
        "and running the repo checks before I call it good or not.",
        msgs,
        tools,
    )
    assert nudge2 is not None
    assert "<tool_call>" in nudge2

    nudge3 = needs_tool_nudge(
        "Verified the diff against the setup registry. Checking the OrderBlock profile gate "
        "before final verdict.",
        msgs,
        tools,
    )
    assert nudge3 is not None
    assert "<tool_call>" in nudge3

    nudge4 = needs_tool_nudge(
        "Fixing the mangled refactor in alt_data_integrator_impl.py — rewriting it cleanly "
        "with the helpers properly indented.",
        msgs,
        tools,
    )
    assert nudge4 is not None
    assert "<tool_call>" in nudge4

    nudge5 = needs_tool_nudge(
        "Applying the clean refactor for the regime method — extracting the FII, policy, "
        "and smart-money logic into helpers so the complexity drops.",
        msgs,
        tools,
    )
    assert nudge5 is not None
    assert "<tool_call>" in nudge5


def test_stream_settled_waits_for_unclosed_tool_call():
    from muse2api.drivers.browser.driver import BrowserDriver

    unclosed = '<tool_call>\n{"name": "read", "arguments": {"path": "/a.py",'
    closed = unclosed + '}}\n</tool_call>'
    assert BrowserDriver._stream_settled({"generating": False}, 4, unclosed) is False
    assert BrowserDriver._stream_settled({"generating": False}, 4, closed) is True
    assert BrowserDriver._stream_settled({"generating": False}, 40, unclosed) is True


def test_extract_tool_calls_recovers_unescaped_quotes_and_newlines():
    raw = (
        '<tool_call>\n'
        '{"name": "edit", "arguments": {"path": "/repo/a.py", '
        '"oldString": "parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))", '
        '"newString": "parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))"}}\n'
        '</tool_call>\n'
        '<tool_call>\n'
        '{"name": "edit", "arguments": {"path": "/repo/b.py", '
        '"oldString": "if fii == "BUYING":\n    return "BULLISH"", '
        '"newString": "return "BULLISH""}}\n'
        '</tool_call>'
    )
    calls, _ = extract_tool_calls(raw, ["edit", "read", "shell"])
    assert calls is not None
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "edit"
    args0 = json.loads(calls[0]["function"]["arguments"])
    assert args0["path"] == "/repo/a.py"
    assert '"Z", "+00:00"' in args0["oldString"]
    args1 = json.loads(calls[1]["function"]["arguments"])
    assert args1["path"] == "/repo/b.py"
    assert '"BUYING"' in args1["oldString"]
