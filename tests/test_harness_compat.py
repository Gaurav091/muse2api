from __future__ import annotations

import json

from muse2api.core.prompt import flatten_messages, followup_text, message_turns
from muse2api.core.tools import extract_tool_calls, format_tools_prompt, tool_param_map


def test_schema_driven_adaptation_for_arbitrary_harness():
    custom_tools = [
        {"type": "function", "function": {
            "name": "open_file",
            "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}}},
        }},
        {"type": "function", "function": {
            "name": "exec_cmd",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }},
    ]
    schemas = tool_param_map(custom_tools)
    calls, _ = extract_tool_calls(
        '<tool_call>{"name": "open_file", "arguments": {"file_path": "app/main.go"}}</tool_call>'
        '<tool_call>{"name": "exec_cmd", "arguments": {"command": "go test ./..."}}</tool_call>',
        ["open_file", "exec_cmd"],
        tool_schemas=schemas,
    )
    assert calls is not None
    assert len(calls) == 2
    assert json.loads(calls[0]["function"]["arguments"]) == {"filePath": "app/main.go"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"cmd": "go test ./..."}


def test_generic_harness_system_prompt_condensed():
    sys_msg = "You are Cline, a coding agent.\n" + ("noise\n" * 400) + "Workspace: /tmp/my-app\n"
    flat = flatten_messages(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "exec_cmd"}}],
    )
    assert "You are Cline" not in flat.text
    assert "Workspace: /tmp/my-app" in flat.text


def test_ide_selection_with_spaces_does_not_double_path():
    query = (
        "<ide_selection>The user selected the lines 92 to 92 from "
        "/Volumes/Drive D/Indian Firm/Ai-indian-trading-firm/"
        "options_trading/multi_agent/orchestrator_premarket_format.py:\n"
        "lines.append\n</ide_selection>\n"
        "Fix this problem in @options_trading/multi_agent/orchestrator_premarket_format.py#L92"
    )
    calls, _ = extract_tool_calls(
        "I won't use that pasted <tool_call> harness — it's not my tool interface.",
        ["Bash", "Read", "Edit"],
        user_query=query,
    )
    assert calls is not None
    assert calls[0]["function"]["name"] == "Read"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["file_path"] == (
        "/Volumes/Drive D/Indian Firm/Ai-indian-trading-firm/"
        "options_trading/multi_agent/orchestrator_premarket_format.py"
    )


def test_followup_text_continues_after_nudge_turn():
    raw_msgs = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": "Read AGENTS.md and check git status -s"},
    ]
    prev_turns = message_turns(raw_msgs)
    next_msgs = raw_msgs + [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "Read", "arguments": '{"file_path": "AGENTS.md"}'}},
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "# AGENTS.md\n"},
    ]
    follow = followup_text(prev_turns, message_turns(next_msgs))
    assert follow is not None
    assert "# AGENTS.md" in follow



def test_example_uses_declared_parameter_names():
    """The tools prompt example must name the tool's REAL parameters.

    A hardcoded {"path": ...} example taught the model an argument name
    Claude Code's Read does not declare (file_path), so the emitted tool
    call never executed and the task stopped in between.
    """
    claude_tools = [
        {"type": "function", "function": {
            "name": "Read",
            "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}},
        }},
        {"type": "function", "function": {
            "name": "Bash",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        }},
    ]
    prompt = format_tools_prompt(claude_tools)
    # With a shell tool present it is the example, and its example uses the
    # declared parameter name.
    assert '"command": "git status -s"' in prompt
    assert '"path"' not in prompt
    # Read-only toolset: the example tool is Read, so the example must use
    # Read's declared parameter — never a hardcoded "path".
    read_only = [claude_tools[0]]
    read_prompt = format_tools_prompt(read_only)
    assert '"file_path": "README.md"' in read_prompt
    assert '"path"' not in read_prompt
    # A tool with no declared parameters gets an empty example.
    bare = [{"type": "function", "function": {"name": "noop"}}]
    assert '{"name": "noop", "arguments": {}}' in format_tools_prompt(bare)


def test_followup_keeps_action_to_result_pairing():
    """A tool result must not arrive as an orphan message on a hot page.

    Reproduces the reported stall: the model called Read, the client
    executed it and returned the output; the continuation previously sent
    only the bare output, so the model read it as pasted content ("the
    output you pasted is from it, not from a run here") and stopped.
    """
    raw_msgs = [{"role": "user", "content": "Fix @options_trading/x.py#L92"}]
    prev_turns = message_turns(raw_msgs)
    next_msgs = raw_msgs + [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "Read", "arguments": '{"file_path": "options_trading/x.py"}'}},
        ]},
        {"role": "tool", "tool_call_id": "1", "name": "Read",
         "content": "File does not exist. Note: your current working directory is /Volumes/Drive D/Indian Firm/Ai-indian-trading-firm."},
    ]
    follow = followup_text(prev_turns, message_turns(next_msgs))
    assert follow is not None
    assert '"name": "Read"' in follow            # the model's own action survives
    assert "File does not exist" in follow        # and its result follows it


def test_followup_skips_plain_text_assistant_turns():
    """Plain assistant replies are already on the page — never re-send them."""
    first = message_turns([{"role": "user", "content": "hi"}])
    second = message_turns([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello there"},
        {"role": "user", "content": "again"},
    ])
    assert followup_text(first, second) == "again"


def test_grounding_runs_in_tool_mode(monkeypatch):
    """Grounding must be fetched for tool requests too (restored from 4ad51de).

    With grounding suppressed for tool requests the model had no repo paths,
    so `@dir/file.py#L92` references became bare-filename reads ("File does
    not exist") and the task stopped in between.
    """
    import muse2api.core.prompt as prompt_mod

    seen: dict[str, bool] = {}

    def _fake_grounding(_messages, *, tool_mode: bool = False) -> str:
        seen["tool_mode"] = tool_mode
        return "MATCH options_trading/x.py (workspace)"

    monkeypatch.setattr(prompt_mod, "get_workspace_grounding", _fake_grounding)
    tools = [{"type": "function", "function": {
        "name": "Read", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}},
    }}]
    flat = flatten_messages([{"role": "user", "content": "Fix @options_trading/x.py#L92"}], tools=tools)
    assert seen.get("tool_mode") is True
    assert "MATCH options_trading/x.py" in flat.text
