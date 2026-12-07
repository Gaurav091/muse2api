"""Cross-harness compatibility matrix: Claude Code, Hermes, opencode, Cline,
Codex, Cursor, Roo Code, Windsurf.

Each harness differs in three places that must all work together:
  1. its SYSTEM PREAMBLE (condensed to project guidance, never a conflict),
  2. its TOOL PARAMETER NAMES (the prompt example must teach the declared
     names — a hardcoded example taught wrong names and stalled tasks),
  3. its TOOL NAME and ARGUMENT SPELLINGS in the model's reply (aliases
     must resolve to the client's declared tool, and adapt to its schema).

A dropped alias silently kills the loop mid-task — the same stall class the
user reported through Claude Code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from tests.test_browser_tabs import driver as driver  # noqa: F401

import muse2api.core.prompt as prompt_mod
from muse2api.core._tools_adapt import _adapt_tool_args, _normalize_tool_name
from muse2api.core._tools_constants import _XML_OPEN
from muse2api.core._tools_prompt import _pick_tool, format_tools_prompt
from muse2api.core.prompt import flatten_messages
from muse2api.core.tools import extract_tool_calls
from muse2api.drivers.browser._driver_types import Tab


def _fn(name: str, props: dict, required: list | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": props, "required": required or list(props)},
        },
    }


def _block(name: str, args: dict) -> str:
    """One tool call in the harness's block format (one JSON object per block)."""
    body = json.dumps({'name': name, 'arguments': args})
    close = '</' + _XML_OPEN[1:]
    return _XML_OPEN + chr(10) + body + chr(10) + close


def _run_call(tools: list[dict], reply: str, available: list[str],
              schemas: dict | None = None) -> list[tuple[str, dict]]:
    """Parse a model reply into (tool_name, adapted_args) as the client would run it."""
    calls, _ = extract_tool_calls(reply, available, tool_schemas=schemas)
    assert calls is not None, "no tool calls parsed from the reply"
    out = []
    for c in calls:
        fn = c["function"]
        name = _normalize_tool_name(fn["name"], available)
        assert name is not None, f"tool alias {fn['name']!r} dropped for {available}"
        args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        keys = set(schemas.get(name, set())) if schemas else None
        out.append((name, _adapt_tool_args(name, args, keys)))
    return out


def test_claude_code_shape() -> None:
    tools = [
        _fn("Read", {"file_path": {"type": "string"}}, ["file_path"]),
        _fn("Edit", {"file_path": {"type": "string"}, "old_string": {"type": "string"},
                     "new_string": {"type": "string"}}),
        _fn("Bash", {"command": {"type": "string"}}, ["command"]),
        _fn("Glob", {"pattern": {"type": "string"}}, ["pattern"]),
    ]
    schemas = {"Read": {"file_path"}, "Bash": {"command"}, "Glob": {"pattern"}}
    out = _run_call(
        tools,
        "Reading it.\n" + _block("Read", {"filePath": "AGENTS.md"}) + "\n"
        + _block("Bash", {"command": "git status -s"}),
        ["Read", "Edit", "Bash", "Glob"],
        schemas,
    )
    assert out[0] == ("Read", {"file_path": "AGENTS.md"})   # camelCase adapted
    assert out[1] == ("Bash", {"command": "git status -s"})


def test_hermes_shape() -> None:
    tools = [
        _fn("terminal", {"command": {"type": "string"}}, ["command"]),
        _fn("read_file", {"path": {"type": "string"}}, ["path"]),
        _fn("write_file", {"path": {"type": "string"}, "content": {"type": "string"}}),
        _fn("patch", {"path": {"type": "string"}, "old_string": {"type": "string"},
                      "new_string": {"type": "string"}}),
        _fn("search_files", {"pattern": {"type": "string"}, "file_glob": {"type": "string"}}),
    ]
    available = ["terminal", "read_file", "write_file", "patch", "search_files"]
    out = _run_call(
        tools,
        _block("read_file", {"path": "AGENTS.md"}) + "\n"
        + _block("patch", {"path": "a.py", "oldString": "1", "newString": "2"}),
        available,
    )
    assert out[0] == ("read_file", {"path": "AGENTS.md"})
    # camelCase patch keys adapt back to Hermes' snake_case
    assert out[1] == ("patch", {"path": "a.py", "old_string": "1", "new_string": "2"})


def test_opencode_shape() -> None:
    tools = [
        _fn("shell", {"command": {"type": "string"}}, ["command"]),
        _fn("read", {"path": {"type": "string"}}, ["path"]),
        _fn("write", {"path": {"type": "string"}, "content": {"type": "string"}}),
        _fn("edit", {"path": {"type": "string"}, "oldText": {"type": "string"},
                     "newText": {"type": "string"}}),
        _fn("grep", {"pattern": {"type": "string"}, "include": {"type": "string"}}),
        _fn("list", {"path": {"type": "string"}}),
    ]
    available = ["shell", "read", "write", "edit", "grep", "list"]
    schemas = {"edit": {"path", "oldText", "newText"}, "grep": {"pattern", "include"}}
    out = _run_call(
        tools,
        _block("edit", {"path": "a.py", "old_string": "1", "new_string": "2"}) + "\n"
        + _block("grep", {"pattern": "TODO", "file_glob": "*.py"}),
        available,
        schemas,
    )
    assert out[0] == ("edit", {"path": "a.py", "oldText": "1", "newText": "2"})
    assert out[1] == ("grep", {"pattern": "TODO", "include": "*.py"})
    # the model's natural list names must reach opencode's `list`
    assert _pick_tool(available, "glob") == "list"
    assert _pick_tool(available, "list_files") == "list"


def test_cline_shape() -> None:
    tools = [
        _fn("execute_command", {"command": {"type": "string"}}, ["command"]),
        _fn("read_file", {"path": {"type": "string"}}, ["path"]),
        _fn("write_to_file", {"path": {"type": "string"}, "content": {"type": "string"}}),
        _fn("replace_in_file", {"path": {"type": "string"}}),
    ]
    available = ["execute_command", "read_file", "write_to_file", "replace_in_file"]
    out = _run_call(
        tools,
        _block("write_file", {"path": "a.py", "content": "x"}),
        available,
    )
    # the model naturally says write_file for write_to_file — that alias used to
    # resolve to None and drop the call mid-task
    assert out[0] == ("write_to_file", {"path": "a.py", "content": "x"})


def test_codex_cursor_roo_windsurf_shapes() -> None:
    # Codex CLI: shell + apply_patch
    codex = [_fn("shell", {"command": {"type": "string"}}),
             _fn("apply_patch", {"input": {"type": "string"}})]
    out = _run_call(
        codex,
        _block("patch", {"input": "*** Begin Patch"}),
        ["shell", "apply_patch"],
    )
    assert out[0] == ("apply_patch", {"input": "*** Begin Patch"})

    # Roo Code: execute_command + read_file + write_to_file
    roo = [_fn("execute_command", {"command": {"type": "string"}}),
           _fn("read_file", {"path": {"type": "string"}}),
           _fn("write_to_file", {"path": {"type": "string"}, "content": {"type": "string"}})]
    out = _run_call(
        roo,
        _block("write_file", {"path": "a.py", "content": "x"}),
        ["execute_command", "read_file", "write_to_file"],
    )
    assert out[0] == ("write_to_file", {"path": "a.py", "content": "x"})

    # Cursor / Windsurf: run_command + str_replace_editor
    cursor = [_fn("run_command", {"command": {"type": "string"}}),
              _fn("str_replace_editor", {"path": {"type": "string"}})]
    out = _run_call(
        cursor,
        _block("edit", {"path": "a.py"}),
        ["run_command", "str_replace_editor"],
    )
    assert out[0] == ("str_replace_editor", {"path": "a.py"})


def test_harness_preambles_are_condensed_not_refused(monkeypatch) -> None:
    """Each harness's system marker condenses to project guidance, never to a conflict."""

    def _fake_grounding(_messages, *, tool_mode: bool = False) -> str:
        return "MATCH /repo/AGENTS.md (workspace)"

    monkeypatch.setattr(prompt_mod, "get_workspace_grounding", _fake_grounding)
    cases = {
        "claude code": "You are Claude Code, Anthropic's official CLI for Claude.",
        "hermes": "You are Hermes Agent, built by Nous Research.",
        "opencode": "You are running in opencode, a terminal coding agent.",
        "cline": "You are Cline, a coding agent.",
        "cursor": "You are Cursor, an AI coding assistant.",
        "codex": "You are Codex, based on GPT.",
        "roo": "You are Roo, a coding agent.",
        "windsurf": "You are Windsurf, an AI IDE assistant.",
    }
    for label, preamble in cases.items():
        flat = flatten_messages(
            [{"role": "system", "content": f"{preamble}\nWorking directory: /repo"},
             {"role": "user", "content": "hi"}],
            tools=[_fn("Read", {"file_path": {"type": "string"}})],
        )
        low = flat.text.lower()
        assert "/repo" in flat.text, f"{label}: workspace grounding lost"
        assert f"you are {label}" not in low or "project guidelines" in low, (
            f"{label}: conflicting agent preamble survived"
        )


def test_examples_teach_declared_parameter_names() -> None:
    assert '"path": "README.md"' in format_tools_prompt([_fn("read_file", {"path": {"type": "string"}})])
    claude = format_tools_prompt([_fn("Read", {"file_path": {"type": "string"}})])
    assert '"file_path": "README.md"' in claude
    assert '"path":' not in claude.replace('"file_path":', "")
    assert '{"name": "noop", "arguments": {}}' in format_tools_prompt([_fn("noop", {})])


def test_reply_text_handles_truncated_bubble_window():
    """The DOM read returns only the tail bubbles; the reply slice must survive.

    A thread with 30 prior bubbles reads back the last 6; a reply that adds
    bubble 31 must still return the new text, not the wrong slice.
    """
    from muse2api.drivers.browser._driver_stream import _reply_text

    st = {
        "agentCount": 31,
        "bubbleTexts": ["t25", "t26", "t27", "t28", "t29", "NEW REPLY"],
        "lastText": "NEW REPLY",
    }
    assert _reply_text(st, 30) == "NEW REPLY"
    # A multi-bubble reply (31 and 32 both new) joins the new ones only.
    st2 = {
        "agentCount": 32,
        "bubbleTexts": ["t26", "t27", "t28", "t29", "NEW A", "NEW B"],
    }
    assert _reply_text(st2, 30) == "NEW A\n\nNEW B"
    # Pre-restart shapes (no agentCount) keep the old full-list slicing.
    st3 = {"agentCount": 0, "bubbleTexts": ["old", "new"], "lastText": "new"}
    assert _reply_text(st3, 1) == "new"
    # Nothing new -> fall back to lastText.
    st4 = {"agentCount": 5, "bubbleTexts": ["a"] * 5, "lastText": ""}
    assert _reply_text(st4, 5) == ""


def test_chat_state_reads_a_bounded_tail_and_caches_scrollers():
    """The poll-time DOM read must not walk the whole DOM on every poll."""
    from muse2api.drivers.browser import dom
    from muse2api.drivers.browser._driver_types import STABLE_POLLS_DONE

    assert dom.BUBBLE_READ_LIMIT <= 8
    assert f"bubbles.length - {dom.BUBBLE_READ_LIMIT}" in dom.CHAT_STATE
    assert "window.__muse_scrollers" in dom.CHAT_STATE          # cached scrollers
    assert "generating ? ''" in dom.CHAT_STATE                  # body.innerText gated
    assert STABLE_POLLS_DONE == 2                               # tail settled in ~0.3s
    assert "e.scrollHeight" in dom.CHAT_STATE                   # growth-guarded scroll


def test_state_drain_is_the_fast_path_with_a_reconciliation_net():
    """The stream poll drains the observer queue; a periodic full read reconciles."""
    from muse2api.drivers.browser import dom
    from muse2api.drivers.browser._driver_hot import _state
    from muse2api.drivers.browser._driver_types import POLL_INTERVAL, _StreamState

    class _FakeSession:
        def __init__(self, drain_results):
            self.results = list(drain_results)
            self.calls = 0

        async def evaluate(self, script):
            self.calls += 1
            if script == dom.STATE_DRAIN and self.results:
                return self.results.pop(0)
            return {"lastText": "full-read", "agentCount": 3, "bubbleTexts": ["a", "b", "full-read"]}

    class _Tab:
        def __init__(self, session):
            self.session = session

    class _Drv:
        _reconcile_due = False

        @staticmethod
        def _quota_hint_snippet(tail):
            return None

    async def _run():
        # Fast path: a drained snapshot returns without the full read.
        sess = _FakeSession([{"agentCount": 2, "lastText": "hi", "bubbleTexts": ["hi"]}])
        st = await _state(_Drv(), cast(Tab, _Tab(sess)))
        assert st == {"agentCount": 2, "lastText": "hi", "bubbleTexts": ["hi"]}
        assert sess.calls == 1

        # Drain returns null (nothing changed): no DOM walk, empty state.
        sess = _FakeSession([None])
        st = await _state(_Drv(), cast(Tab, _Tab(sess)))
        assert st == {}
        assert sess.calls == 1

        # full=True forces the legacy read (the periodic reconciliation).
        sess = _FakeSession([{"agentCount": 9, "lastText": "stale", "bubbleTexts": []}])
        st = await _state(_Drv(), cast(Tab, _Tab(sess)), full=True)
        assert st["lastText"] == "full-read"
        assert sess.calls == 1

    import asyncio

    asyncio.run(_run())

    assert POLL_INTERVAL <= 0.05                       # cheap drain, fast wakeups
    assert "MutationObserver" in dom.STATE_DRAIN       # in-page compute
    assert "window.__muse_queue" in dom.STATE_DRAIN    # queue drain
    st = _StreamState(base_count=0, base_text="", started=0.0)
    assert st.polls == 0                               # reconcile counter exists


def test_net_capture_is_off_by_default_and_logs_xhr(monkeypatch):
    """The HTTP-driver spike capture never alters the request path."""
    import logging

    from muse2api.drivers.browser import _net_capture

    monkeypatch.delenv("MUSE2API_NET_CAPTURE", raising=False)
    monkeypatch.setattr(_net_capture, "_ENV_ANCHOR", Path("/nonexistent/.env"))
    monkeypatch.setattr(_net_capture, "_env_cache", None)
    assert _net_capture.capture_enabled() is False
    assert _net_capture._interesting("https://muse.ai/app.js?v=1") is False
    assert _net_capture._interesting("https://example.com/api/chat") is True

    captured: list[str] = []

    class _Rec(logging.Handler):
        def emit(self, record):
            captured.append(record.getMessage())

    rec = _Rec()
    _net_capture.log.addHandler(rec)
    try:
        monkeypatch.setenv("MUSE2API_NET_CAPTURE", "1")
        _net_capture._on_request({
            "params": {"type": "Fetch", "request": {
                "method": "POST", "url": "https://muse.ai/api/chat/send",
                "postData": '{"prompt":"hi"}',
            }},
        })
        _net_capture._on_request({
            "params": {"type": "Script", "request": {
                "method": "GET", "url": "https://muse.ai/static/app.js",
            }},
        })
        # CDP hands listeners the params object directly (cdp._safe_callback)
        _net_capture._on_request({
            "type": "Fetch", "request": {
                "method": "GET", "url": "https://muse.ai/api/threads", "postData": "",
            },
        })
    finally:
        _net_capture.log.removeHandler(rec)

    assert len(captured) == 2
    assert "POST https://muse.ai/api/chat/send" in captured[0]
    assert 'body={"prompt":"hi"}' in captured[0]
    assert "GET https://muse.ai/api/threads" in captured[1]


def test_net_capture_reads_the_dot_env_fallback(tmp_path, monkeypatch):
    """pydantic loads .env into Settings, so os.environ alone misses the flag."""
    from muse2api.drivers.browser import _net_capture

    monkeypatch.delenv("MUSE2API_NET_CAPTURE", raising=False)
    env = tmp_path / ".env"
    env.write_text("MUSE2API_WARM_THREADS=2\nMUSE2API_NET_CAPTURE=1\n", encoding="utf-8")
    monkeypatch.setattr(_net_capture, "_ENV_ANCHOR", env)
    monkeypatch.setattr(_net_capture, "_env_cache", None)

    assert _net_capture.capture_enabled() is True
    env.write_text("MUSE2API_WARM_THREADS=2\n", encoding="utf-8")
    monkeypatch.setattr(_net_capture, "_env_cache", None)
    assert _net_capture.capture_enabled() is False


def test_driver_state_delegate_accepts_full_kwarg(driver):
    """The delegate path (driver._state) must forward `full` — the TypeError that
    stopped every streaming response lived in _BrowserDriverDelegates._state,
    which my direct _driver_hot test bypassed."""
    import asyncio

    from muse2api.drivers.browser.dom import STATE_DRAIN
    from muse2api.drivers.browser.driver import _Tab

    class _DrainSession:
        async def evaluate(self, script):
            if script == STATE_DRAIN:
                return None
            return {"lastText": "x", "agentCount": 1, "bubbleTexts": ["x"], "tail": ""}

    async def _run():
        tab = _Tab("acc", "ctx", "t0", cast("Any", _DrainSession()))
        st = await driver._state(tab)
        assert st == {}
        st = await driver._state(tab, full=True)
        assert st["lastText"] == "x"

    asyncio.run(_run())
