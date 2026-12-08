"""Runtime-side harness checks: DOM tail reads, observer drain, net capture.

Split from ``test_harness_matrix.py`` to keep both modules under the
250-line cap. The harness shape/preamble tests stay in that file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from tests.test_browser_tabs import driver as driver  # noqa: F401

from muse2api.drivers.browser._driver_types import Tab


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
