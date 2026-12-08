"""Browser-driver chat regressions over scripted pages.

Split from ``test_chat_fixes.py`` to keep both modules under the
250-line cap.
"""

from __future__ import annotations

import pytest

from muse2api.accounts.model import Account
from muse2api.drivers.base import ChatRequest
from muse2api.drivers.browser.driver import BrowserDriver, _Tab


class _PageSession:
    """Returns the scripted CHAT_STATE snapshots in order, repeating the last."""

    def __init__(self, texts: list[str]) -> None:
        self.states = [{"agentCount": 1, "lastText": text, "generating": False,
                        "tail": "", "attachments": []} for text in texts]

    async def evaluate(self, expr, **_):
        from muse2api.drivers.browser import dom

        if expr == dom.CHAT_STATE:
            return self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return {}


@pytest.fixture
def browser_driver(tmp_path, monkeypatch):
    import asyncio as _asyncio

    import muse2api.drivers.browser.driver as mod
    from muse2api.config import Settings

    real_sleep = _asyncio.sleep
    monkeypatch.setattr(mod.asyncio, "sleep", lambda s: real_sleep(0))
    return BrowserDriver(Settings(_env_file=None, data_dir=tmp_path))


def _rig(driver, monkeypatch, texts):
    tab = _Tab("a0", "ctx", "t", _PageSession(texts))

    async def fake_begin(account, req):
        return tab, {"agentCount": 0, "lastText": ""}

    monkeypatch.setattr(driver, "_begin_chat", fake_begin)
    return tab


async def test_browser_stream_moving_fence_joins_to_final(browser_driver, monkeypatch):
    snapshots = ["```py\na\n```", "```py\na\nb\n```", "```py\na\nb\nc\n```"]
    _rig(browser_driver, monkeypatch, snapshots)
    req = ChatRequest(prompt="x", model="muse-chat")
    joined = "".join([d async for d in browser_driver.chat_stream(Account(id="a0"), req)])
    assert joined == snapshots[-1]


async def test_browser_complete_returns_final_snapshot_not_stream_join(
        browser_driver, monkeypatch, caplog):
    import logging

    # "Hello world" is stably sent, then the page replaces the reply: the
    # stream can only keep its prefix (and must warn), while the non-stream
    # call returns the final snapshot itself.
    texts = ["Hello world", "Hello world!", "Goodbye!"]
    _rig(browser_driver, monkeypatch, texts)
    req = ChatRequest(prompt="x", model="muse-chat")
    account = Account(id="a0")
    with caplog.at_level(logging.WARNING, logger="muse2api.drivers.browser.driver"):
        joined = "".join([d async for d in browser_driver.chat_stream(account, req)])
    assert joined == "Hello world"
    assert "diverges from the streamed text" in caplog.text

    _rig(browser_driver, monkeypatch, texts)
    assert await browser_driver.chat_complete(account, req) == "Goodbye!"
