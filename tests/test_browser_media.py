"""Tab pool of the browser driver, with Chromium replaced by fake tabs."""

from __future__ import annotations

import itertools

import pytest
from tests.test_browser_tabs import _noop, _ready
from tests.test_browser_tabs import fast as fast  # noqa: F401

from muse2api.accounts import Account
from muse2api.config import Settings
from muse2api.drivers.base import ChatRequest
from muse2api.drivers.browser.driver import BrowserDriver, _Tab


class _FakeSession:
    closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def driver(tmp_path, monkeypatch) -> BrowserDriver:
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path, account_max_concurrency=2))  # type: ignore[call-arg]
    ids = itertools.count()

    async def fake_open(account: Account) -> _Tab:
        return _Tab(account.id, "ctx", f"t{next(ids)}", _FakeSession())  # type: ignore[arg-type]

    monkeypatch.setattr(drv, "_open_tab", fake_open)
    return drv


ACC = Account(id="a0", cookies={"hatch_sess": "x"})



async def _run_begin_chat(driver, monkeypatch, tab, req, on_thread=True):
    """Drive _begin_chat with CDP-touching steps stubbed; returns (sent, new_thread)."""
    sent = []
    new_thread = []

    async def fake_new(t):
        new_thread.append(t)

    async def fake_state(t):
        return {}

    async def fake_attach(t, images):
        pass

    async def fake_send(t, prompt):
        sent.append(prompt)

    async def fake_on(t):
        return on_thread

    async def spy_checkout(account, prefer=None):
        spy_checkout.prefer = prefer  # type: ignore[attr-defined]
        return tab

    monkeypatch.setattr(driver, "_checkout", spy_checkout)
    monkeypatch.setattr(driver, "_new_thread", fake_new)
    monkeypatch.setattr(driver, "_state", fake_state)
    monkeypatch.setattr(driver, "_attach", fake_attach)
    monkeypatch.setattr(driver, "_send", fake_send)
    monkeypatch.setattr(driver, "_on_thread", fake_on)
    await driver._begin_chat(ACC, req)
    return sent, new_thread, spy_checkout.prefer  # type: ignore[attr-defined]


async def test_anonymous_chat_prefers_a_stateless_tab(driver, monkeypatch):
    fresh = _Tab(ACC.id, "ctx", "t0", _FakeSession())  # type: ignore[arg-type]
    sent, _, prefer = await _run_begin_chat(
        driver, monkeypatch, fresh,
        ChatRequest(prompt="hi", model="muse-chat", turns=[("user", "hi")]),
    )
    used = _Tab(ACC.id, "ctx", "t1", _FakeSession())  # type: ignore[arg-type]
    used.hint, used.turns = "", [("user", "hi")]
    assert prefer(used) is False
    assert prefer(fresh) is True
    assert sent == ["hi"]  # new thread, full prompt


async def test_anonymous_chat_never_continues_an_unowned_thread(driver, monkeypatch):
    # History lines up with the tab's thread, but with no `user` there is no
    # way to know it is the same client, so it must not continue it.
    tab = _Tab(ACC.id, "ctx", "t0", _FakeSession())  # type: ignore[arg-type]
    tab.hint, tab.turns = "", [("user", "hi")]
    tab.thread_url = "https://muse.ai/chat/abc"
    sent, new_thread, _ = await _run_begin_chat(
        driver, monkeypatch, tab,
        ChatRequest(prompt="FULL", model="muse-chat",
                    turns=[("user", "hi"), ("assistant", "hello"), ("user", "more")]),
    )
    assert new_thread  # opened a new thread instead of continuing
    assert sent == ["FULL"]  # full prompt, not the "more" delta


async def test_named_chat_still_continues_its_thread(driver, monkeypatch):
    tab = _Tab(ACC.id, "ctx", "t0", _FakeSession())  # type: ignore[arg-type]
    tab.hint, tab.turns = "alice", [("user", "hi")]
    tab.thread_url = "https://muse.ai/chat/abc"
    sent, new_thread, _ = await _run_begin_chat(
        driver, monkeypatch, tab,
        ChatRequest(prompt="FULL", model="muse-chat", conversation_hint="alice",
                    turns=[("user", "hi"), ("assistant", "hello"), ("user", "more")]),
    )
    assert not new_thread
    assert sent == ["more"]  # only the delta, on the same thread


async def _finish_chat(driver, fast, monkeypatch, req):
    """Run chat_stream to a finished reply on a fake thread; returns (tab, account)."""
    account = Account(id="a1", cookies={"hatch_sess": "x"})
    tab = _Tab(account.id, "ctx", "t0", _FakeSession())  # type: ignore[arg-type]
    tab.busy = True

    async def begin(acc, r):
        return tab, {"agentCount": 0, "lastText": ""}

    async def state(t, *, full: bool = False):
        return {"agentCount": 1, "lastText": "hello", "generating": False}

    async def href(t):
        return "https://muse.ai/thread/abc"

    monkeypatch.setattr(driver, "_begin_chat", begin)
    monkeypatch.setattr(driver, "_state", state)
    monkeypatch.setattr(driver, "_href", href)
    assert [d async for d in driver.chat_stream(account, req)] == ["hello"]
    return tab, account


async def test_anonymous_reply_is_not_kept(driver, fast, monkeypatch):
    tab, account = await _finish_chat(driver, fast, monkeypatch,
                                      ChatRequest(prompt="hi", model="muse-chat", turns=[("user", "hi")]))
    assert not tab.has_state and not tab.busy
    assert "hot_page" not in account.meta


async def test_named_reply_is_kept_for_the_next_turn(driver, fast, monkeypatch):
    tab, account = await _finish_chat(
        driver, fast, monkeypatch,
        ChatRequest(prompt="hi", model="muse-chat", conversation_hint="k:alice", turns=[("user", "hi")]))
    assert tab.hint == "k:alice" and tab.thread_url == "https://muse.ai/thread/abc"
    assert account.meta["hot_page"]["hint"] == "k:alice"


async def test_multi_bubble_reply_preserves_opening_of_second_bubble(driver, fast, monkeypatch):
    """When muse.ai puts prose in bubble 1 and an action JSON in bubble 2, keep both intact."""
    account = Account(id="a1", cookies={"hatch_sess": "x"})
    tab = _Tab(account.id, "ctx", "t0", _FakeSession())  # type: ignore[arg-type]
    tab.busy = True
    states = iter([
        {
            "agentCount": 1,
            "lastText": "Got the repo state — 53 modified files.",
            "bubbleTexts": ["Got the repo state — 53 modified files."],
            "generating": True,
        },
        {
            "agentCount": 2,
            "lastText": 'action\n[{"action": "shell", "args": {"command": "pytest -q"}}]',
            "bubbleTexts": [
                "Got the repo state — 53 modified files.",
                'action\n[{"action": "shell", "args": {"command": "pytest -q"}}]',
            ],
            "generating": False,
        },
        {
            "agentCount": 2,
            "lastText": 'action\n[{"action": "shell", "args": {"command": "pytest -q"}}]',
            "bubbleTexts": [
                "Got the repo state — 53 modified files.",
                'action\n[{"action": "shell", "args": {"command": "pytest -q"}}]',
            ],
            "generating": False,
        },
    ])
    last_state = {"agentCount": 2, "generating": False,
                  "lastText": 'action\n[{"action": "shell", "args": {"command": "pytest -q"}}]',
                  "bubbleTexts": [
                      "Got the repo state — 53 modified files.",
                      'action\n[{"action": "shell", "args": {"command": "pytest -q"}}]',
                  ]}

    async def begin(acc, r):
        return tab, {"agentCount": 0, "lastText": "", "bubbleTexts": []}

    async def state(t, *, full: bool = False):
        return next(states, last_state)

    monkeypatch.setattr(driver, "_begin_chat", begin)
    monkeypatch.setattr(driver, "_state", state)
    out = "".join([
        d async for d in driver.chat_stream(
            account, ChatRequest(prompt="go", model="muse-chat", turns=[("user", "go")]),
        )
    ])
    assert "Got the repo state — 53 modified files." in out
    assert '[{"action": "shell", "args": {"command": "pytest -q"}}]' in out


async def test_anonymous_chat_does_not_restore_the_saved_thread(driver, monkeypatch):
    tab = _Tab(ACC.id, "ctx", "t0", _FakeSession())  # type: ignore[arg-type]
    account = Account(id="a2", cookies={"hatch_sess": "x"},
                      meta={"hot_page": {"hint": "k:alice", "turns": [["user", "hi"]],
                                         "url": "https://muse.ai/thread/abc", "image_count": 0}})
    monkeypatch.setattr(driver, "_checkout", lambda acc, prefer=None: _ready(tab))
    for name in ("_new_thread", "_attach", "_send"):
        monkeypatch.setattr(driver, name, _noop)
    monkeypatch.setattr(driver, "_state", lambda t: _ready({}))
    await driver._begin_chat(account, ChatRequest(prompt="hi", model="muse-chat", turns=[("user", "hi")]))
    assert not tab.has_state  # alice's saved thread stays out of an anonymous tab
    assert account.meta["hot_page"]["hint"] == "k:alice"
