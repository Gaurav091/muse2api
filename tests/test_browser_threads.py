"""Tab pool of the browser driver, with Chromium replaced by fake tabs."""

from __future__ import annotations

import itertools

import pytest
from tests.test_browser_media import _run_begin_chat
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







# ---- opening a blank thread ----

class _NavSession(_FakeSession):
    """A muse.ai page whose router either lands on an empty /thread/new or is missing."""

    def __init__(self, router: bool) -> None:
        self.router = router
        self.sent: list[str] = []

    async def evaluate(self, expr, **_):
        from muse2api.drivers.browser import dom

        if expr == dom.SOFT_NEW_THREAD:
            return self.router
        if expr == dom.FRESH_THREAD:
            return True
        if expr == dom.PAGE_STATE:
            return {"ready": True}
        return {}

    async def send(self, method, params=None, **_):
        self.sent.append(method)
        return {}


async def test_new_thread_uses_the_page_router_without_reloading(driver, fast):
    tab = _Tab("a0", "ctx", "t", _NavSession(router=True))  # type: ignore[arg-type]
    tab.turns, tab.thread_url = [("user", "hi")], "https://muse.ai/thread/x"
    await driver._new_thread(tab)
    assert tab.session.sent == []  # type: ignore[attr-defined]
    assert not tab.has_state


async def test_new_thread_falls_back_to_a_full_navigation(driver, fast):
    tab = _Tab("a0", "ctx", "t", _NavSession(router=False))  # type: ignore[arg-type]
    await driver._new_thread(tab)
    assert tab.session.sent == ["Page.navigate"]  # type: ignore[attr-defined]


# ---- warm threads ----

async def test_chat_goes_into_a_warm_thread_without_opening_one(driver, monkeypatch):
    tab = _Tab(ACC.id, "ctx", "t0", _FakeSession())  # type: ignore[arg-type]
    tab.warm = True
    sent, new_thread, _ = await _run_begin_chat(
        driver, monkeypatch, tab,
        ChatRequest(prompt="FULL", model="muse-chat", turns=[("user", "hi")]),
    )
    assert not new_thread
    assert sent == ["FULL"]
    assert not tab.warm  # used up


async def test_checkout_hands_out_a_warm_tab_first(driver):
    cold, warm = await driver._checkout(ACC), await driver._checkout(ACC)
    warm.warm = True
    await driver._checkin(cold)
    await driver._checkin(warm)
    assert await driver._checkout(ACC, prefer=lambda t: not t.has_state) is warm


async def test_media_leaves_a_warm_tab_alone(driver, monkeypatch):
    warm = await driver._checkout(ACC)
    warm.warm = True
    await driver._checkin(warm)
    taken = []

    async def prepare(tab, prompt, images):
        taken.append(tab)
        raise RuntimeError("stop")

    monkeypatch.setattr(driver, "_prepare", prepare)
    with pytest.raises(RuntimeError):
        await driver._generate(ACC, "a cat", [], "image", 1, on_progress=None, cancel=None)
    assert taken and taken[0] is not warm and warm.warm


async def test_warming_keeps_a_slot_free_for_real_requests(tmp_path, monkeypatch):
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path, account_max_concurrency=2,  # type: ignore[call-arg]
                                 warm_threads=1))
    ids = itertools.count()

    async def fake_open(account):
        return _Tab(account.id, "ctx", f"t{next(ids)}", _FakeSession())  # type: ignore[arg-type]

    monkeypatch.setattr(drv, "_open_tab", fake_open)
    busy = await drv._checkout(ACC)
    assert await drv._checkout_for_warming(ACC) is None  # one slot left: keep it for a request
    await drv._checkin(busy)
    tab = await drv._checkout_for_warming(ACC)
    assert tab is not None and tab.busy
    tab.warm = True
    await drv._checkin(tab)
    assert await drv._checkout_for_warming(ACC) is None  # enough warm threads


class _CookieSession(_FakeSession):
    def __init__(self) -> None:
        self.cookies: dict[str, str] = {}

    async def send(self, method, params=None, **_):
        if method == "Network.setCookie":
            self.cookies[params["name"]] = params["value"]  # type: ignore[optional-subscript]
        return {}


async def test_renewal_rotates_cookies_in_place_and_keeps_tabs(driver, monkeypatch):
    from muse2api.drivers.base import SessionInfo
    from muse2api.drivers.browser import driver as mod

    async def renew(cookies, **_):
        return SessionInfo(ok=True, cookies={"hatch_sess": "rotated"})

    monkeypatch.setattr(mod.muse, "renew_session", renew)
    tab = await driver._checkout(ACC)
    tab.session = _CookieSession()
    tab.warm = True
    await driver._checkin(tab)
    await driver.renew_session(ACC)
    assert tab.session.cookies["hatch_sess"] == "rotated"
    assert not tab.closed and not tab.stale and tab.warm


async def test_new_named_conversation_takes_the_warm_tab_not_a_new_one(driver):
    warm = await driver._checkout(ACC)
    warm.warm = True
    await driver._checkin(warm)
    taken = []

    async def stop(t):
        taken.append(t)
        raise RuntimeError("stop")

    driver._state = stop
    with pytest.raises(RuntimeError):
        await driver._begin_chat(ACC, ChatRequest(prompt="hi", model="muse-chat",
                                                  conversation_hint="k:bob", turns=[("user", "hi")]))
    assert taken == [warm]


async def test_missing_warm_threads_are_taken_together(tmp_path, monkeypatch):
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path, account_max_concurrency=6,  # type: ignore[call-arg]
                                 warm_threads=3))
    ids = itertools.count()

    async def fake_open(account):
        return _Tab(account.id, "ctx", f"t{next(ids)}", _FakeSession())  # type: ignore[arg-type]

    monkeypatch.setattr(drv, "_open_tab", fake_open)
    batch = []
    while (tab := await drv._checkout_for_warming(ACC, len(batch))) is not None:
        batch.append(tab)
    assert len(batch) == 3 and len({t.target_id for t in batch}) == 3


async def test_a_failed_warm_round_is_retried(tmp_path, monkeypatch, fast):
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path, account_max_concurrency=4,  # type: ignore[call-arg]
                                 warm_threads=1))
    ids = itertools.count()

    async def fake_open(account):
        return _Tab(account.id, "ctx", f"t{next(ids)}", _FakeSession())  # type: ignore[arg-type]

    attempts = []

    async def warm_up(tab):
        attempts.append(tab)
        if len(attempts) == 1:
            raise RuntimeError("page did not become ready")
        tab.warm = True

    monkeypatch.setattr(drv, "_open_tab", fake_open)
    monkeypatch.setattr(drv, "_warm_up", warm_up)
    await drv._fill_warm(ACC)
    assert len(attempts) == 2
    assert sum(t.warm for t in drv._tabs[ACC.id]) == 1
