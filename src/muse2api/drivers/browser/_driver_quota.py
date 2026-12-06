"""BrowserDriver helper functions (_driver_quota)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any

from ...accounts.model import Account
from ...errors import (
    UpstreamError,
)
from ...upstream import muse
from ..base import SessionInfo
from . import dom
from ._driver_types import (
    AccountBusy,
    Tab,
    quota_cache_seconds,
)
from .cdp import CDPError

log = logging.getLogger(__name__)


def _live_tabs(drv: Any, account: Account) -> list[Tab]:
    """Tabs of ``account`` that are still open and not stale."""
    return [t for t in drv._tabs.get(account.id, [])
            if not (t.closed or t.stale or t.session.closed)]


def _retire_tabs(drv: Any, account: Account) -> list[Tab]:
    """Mark every tab stale and return the idle ones for immediate close."""
    tabs = drv._tabs.get(account.id, [])
    idle: list[Tab] = []
    for tab in tabs:
        tab.stale = True
        if not tab.busy:
            idle.append(tab)
    return idle


async def renew_session(drv: Any, account: Account) -> SessionInfo:
    info = await muse.renew_session(account.cookies)
    # Cookies live in the account's browser context, so writing the rotated ones
    # through any open tab updates every tab and keeps hot and warm pages alive.
    async with drv._tab_cond:
        live = drv._live_tabs(account)
    if live:
        rotated = account.model_copy(update={
            "cookies": {**account.cookies, **info.cookies},
            "cookie_expires": {**account.cookie_expires, **info.cookie_expires},
        })
        with contextlib.suppress(CDPError, TimeoutError):
            await drv._set_cookies(live[0].session, rotated)
            return info
    # Otherwise retire the account's tabs so new ones load the rotated cookies; a
    # tab in the middle of a request is closed when it is checked back in.
    async with drv._tab_cond:
        idle = drv._retire_tabs(account)
    for tab in idle:
        await drv._close_tab(tab)
    return info


def forget_quota(drv: Any, account_id: str) -> None:
    """Drop the cached snapshot so the next ``quota`` call reads the page again."""
    drv._quota_cache.pop(account_id, None)


def _cached_quota(drv: Any, account_id: str) -> dict[str, Any] | None:
    hit = drv._quota_cache.get(account_id)
    if hit and time.time() - hit["fetched_at"] < quota_cache_seconds():
        return dict(hit)
    return None


async def quota(drv: Any, account: Account) -> dict[str, Any]:
    """Read Settings -> Usage on an idle tab of ``account``.

    Returns ``plan``, ``weekly_used_pct``, ``resets_at``, ``extra_left``, ``found``,
    ``source`` ("browser") and ``fetched_at``. Cached per account for
    ``MUSE2API_QUOTA_CACHE_S`` (30 min) so the dashboard cannot hammer muse.ai;
    ``forget_quota`` bypasses it. Raises ``AccountBusy`` rather than touch a tab
    that is serving a request."""
    if hit := drv._cached_quota(account.id):
        return hit
    async with drv._quota_locks.setdefault(account.id, asyncio.Lock()):
        if hit := drv._cached_quota(account.id):
            return hit
        tab = await drv._checkout_idle(account)
        try:
            parsed = await drv._read_quota(tab)
        except CDPError as exc:
            await drv._close_tab(tab)
            message = f"browser error: {exc}"
            raise UpstreamError(message) from exc
        finally:
            await drv._checkin(tab)
        snapshot = {**parsed, "source": "browser", "fetched_at": time.time()}
        drv._quota_cache[account.id] = snapshot
        return dict(snapshot)


def _idle_tabs(drv: Any, tabs: list[Tab]) -> list[Tab]:
    """Tabs that are free for checkout."""
    return [t for t in tabs if not (t.busy or t.stale or t.session.closed)]


def _first_free_idle(idle: list[Tab]) -> Tab:
    """Prefer a tab without a conversation; the dialog does not navigate anyway."""
    return next((t for t in idle if not t.has_state), idle[0])


def _all_busy(drv: Any, tabs: list[Tab], account: Account) -> bool:
    """Every tab is serving or opening; a quota read must not take one over."""
    return any(t.busy for t in tabs) or bool(drv._opening.get(account.id))


async def _checkout_idle(drv: Any, account: Account) -> Tab:
    """An idle tab of ``account`` without waiting; a fresh tab only when the account
    has none open or opening. Raises ``AccountBusy`` when every tab is in use."""
    async with drv._tab_cond:
        tabs = [t for t in drv._tabs.get(account.id, []) if not t.closed]
        idle = drv._idle_tabs(tabs)
        if idle:
            tab = drv._first_free_idle(idle)
            tab.busy = True
            return tab
        if drv._all_busy(tabs, account):
            message = (
                f"account '{account.id}' is serving a request; "
                "try the quota again when it is idle"
            )
            raise AccountBusy(message)
    return await drv._checkout(account, prefer=lambda t: not t.has_state)


async def _click_js(drv: Any, tab: Tab, expr: str) -> bool:
    """Click the centre of the element ``expr`` locates, waiting for it to appear."""
    deadline = time.monotonic() + drv._QUOTA_CLICK_TIMEOUT
    while True:
        pt = await tab.session.evaluate(expr)
        if isinstance(pt, dict) and "x" in pt and "y" in pt:
            for kind in ("mousePressed", "mouseReleased"):
                await tab.session.send("Input.dispatchMouseEvent", {
                    "type": kind, "x": pt["x"], "y": pt["y"], "button": "left",
                    "clickCount": 1})
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.15)


async def _escape(drv: Any, tab: Tab) -> None:
    for _ in range(2):
        for kind in ("keyDown", "keyUp"):
            await tab.session.send("Input.dispatchKeyEvent", {
                "type": kind, "key": "Escape", "code": "Escape",
                "windowsVirtualKeyCode": 27, "nativeVirtualKeyCode": 27})
        await asyncio.sleep(drv._ESCAPE_PAUSE)


async def _poll_quota_dialog(drv: Any, tab: Tab) -> dict[str, Any]:
    """Poll the open settings dialog until it shows a usage percentage or times out."""
    deadline = time.monotonic() + drv._QUOTA_READ_TIMEOUT
    while True:
        parsed = dom.parse_usage_text(await tab.session.evaluate(dom.QUOTA_DIALOG_TEXT))
        if parsed["found"] or time.monotonic() >= deadline:
            return parsed
        await asyncio.sleep(0.2)


async def _close_settings_dialog(drv: Any, tab: Tab) -> None:
    """Close the settings dialog; retire the tab if it will not close."""
    try:
        await drv._escape(tab)
        if await tab.session.evaluate(dom.QUOTA_DIALOG_TEXT):
            tab.stale = True
    except Exception:  # noqa: BLE001 - retiring the tab is the safe fallback
        tab.stale = True
    if tab.stale:
        log.warning("settings dialog stayed open on a tab of %s; retiring it",
                    tab.account_id)


async def _read_quota(drv: Any, tab: Tab) -> dict[str, Any]:
    page: dict[str, Any] = await tab.session.evaluate(dom.PAGE_STATE) or {}
    if not page.get("hasInput"):  # a fresh tab is still on about:blank
        await drv._new_thread(tab)
    await drv._escape(tab)  # a menu left open would swallow the first click
    try:
        if not await drv._click_js(tab, dom.QUOTA_SETTINGS_ENTRY):
            return {**dom.parse_usage_text(""), "error": "settings entry not found"}
        if not await drv._click_js(tab, dom.QUOTA_MENU_ITEM):
            return {**dom.parse_usage_text(""), "error": "settings menu item not found"}
        return await drv._poll_quota_dialog(tab)
    finally:
        # Never hand a tab back with the dialog open: close it, and retire the
        # tab when that did not work.
        await drv._close_settings_dialog(tab)
