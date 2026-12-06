"""BrowserDriver helper functions (_driver_tabs)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from ...accounts.model import Account
from ...errors import (
    UpstreamError,
)
from ._driver_types import (
    Tab,
)
from .cdp import CDPSession
from .chromium import ChromiumProcess, find_chromium

log = logging.getLogger(__name__)


async def startup(drv: Any) -> None:
    exe = find_chromium(drv.settings.chromium_path)
    drv._chromium = ChromiumProcess(
        exe, drv.settings.cdp_port, drv.settings.profile_dir,
        headless=drv.settings.headless, proxy=drv.settings.browser_proxy,
    )
    ws_url = await drv._chromium.start()
    drv._browser = await CDPSession.connect(ws_url)
    log.info("browser driver ready")


async def shutdown(drv: Any) -> None:
    for task in drv._warming.values():
        task.cancel()
    for tabs in drv._tabs.values():
        for tab in tabs:
            await drv._close_tab(tab)
    if drv._browser:
        await drv._browser.close()
    if drv._chromium:
        await drv._chromium.stop()


async def health(drv: Any) -> dict[str, Any]:
    ok = drv._browser is not None and not drv._browser.closed
    tabs = [t for ts in drv._tabs.values() for t in ts]
    return {"driver": drv.name, "ok": ok, "tabs": len(tabs),
            "busy_tabs": sum(t.busy for t in tabs)}


def _best_idle_tab(drv: Any, idle: list[Tab],
                   prefer: Callable[[Tab], bool] | None) -> Tab | None:
    """First idle tab matching ``prefer`` (any when ``prefer`` is None)."""
    return next((t for t in idle if prefer is None or prefer(t)), None)


def _fallback_tab(idle: list[Tab]) -> Tab:
    """Idle tab without a conversation, else the first idle tab."""
    return next((t for t in idle if not t.has_state), idle[0])


def _claim_or_plan(drv: Any, account: Account, tabs: list[Tab], limit: int,
                   prefer: Callable[[Tab], bool] | None) -> tuple[Tab | None, bool]:
    """Return (tab to use, or None; whether to open a fresh tab)."""
    idle = [t for t in tabs if not t.busy]
    idle.sort(key=lambda t: not t.warm)
    match = drv._best_idle_tab(idle, prefer)
    can_open = len(tabs) + drv._opening.get(account.id, 0) < limit
    if match is not None or (idle and not can_open):
        tab = match if match is not None else drv._fallback_tab(idle)
        tab.busy = True
        return tab, False
    if can_open:
        drv._opening[account.id] = drv._opening.get(account.id, 0) + 1
        return None, True
    return None, False


def _drop_dead_tabs(drv: Any, tabs: list[Tab]) -> list[Tab]:
    """Remove closed/stale tabs from ``tabs`` and return them for disposal."""
    dead: list[Tab] = []
    for t in [t for t in tabs
              if t.closed or (not t.busy and (t.stale or t.session.closed))]:
        tabs.remove(t)
        dead.append(t)
    return dead


async def _checkout(drv: Any, account: Account,
                    prefer: Callable[[Tab], bool] | None = None) -> Tab:
    """Reserve an idle tab of ``account``, opening a new one while under the
    per-account limit. An idle tab matching ``prefer`` wins; without one, a new
    tab beats reusing (and so wiping) a tab that holds another conversation.
    Pair every call with ``_checkin``."""
    limit = max(1, drv.settings.account_max_concurrency)
    dead: list[Tab] = []
    tab: Tab | None = None
    async with drv._tab_cond:
        while True:
            tabs = drv._tabs.setdefault(account.id, [])
            dead.extend(drv._drop_dead_tabs(tabs))
            tab, to_open = drv._claim_or_plan(account, tabs, limit, prefer)
            if tab is not None or to_open:
                break
            # The pool caps requests per account, so this only waits out a tab
            # that is still being closed.
            await drv._tab_cond.wait()
    for t in dead:
        await drv._close_tab(t)
    if tab:
        return tab
    try:
        tab = await drv._open_tab(account)
    finally:
        async with drv._tab_cond:
            drv._opening[account.id] -= 1
            if tab:
                tab.busy = True
                drv._tabs.setdefault(account.id, []).append(tab)
            drv._tab_cond.notify_all()
    if tab is None:
        message = f"failed to open a tab for account {account.id}"
        raise UpstreamError(message)
    log.info("opened tab %d for account %s", len(drv._tabs[account.id]), account.id)
    return tab


async def _checkin(drv: Any, tab: Tab) -> None:
    # Free the tab before taking the lock: a request cancelled while waiting for
    # the lock (client gone) must not leave its tab marked busy for good.
    tab.busy = False
    await asyncio.shield(drv._notify_tabs())
    if tab.stale:
        await drv._close_tab(tab)


async def _notify_tabs(drv: Any) -> None:
    async with drv._tab_cond:
        drv._tab_cond.notify_all()
