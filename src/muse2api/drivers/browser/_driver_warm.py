"""Warm-thread maintenance for the browser driver."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from ...accounts.model import Account
from ...errors import UpstreamTimeout
from ._driver_types import POLL_INTERVAL, STABLE_POLLS_DONE, Tab
from .cdp import CDPError

log = logging.getLogger(__name__)


def prewarm(drv: Any, account: Account) -> None:
    """Top up ``account``'s warm threads in the background (``MUSE2API_WARM_THREADS``)."""
    if drv.settings.warm_threads <= 0 or drv._browser is None:
        return
    task = drv._warming.get(account.id)
    if task and not task.done():
        return
    drv._warming[account.id] = asyncio.create_task(drv._fill_warm(account))


async def _fill_warm(drv: Any, account: Account) -> None:
    """Warm the missing threads in parallel, round after round, until the account has
    enough. A failed round (a cold page load often times out) is retried after a
    pause, up to ``_WARM_MAX_FAILED_ROUNDS`` in a row."""
    failed = 0
    while True:
        batch: list[Tab] = []
        while (tab := await drv._checkout_for_warming(account, len(batch))) is not None:
            batch.append(tab)
        if not batch:
            return
        results = await asyncio.gather(*(drv._warm_one(account, t) for t in batch))
        if all(results):
            failed = 0
            continue
        failed += 1
        if failed >= drv._WARM_MAX_FAILED_ROUNDS:
            return
        await asyncio.sleep(drv._WARM_RETRY_DELAY)


async def _warm_one(drv: Any, account: Account, tab: Tab) -> bool:
    try:
        await drv._warm_up(tab)
    except Exception as exc:  # noqa: BLE001 - warmup failures are non-fatal
        drv._forget(tab)
        if isinstance(exc, CDPError):
            await drv._close_tab(tab)
        log.warning("warming a thread for %s failed: %s", account.id, exc)
        return False
    finally:
        await drv._checkin(tab)
    log.info("warm thread ready for account %s", account.id)
    return True


def _has_warm_slot(drv: Any, tabs: list[Tab], pending: int) -> bool:
    """The account still has warm threads missing (counting ``pending`` ones)."""
    return sum(t.warm for t in tabs) + pending < drv.settings.warm_threads


def _free_slots(drv: Any, account: Account, tabs: list[Tab]) -> int:
    """Idle tabs left for warming once one tab per live request is reserved."""
    idle = len([t for t in tabs if not (t.busy or t.stale or t.session.closed)])
    limit = max(1, drv.settings.account_max_concurrency)
    return idle + limit - len(tabs) - drv._opening.get(account.id, 0)


async def _checkout_for_warming(drv: Any, account: Account, pending: int = 0) -> Tab | None:
    """A tab to warm, but only while the account has warm threads missing (counting
    the ``pending`` ones being warmed) and a slot is still left for a real request."""
    async with drv._tab_cond:
        tabs = [t for t in drv._tabs.get(account.id, []) if not t.closed]
        if not drv._has_warm_slot(tabs, pending):
            return None
        if drv._free_slots(account, tabs) < 2:
            return None
    return await drv._checkout(account, prefer=lambda t: not t.has_state and not t.warm)


async def _warm_up(drv: Any, tab: Tab) -> None:
    await drv._new_thread(tab)
    base = (await drv._state(tab)).get("agentCount", 0)
    await drv._send(tab, drv.settings.warm_prompt)
    deadline = time.monotonic() + drv._WARM_REPLY_TIMEOUT
    last, stable = None, 0
    while time.monotonic() < deadline:
        await asyncio.sleep(POLL_INTERVAL)
        st = await drv._state(tab)
        if st.get("approval"):
            await drv._deny_approvals(tab)
            continue
        text = st.get("lastText", "")
        if st.get("agentCount", 0) <= base or not text:
            continue
        if text != last:
            last, stable = text, 0
        elif not st.get("generating") and (stable := stable + 1) >= STABLE_POLLS_DONE:
            tab.warm = True
            return
    message = "no reply to the warm-up message"
    raise UpstreamTimeout(message)
