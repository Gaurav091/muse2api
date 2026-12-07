"""BrowserDriver helper functions (_driver_stream)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from ...accounts.model import Account
from ...errors import (
    UpstreamError,
    UpstreamTimeout,
)
from ..base import ChatRequest
from ._driver_types import (
    POLL_INTERVAL,
    STABLE_POLLS_DONE,
    Tab,
    _StreamState,
)
from .cdp import CDPError

log = logging.getLogger(__name__)


def _reply_text(st: dict[str, Any], base_count: int) -> str:
    """Full reply across all new assistant bubbles created after ``base_count``.

    ``bubbleTexts`` is truncated to the page's tail (``BUBBLE_READ_LIMIT`` in
    the DOM read); the stream loop only ever consumes the NEW bubbles, which
    are always at the tail, so the offset is ``agentCount - len(bubbleTexts)``.
    """
    bubble_texts = st.get("bubbleTexts")
    count = st.get("agentCount", 0)
    if isinstance(bubble_texts, list) and count:
        offset = max(0, int(count) - len(bubble_texts))
        start = max(base_count - offset, 0)
        if start < len(bubble_texts):
            joined = "\n\n".join(str(t) for t in bubble_texts[start:] if t)
            if joined:
                return joined
    elif isinstance(bubble_texts, list) and len(bubble_texts) > base_count:
        joined = "\n\n".join(str(t) for t in bubble_texts[base_count:] if t)
        if joined:
            return joined
    return st.get("lastText", "")


def _delta_after(text: str, previous: str) -> str:
    if not previous:
        return text
    if text.startswith(previous):
        return text[len(previous):]
    idx = text.rfind(previous)
    if idx >= 0:
        return text[idx + len(previous):]
    common = 0
    limit = min(len(text), len(previous))
    while common < limit and text[common] == previous[common]:
        common += 1
    if common >= int(len(previous) * 0.5):
        return text[common:]
    # A brand-new replacement bubble (no shared prefix with previous) — emit the full new text
    # rather than slicing at len(previous) which drops its opening lines.
    if not common and text != previous:
        return f"\n\n{text}"
    if len(text) > len(previous):
        return text[len(previous):]
    return ""


# Drain-NULL streak after which the observer is reconciled against the legacy
# full-document read: a dead watcher (JS error, SPA swap) must never stall a
# stream, and a full read every ~1.5s of quiet costs nothing.
_RECONCILE_EVERY = 30


async def _poll_stream(drv: Any, tab: Tab, req: ChatRequest,
                       state: _StreamState) -> tuple[_StreamState, bool, str | None]:
    """Poll the tab once; returns (state, finished, delta)."""
    if req.cancel and req.cancel.is_set():
        return state, True, None
    elapsed = time.monotonic() - state.started
    drv._enforce_stream_deadlines(req, elapsed, got_first=state.got_first)
    await asyncio.sleep(POLL_INTERVAL)
    drv._reconcile_due = state.polls % _RECONCILE_EVERY == 0
    state.polls += 1
    st = await drv._state(tab, full=drv._reconcile_due)
    if st.get("approval"):
        await drv._deny_approvals(tab)
        return state, False, None
    text = drv._reply_text(st, state.base_count)
    is_new_bubble = st.get("agentCount", 0) > state.base_count
    has_new_text = bool(text and (is_new_bubble or text != state.base_text))
    if not has_new_text:
        drv._raise_if_stalled(elapsed, st)
        return state, False, None
    finished = False
    delta = None
    if text == state.last:
        state.stable += 1
        state.got_first = True
        finished = drv._stream_settled(st, state.stable, text)
    else:
        previous = state.emitted
        state.emitted = text
        state.last = text
        state.stable = 0
        state.got_first = True
        delta = drv._delta_after(text, previous)
    return state, finished, delta


async def chat_stream(drv: Any, account: Account, req: ChatRequest) -> AsyncIterator[str]:
    tab, base = await drv._begin_chat(account, req)
    state = _StreamState(
        base_count=base.get("agentCount", 0),
        base_text=base.get("lastText", ""),
        started=time.monotonic(),
    )
    finished = False
    try:
        while True:
            state, finished, delta = await drv._poll_stream(tab, req, state)
            if delta:
                yield delta
            if finished:
                return
    except CDPError as exc:
        await drv._close_tab(tab)
        message = f"browser error: {exc}"
        raise UpstreamError(message) from exc
    finally:
        await drv._finish_stream(tab, account, req, finished=finished)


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
