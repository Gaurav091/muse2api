"""BrowserDriver chat streaming: final-snapshot completion and delta streams.

Polling/delta assembly lives in ``_driver_stream_poll`` and warm-thread
maintenance in ``_driver_warm``; both are re-exported here so the driver's
delegates keep one import surface.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from ...accounts.model import Account
from ...errors import UpstreamError
from ..base import ChatRequest
from ._driver_stream_poll import (
    _RECONCILE_EVERY,
    SnapshotDeltas,
    _common_prefix,
    _delta_after,
    _poll_reply,
    _poll_stream,
    _reply_text,
)
from ._driver_types import POLL_INTERVAL, STABLE_POLLS_DONE, Tab, _StreamState
from ._driver_warm import (
    _checkout_for_warming,
    _fill_warm,
    _free_slots,
    _has_warm_slot,
    _warm_one,
    _warm_up,
    prewarm,
)
from .cdp import CDPError

log = logging.getLogger(__name__)

__all__ = [
    "POLL_INTERVAL",
    "STABLE_POLLS_DONE",
    "SnapshotDeltas",
    "Tab",
    "_RECONCILE_EVERY",
    "_StreamState",
    "_checkout_for_warming",
    "_common_prefix",
    "_delta_after",
    "_fill_warm",
    "_free_slots",
    "_has_warm_slot",
    "_poll_reply",
    "_poll_stream",
    "_reply_text",
    "_warm_one",
    "_warm_up",
    "chat_complete",
    "chat_stream",
    "prewarm",
]


async def chat_stream(drv: Any, account: Account, req: ChatRequest) -> AsyncIterator[str]:
    tab, base = await drv._begin_chat(account, req)
    deltas = SnapshotDeltas()
    final = ""
    finished = False
    try:
        async for text in drv._poll_reply(tab, base, req):
            final = text
            delta = deltas.feed(text)
            if delta:
                yield delta
        finished = not (req.cancel and req.cancel.is_set())
        if finished:
            tail = deltas.finish(final)
            if tail is None:
                # The page replaced text the client already received; an
                # append-only stream cannot retract it.
                log.warning("final reply diverges from the streamed text on %s; "
                            "keeping the streamed prefix", tab.thread_url or "new thread")
            elif tail:
                yield tail
    except CDPError as exc:
        await drv._close_tab(tab)
        message = f"browser error: {exc}"
        raise UpstreamError(message) from exc
    finally:
        await drv._finish_stream(tab, account, req, finished=finished)


async def chat_complete(drv: Any, account: Account, req: ChatRequest) -> str:
    """The final reply snapshot itself, not a join of streamed deltas."""
    tab, base = await drv._begin_chat(account, req)
    final = ""
    finished = False
    try:
        async for text in drv._poll_reply(tab, base, req):
            final = text
        finished = not (req.cancel and req.cancel.is_set())
    except CDPError as exc:
        await drv._close_tab(tab)
        message = f"browser error: {exc}"
        raise UpstreamError(message) from exc
    finally:
        await drv._finish_stream(tab, account, req, finished=finished)
    return final
