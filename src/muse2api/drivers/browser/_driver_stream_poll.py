"""Polling and delta assembly for the browser driver's chat streams."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from ..base import ChatRequest
from ._driver_types import POLL_INTERVAL, Tab, _StreamState


def _common_prefix(a: str, b: str) -> str:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return a[:i]


class SnapshotDeltas:
    """Turn cumulative page snapshots into append-only stream deltas.

    The page's reply text is not prefix-stable while it grows (a closing code
    fence or ``**`` marker moves as lines are added), so a delta taken straight
    from one snapshot can contradict the next. Only the prefix two consecutive
    snapshots agree on is stable enough to send, and only when it extends what
    the client already received (``sent``): joining the deltas can never
    duplicate or garble text. ``finish`` flushes the remainder once the reply is
    final, or returns ``None`` when the final text diverges from ``sent`` (the
    difference cannot be retracted).
    """

    def __init__(self) -> None:
        self.sent = ""
        self._previous = ""

    def feed(self, current: str) -> str:
        stable = _common_prefix(self._previous, current)
        self._previous = current
        if len(stable) > len(self.sent) and stable.startswith(self.sent):
            delta = stable[len(self.sent):]
            self.sent = stable
            return delta
        return ""

    def finish(self, final: str) -> str | None:
        if final.startswith(self.sent):
            delta = final[len(self.sent):]
            self.sent = final
            return delta
        return None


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
    if text == state.last:
        state.stable += 1
        state.got_first = True
        finished = drv._stream_settled(st, state.stable, text)
    else:
        state.emitted = text
        state.last = text
        state.stable = 0
        state.got_first = True
    return state, finished, text
async def _poll_reply_tick(drv: Any, tab: Tab, base: dict[str, Any],
                           base_count: int, elapsed: float,
                           st: dict[str, Any],
                           last: str | None, stable: int,
                           got_first: bool) -> tuple[str, str | None, str | None, int, bool]:
    """Process one polled state snapshot.

    Returns (action, text, last, stable, got_first) where action is:
    - "continue": loop again without yielding
    - "yield": yield the text
    - "done": stream finished
    """
    if st.get("approval"):
        await drv._deny_approvals(tab)
        return "continue", None, last, stable, got_first
    text = drv._reply_text(st, base_count)
    is_new = st.get("agentCount", 0) > base_count
    if is_new and not got_first:
        await drv._reject_previous_thread(tab, base)
    if not is_new or not text:
        drv._raise_if_stalled(elapsed, st)
        return "continue", None, last, stable, got_first
    got_first = True
    if text != last:
        return "yield", text, text, 0, got_first
    stable += 1
    if drv._stream_settled(st, stable, text):
        return "done", None, last, stable, got_first
    return "continue", None, last, stable, got_first


async def _poll_reply(drv: Any, tab: Tab, base: dict[str, Any],
                      req: ChatRequest) -> AsyncIterator[str]:
    """Yield each new reply snapshot until the reply is finished.

    Ends without a final yield when the request is cancelled; raises
    ``UpstreamTimeout`` on timeouts and a stalled page, and ``UpstreamError``
    when a fresh-thread request is answered from the thread it just left.
    """
    base_count = base.get("agentCount", 0)
    started = time.monotonic()
    last: str | None = None
    stable = 0
    got_first = False
    polls = 0
    while True:
        if req.cancel and req.cancel.is_set():
            return
        elapsed = time.monotonic() - started
        drv._enforce_stream_deadlines(req, elapsed, got_first=got_first)
        await asyncio.sleep(POLL_INTERVAL)
        drv._reconcile_due = polls % _RECONCILE_EVERY == 0
        polls += 1
        st = await drv._state(tab, full=drv._reconcile_due)
        action, text, last, stable, got_first = await _poll_reply_tick(
            drv, tab, base, base_count, elapsed, st, last, stable, got_first
        )
        if action == "done":
            return
        if action == "yield":
            assert text is not None
            yield text
