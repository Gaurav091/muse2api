"""BrowserDriver helper functions (_driver_thread)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any, cast
from urllib.parse import urlsplit

from ...accounts.model import Account
from ...core.prompt import followup_text
from ...errors import (
    UpstreamError,
    UpstreamTimeout,
)
from ..base import ChatRequest, InputImage
from . import dom
from ._driver_types import (
    STABLE_POLLS_DONE,
    STABLE_POLLS_FORCE,
    STALL_GIVE_UP,
    Tab,
    is_thread_url,
)
from .cdp import CDPError

log = logging.getLogger(__name__)


async def _live_continuation(drv: Any, tab: Tab) -> bool:
    """This tab already shows the stored conversation, even if its URL is still /thread/new."""
    last_user = next((text for role, text in reversed(tab.turns) if role == "user"), "")
    if not last_user:
        return False
    try:
        page: dict[str, Any] = await tab.session.evaluate(dom.PAGE_STATE) or {}
        if not page.get("hasInput"):
            return False
        state = await drv._state(tab)
        present = await tab.session.evaluate(
            f"!!(document.body && document.body.innerText.includes({dom.q(last_user[:80])}))",
        )
    except CDPError:
        return False
    return bool(present) and not drv._chat_blocked(state)


async def _open_saved(drv: Any, tab: Tab) -> None:
    tab.warm = False
    await tab.session.send("Page.navigate", {"url": tab.thread_url})
    deadline = time.monotonic() + drv.settings.page_ready_timeout
    while time.monotonic() < deadline:
        await asyncio.sleep(0.25)
        if await drv._on_thread(tab):
            return
    message = "saved conversation did not become ready"
    raise UpstreamTimeout(message)


async def _pick_chat_tab(drv: Any, account: Account, req: ChatRequest) -> Tab:
    """Select a tab for the request: named conversations reuse their tab."""
    hint = req.conversation_hint or ""
    if hint:
        # A named conversation reuses the tab already holding it; a new one takes
        # a warm thread rather than opening a cold tab.
        def owned(t: Tab) -> bool:
            return t.has_state and (t.hint or "") == hint

        has_own = any(owned(t) for t in drv._tabs.get(account.id, []))
        return await drv._checkout(
            account, prefer=owned if has_own else (lambda t: owned(t) or t.warm))
    # No identity (no `user` field): never latch onto a tab another
    # anonymous request was using, or two clients without `user`
    # would share one thread. Prefer a fresh/stateless tab instead.
    return await drv._checkout(account, prefer=lambda t: not t.has_state)


async def _open_fresh_thread(drv: Any, tab: Tab, account: Account, hint: str) -> None:
    """Drop any stale hot-page hint and start a new thread on ``tab``."""
    saved = account.meta.get("hot_page")
    if isinstance(saved, dict) and (cast(dict[str, Any], saved).get("hint") or "") == hint:
        account.meta.pop("hot_page", None)
    if tab.warm:
        log.info("using a warm thread")
        drv._forget(tab)
    else:
        log.info("opening a new thread")
        await drv._new_thread(tab)


async def _continue_existing_thread(drv: Any, tab: Tab, follow: str,
                                    images: list[InputImage]) -> tuple[str, list[InputImage]] | None:
    """Continue the tab's thread when usable; else return None to open fresh."""
    if await drv._on_thread(tab) or await drv._live_continuation(tab):
        log.info("reusing hot page %s", tab.thread_url or "open page")
        return follow, images[tab.image_count:]
    if tab.thread_url:
        log.info("reopening %s", tab.thread_url)
        await drv._open_saved(tab)
        return follow, images[tab.image_count:]
    return None


async def _try_continue(drv: Any, tab: Tab, req: ChatRequest, hint: str,
                        ) -> tuple[str, list[InputImage]] | None:
    """Attempt to continue the saved conversation; None when a fresh thread is needed."""
    same_owner = bool(hint) and (tab.hint or "") == hint
    if not (tab.turns and same_owner):
        return None
    follow = followup_text(tab.turns, req.turns)
    if not (follow and len(req.images) >= tab.image_count):
        return None
    if not (tab.thread_url or await drv._live_continuation(tab)):
        return None
    return await drv._continue_existing_thread(tab, follow, req.images)


async def _resolve_thread(drv: Any, tab: Tab, account: Account, req: ChatRequest,
                          hint: str) -> tuple[str, list[InputImage], bool]:
    """Decide whether to continue the tab's thread or open a fresh one.

    The boolean is ``fresh``: the caller uses it to guard against a fresh-thread
    navigation that silently left the previous conversation on the page.
    """
    # The saved conversation (restored after a restart) may only go into a
    # tab while no other tab of the account already holds a conversation.
    if hint and not any(t.has_state for t in drv._tabs.get(account.id, []) if t is not tab):
        drv._load_hot(tab, account)
    continued = await drv._try_continue(tab, req, hint)
    if continued is not None:
        return (*continued, False)
    # Anonymous requests never continue a thread, even if the tab happens to
    # hold one: without an identity there is no way to know it is the same
    # client, so open a new thread and send the full prompt instead.
    await drv._open_fresh_thread(tab, account, hint)
    return req.prompt, req.images, True


async def _reject_previous_thread(tab: Tab, base: dict[str, Any]) -> None:
    """Refuse a first reply that arrived on the thread the request left."""
    previous = base.get("previousUrl") or ""
    if not (previous and is_thread_url(previous)):
        return
    try:
        current = await tab.session.evaluate("location.href")
    except CDPError:
        return
    if current and (urlsplit(current).path.rstrip("/")
                    == urlsplit(previous).path.rstrip("/")):
        message = "the page went back to the previous thread; its reply was discarded"
        raise UpstreamError(message)


async def _begin_chat(drv: Any, account: Account, req: ChatRequest):
    """Send ``req`` on the saved conversation when it continues that page."""
    hint = req.conversation_hint or ""
    tab = await drv._pick_chat_tab(account, req)
    previous_url = ""
    with contextlib.suppress(Exception):  # the URL only feeds a guard
        previous_url = await drv._href(tab)
    try:
        prompt, images, fresh = await drv._resolve_thread(tab, account, req, hint)
        base = await drv._state(tab)
        if fresh and base.get("agentCount"):
            # The navigation claimed a fresh thread but the page still shows
            # the previous conversation: sending here would post into that
            # thread, and polling could read its bubbles.
            log.warning("new thread still shows %s agent bubbles; navigating again",
                        base.get("agentCount"))
            await drv._new_thread(tab)
            base = await drv._state(tab)
            if base.get("agentCount"):
                message = ("could not open a fresh thread: the page still "
                           "shows the previous conversation")
                raise UpstreamError(message)
        if fresh:
            base["previousUrl"] = previous_url
        await drv._attach(tab, images)
        await drv._send(tab, prompt)
    except CDPError as exc:
        await drv._close_tab(tab)
        await drv._checkin(tab)
        message = f"browser error: {exc}"
        raise UpstreamError(message) from exc
    except BaseException:
        drv._forget(tab)
        await drv._checkin(tab)
        raise
    else:
        return tab, base


def _enforce_stream_deadlines(drv: Any, req: ChatRequest, elapsed: float,
                              *, got_first: bool) -> None:
    """Raise when the stream exceeds the overall or first-token deadlines."""
    if elapsed > req.timeout:
        message = "assistant reply timed out"
        raise UpstreamTimeout(message)
    if not got_first and elapsed > req.first_token_timeout:
        message = "no first token from assistant"
        raise UpstreamTimeout(message)


def _raise_if_stalled(elapsed: float, st: dict[str, Any]) -> None:
    """Raise when the upstream workspace is stuck connecting."""
    if elapsed > STALL_GIVE_UP and any(h in st.get("tail", "") for h in dom.STALL_HINTS):
        message = "upstream workspace is stuck connecting"
        raise UpstreamTimeout(message)


def _stream_settled(st: dict[str, Any], stable: int, text: str = "") -> bool:
    """True when the reply has been stable long enough to finalise."""
    if stable >= STABLE_POLLS_FORCE:
        return True
    if text and text.count("<tool_call>") > text.count("</tool_call>"):
        return False
    return not st.get("generating") and stable >= STABLE_POLLS_DONE


async def _finish_stream(drv: Any, tab: Tab, account: Account, req: ChatRequest,
                         *, finished: bool) -> None:
    """Persist/release the tab after the stream ends."""
    # Only a named conversation is kept: an anonymous one can never be
    # continued, so holding it would just keep the tab from counting as fresh.
    if finished and req.conversation_hint:
        url = ""
        for _ in range(10):
            url = await drv._href(tab)
            if is_thread_url(url):
                break
            await asyncio.sleep(0.2)
        drv._save_hot(tab, account, req, url if is_thread_url(url) else "")
        if tab.thread_url:
            log.info("saved hot page %s", tab.thread_url)
        else:
            log.info("reply finished but the thread url was not ready yet")
    else:
        drv._forget(tab)
    await drv._checkin(tab)
    drv.prewarm(account)
