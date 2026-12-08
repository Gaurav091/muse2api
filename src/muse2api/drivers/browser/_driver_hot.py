"""BrowserDriver helper functions (_driver_hot)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import time
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

from ...errors import (
    UpstreamAuthError,
    UpstreamError,
    UpstreamQuotaError,
    UpstreamTimeout,
)
from ...upstream import muse
from ..base import InputImage
from . import dom
from ._driver_types import (
    HOT_BUBBLE_LIMIT,
    Tab,
    is_thread_url,
)
from .cdp import CDPError
from .html_markdown import html_to_markdown

log = logging.getLogger(__name__)


async def _href(drv: Any, tab: Tab) -> str:
    try:
        return (await tab.session.evaluate("location.href")) or ""
    except CDPError:
        return ""


def _same_thread(drv: Any, href: str, tab: Tab) -> bool:
    """``href`` is a real conversation page, matching the tab's saved thread."""
    if not is_thread_url(href):
        return False
    if not tab.thread_url:
        return True
    return urlsplit(href).path.rstrip("/") == urlsplit(tab.thread_url).path.rstrip("/")


def _chat_blocked(drv: Any, state: dict[str, Any]) -> bool:
    """True when the page cannot take another message right now."""
    if state.get("generating"):
        return True
    if any(hint in state.get("tail", "") for hint in dom.STALL_HINTS):
        return True
    return (state.get("agentCount") or 0) >= HOT_BUBBLE_LIMIT


async def _on_thread(drv: Any, tab: Tab) -> bool:
    """The open page is the saved conversation and can take another message."""
    href = await drv._href(tab)
    if not drv._same_thread(href, tab):
        return False
    try:
        page: dict[str, Any] = await tab.session.evaluate(dom.PAGE_STATE) or {}
        state = await drv._state(tab)
    except CDPError:
        return False
    if not (page.get("hasInput") and "Connecting..." not in (page.get("head") or "")):
        return False
    return not drv._chat_blocked(state)


async def _soft_new_thread(drv: Any, tab: Tab) -> bool:
    """Switch an already loaded muse.ai page to a blank thread without reloading it.
    False means the caller should fall back to a full navigation."""
    with contextlib.suppress(CDPError, TimeoutError):
        if not await tab.session.evaluate(dom.SOFT_NEW_THREAD, timeout=5.0):
            return False
        deadline = time.monotonic() + drv._SOFT_NAV_TIMEOUT
        while time.monotonic() < deadline:
            await asyncio.sleep(0.25)
            if await tab.session.evaluate(dom.FRESH_THREAD, timeout=5.0):
                return True
    return False


async def _new_thread(drv: Any, tab: Tab) -> None:
    drv._forget(tab)
    if await drv._soft_new_thread(tab):
        return
    await tab.session.send("Page.navigate", {"url": muse.NEW_THREAD_URL})
    deadline = time.monotonic() + drv.settings.page_ready_timeout
    state: dict[str, Any] = {}
    while time.monotonic() < deadline:
        await asyncio.sleep(0.25)
        # A busy page can leave Runtime.evaluate unanswered while it loads; poll again.
        with contextlib.suppress(CDPError, TimeoutError):
            state = await tab.session.evaluate(dom.PAGE_STATE, timeout=5.0) or {}
            if state.get("ready"):
                return
    head = (state.get("head") or "").lower()
    if any(h in head for h in dom.LOGIN_HINTS):
        message = "muse.ai redirected to login; cookies are no longer valid"
        raise UpstreamAuthError(message)
    message = "muse.ai page did not become ready"
    raise UpstreamTimeout(message)


async def _attach(drv: Any, tab: Tab, images: list[InputImage]) -> None:
    for idx, img in enumerate(images):
        ext = img.mime.split("/")[-1].replace("jpeg", "jpg")
        res: dict[str, Any] | None = await tab.session.evaluate(
            dom.attach_file(base64.b64encode(img.data).decode(), img.mime, f"input_{idx}.{ext}"),
        )
        if not (res or {}).get("ok"):
            message = f"failed to attach image: {(res or {}).get('err')}"
            raise UpstreamError(message)
    if images:
        await asyncio.sleep(1.0)


async def _send(drv: Any, tab: Tab, prompt: str) -> None:
    res: dict[str, Any] | None = await tab.session.evaluate(dom.fill_input(prompt))
    if not (res or {}).get("ok"):
        message = f"cannot fill chat input: {(res or {}).get('err')}"
        raise UpstreamError(message)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if await tab.session.evaluate(dom.CLICK_SEND) == "clicked":
            return
        await asyncio.sleep(0.1)
    for kind in ("keyDown", "keyUp"):
        await tab.session.send(
            "Input.dispatchKeyEvent",
            {"type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13,
             **({"text": "\r"} if kind == "keyDown" else {})},
        )
    await asyncio.sleep(0.5)
    if not await tab.session.evaluate(dom.INPUT_EMPTY):
        message = "send button not found and Enter did not submit"
        raise UpstreamError(message)


def _quota_hint_snippet(drv: Any, tail: str) -> tuple[str, str] | None:
    """(hit, snippet) when the page tail carries a quota hint."""
    low = tail.lower()
    hit = next((h for h in dom.QUOTA_HINTS if h in low), None)
    if hit is None:
        return None
    i = low.find(hit)
    snippet = " ".join(tail[max(0, i - 120):i + 120].split())
    return hit, snippet


@lru_cache(maxsize=256)
def _html_to_markdown_cached(html: str) -> str:
    """Convert bubble HTML to markdown, cached across polls of the same snapshot."""
    try:
        return html_to_markdown(html)
    except Exception:  # noqa: BLE001 - polling must not die on one bad page
        log.warning("bubble HTML to markdown failed; using rendered text", exc_info=True)
        return ""


def _markdownify(state: dict[str, Any]) -> dict[str, Any]:
    """Replace rendered ``innerText`` bubbles with their markdown source form.

    The page renders the assistant's markdown to HTML, so ``innerText`` loses
    headings, list markers, code fences and tables. ``dom`` now also returns the
    tail bubbles' ``innerHTML``; convert those back to markdown, falling back to
    the rendered text when conversion yields nothing.
    """
    htmls = state.get("bubbleHtmls")
    texts = state.get("bubbleTexts")
    if isinstance(htmls, list) and htmls:
        converted: list[str] = []
        for i, html in enumerate(htmls):
            md = _html_to_markdown_cached(str(html)) if html else ""
            if not md and isinstance(texts, list) and i < len(texts):
                md = str(texts[i])
            converted.append(md)
        state["bubbleTexts"] = converted
        if converted:
            state["lastText"] = converted[-1]
    elif state.get("lastHtml"):
        md = _html_to_markdown_cached(str(state["lastHtml"]))
        if md:
            state["lastText"] = md
    return state


async def _state(drv: Any, tab: Tab, *, full: bool = False) -> dict[str, Any]:
    """Current chat state.

    Fast path: one cheap evaluate that drains the MutationObserver queue the
    page maintains (``STATE_DRAIN``) — no DOM walk. ``full=True`` forces the
    legacy full-document read: the periodic reconciliation the poll loop runs
    so a silently-dead observer can never stall a stream.
    """
    if not full:
        drained = await tab.session.evaluate(dom.STATE_DRAIN)
        if isinstance(drained, dict) and drained:
            return _markdownify(drained)
        if drained is None and not getattr(drv, "_reconcile_due", None):
            return {}
    state: dict[str, Any] = await tab.session.evaluate(dom.CHAT_STATE) or {}
    _markdownify(state)
    tail = state.get("tail", "")
    hint = drv._quota_hint_snippet(tail)
    if hint is None:
        return state
    hit, snippet = hint
    # The page tail also holds the prompt and the thread-history sidebar, and
    # matching it cooled down accounts whose images muse.ai went on to deliver.
    # Only a finished agent reply that says so counts; anything else is logged.
    reply = state.get("lastText", "").lower()
    if not state.get("generating") and hit in reply:
        log.warning("quota hint %r in reply on %s: %s", hit,
                    tab.thread_url or "new thread", snippet)
        message = f"muse.ai reports the account is out of quota: …{snippet}…"
        raise UpstreamQuotaError(message)
    if snippet != tab.quota_note:
        tab.quota_note = snippet
        log.info("ignoring quota hint %r outside the reply on %s: %s", hit,
                 tab.thread_url or "new thread", snippet)
    return state


async def _prepare(drv: Any, tab: Tab, prompt: str, images: list[InputImage]) -> dict[str, Any]:
    await drv._new_thread(tab)
    base = await drv._state(tab)
    await drv._attach(tab, images)
    await drv._send(tab, prompt)
    return base


async def _deny_approvals(drv: Any, tab: Tab) -> None:
    denied: list[Any] = await tab.session.evaluate(dom.DENY_APPROVALS) or []
    for what in denied:
        log.info("denied muse.ai %s", str(what).lower())
