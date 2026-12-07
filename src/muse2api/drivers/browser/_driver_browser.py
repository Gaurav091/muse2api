"""BrowserDriver helper functions (_driver_browser)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any, cast

from ...accounts.model import Account
from ...errors import (
    UpstreamAuthError,
)
from ...upstream import muse
from ..base import ChatRequest
from ._driver_types import (
    Tab,
)
from ._net_capture import enable_on as _net_capture_enable
from .cdp import CDPSession

log = logging.getLogger(__name__)


async def _ensure_browser(drv: Any) -> CDPSession:
    if drv._browser is not None and not drv._browser.closed:
        return drv._browser
    log.info("reconnecting browser / CDP session...")
    if drv._chromium is None:
        message = "chromium process was never started"
        raise RuntimeError(message)
    ws_url = await drv._chromium.start()
    drv._browser = await CDPSession.connect(ws_url)
    drv._contexts.clear()
    return drv._browser


async def _browser_send(drv: Any, method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Send a CDP command, reconnecting once on transport-level failure."""
    browser = await drv._ensure_browser()
    try:
        return await browser.send(method, params)
    except Exception:  # noqa: BLE001 - reconnect and retry once on transport errors
        browser = await drv._ensure_browser()
        return await browser.send(method, params)


async def _context(drv: Any, account: Account) -> str:
    async with drv._ctx_lock:
        await drv._ensure_browser()
        if ctx := drv._contexts.get(account.id):
            return ctx
        res = await drv._browser_send(
            "Target.createBrowserContext", {"disposeOnDetach": False},
        )
        drv._contexts[account.id] = res["browserContextId"]
        return res["browserContextId"]


async def _open_tab(drv: Any, account: Account) -> Tab:
    if missing := muse.missing_session_cookies(account.cookies):
        message = f"account is missing session cookies: {', '.join(missing)}"
        raise UpstreamAuthError(message)
    await drv._ensure_browser()
    if drv._chromium is None:
        message = "chromium process was never started"
        raise RuntimeError(message)
    context_id = await drv._context(account)
    # A window per tab: Chromium throttles background tabs of a shared window,
    # which made parallel requests on one account run one after another.
    target = await drv._browser_send(
        "Target.createTarget",
        {"url": "about:blank", "browserContextId": context_id, "newWindow": True},
    )
    target_id = target["targetId"]
    session = await CDPSession.connect(
        f"ws://127.0.0.1:{drv._chromium.port}/devtools/page/{target_id}",
    )
    for domain in ("Page", "Runtime", "Network"):
        await session.send(f"{domain}.enable")
    await _net_capture_enable(session)
    await session.send("Emulation.setFocusEmulationEnabled", {"enabled": True})
    await session.send("Page.setWebLifecycleState", {"state": "active"})
    await drv._set_cookies(session, account)
    return Tab(account.id, context_id, target_id, session)


async def _close_tab(drv: Any, tab: Tab) -> None:
    """Idempotent; marks the tab closed first so a cancelled close never leaves it
    counted as open or busy."""
    if tab.closed:
        return
    tab.closed, tab.busy = True, False
    await asyncio.shield(drv._dispose_tab(tab))


async def _dispose_tab(drv: Any, tab: Tab) -> None:
    async with drv._tab_cond:
        tabs = drv._tabs.get(tab.account_id, [])
        if tab in tabs:
            tabs.remove(tab)
        last = not tabs and not drv._opening.get(tab.account_id)
        context_id = drv._contexts.pop(tab.account_id, None) if last else None
        drv._tab_cond.notify_all()
    await tab.session.close()
    if drv._browser and not drv._browser.closed:
        with contextlib.suppress(Exception):
            await drv._browser.send("Target.closeTarget", {"targetId": tab.target_id})
        if context_id:
            with contextlib.suppress(Exception):
                await drv._browser.send(
                    "Target.disposeBrowserContext", {"browserContextId": context_id},
                )


async def _set_cookies(session: CDPSession, account: Account) -> None:
    floor = time.time() + 3600
    for name, value in account.cookies.items():
        if not value:
            continue
        exp = account.cookie_expires.get(name) or 0
        params = {
            "name": name,
            "value": value,
            "domain": ".muse.ai",
            "path": "/",
            "secure": True,
            # Never hand Chromium a past expiry; it would drop the cookie silently.
            "expires": exp if exp > floor else time.time() + 7 * 86400,
        }
        if name.startswith("__Host-"):
            # Chromium rejects __Host- cookies that carry a Domain attribute.
            params.pop("domain")
            params["url"] = "https://muse.ai/"
        await session.send("Network.setCookie", params)


def _forget(tab: Tab) -> None:
    tab.warm = False
    tab.hint = None
    tab.turns = []
    tab.image_count = 0
    tab.thread_url = ""


def _turn_pair_text(pair: Any) -> tuple[str, str] | None:
    """Render a (role, text) pair as strings when it really is a 2-item sequence."""
    try:
        first, second = pair
    except (TypeError, ValueError):
        return None
    return str(first), str(second)


def _restore_turns(hot: dict[str, Any]) -> list[tuple[str, str]]:
    """Rebuild the saved turn list from a hot-page record."""
    turns: list[tuple[str, str]] = []
    for item in cast(list[Any], hot.get("turns") or []):
        if isinstance(item, (list, tuple)):
            converted = _turn_pair_text(item)
            if converted is not None:
                turns.append(converted)
    return turns


def _parse_image_count(hot: dict[str, Any]) -> int:
    try:
        return int(hot.get("image_count") or 0)
    except (TypeError, ValueError):
        return 0


def _load_hot(drv: Any, tab: Tab, account: Account) -> None:
    """Restore the last conversation after a restart or a new browser tab."""
    if tab.turns or tab.thread_url:
        return
    hot = account.meta.get("hot_page")
    if not isinstance(hot, dict):
        return
    hot_dict = cast(dict[str, Any], hot)
    tab.turns = drv._restore_turns(hot_dict)
    tab.hint = hot_dict.get("hint") or None
    tab.thread_url = str(hot_dict.get("url") or "")
    tab.image_count = drv._parse_image_count(hot_dict)


def _save_hot(drv: Any, tab: Tab, account: Account, req: ChatRequest, url: str) -> None:
    if url:
        tab.thread_url = url
    tab.hint = req.conversation_hint
    tab.turns = req.turns
    tab.image_count = len(req.images)
    account.meta["hot_page"] = {
        "hint": req.conversation_hint or "",
        "turns": [list(turn) for turn in req.turns],
        "url": tab.thread_url,
        "image_count": tab.image_count,
    }
