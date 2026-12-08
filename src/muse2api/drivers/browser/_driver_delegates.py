"""Internal delegate methods for BrowserDriver."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ...accounts.model import Account
from ..base import (
    ChatRequest,
    InputImage,
    MuseDriver,
)
from . import (
    _driver_browser,
    _driver_hot,
    _driver_tabs,
    _driver_thread,
)
from ._driver_types import (
    Tab,
)
from .cdp import CDPSession


class _BrowserDriverDelegates(MuseDriver):
    async def startup(self) -> None:
        return await _driver_tabs.startup(self)

    async def shutdown(self) -> None:
        return await _driver_tabs.shutdown(self)

    async def health(self) -> dict[str, Any]:
        return await _driver_tabs.health(self)

    def _best_idle_tab(self, idle: list[Tab], prefer: Callable[[Tab], bool] | None) -> Tab | None:
        return _driver_tabs._best_idle_tab(idle, prefer)

    @staticmethod
    def _fallback_tab(idle: list[Tab]) -> Tab:
        return _driver_tabs._fallback_tab(idle)

    def _claim_or_plan(self, account: Account, tabs: list[Tab], limit: int, prefer: Callable[[Tab], bool] | None) -> tuple[Tab | None, bool]:
        return _driver_tabs._claim_or_plan(self, account, tabs, limit, prefer)

    def _drop_dead_tabs(self, tabs: list[Tab]) -> list[Tab]:
        return _driver_tabs._drop_dead_tabs(tabs)

    async def _checkout(self, account: Account, prefer: Callable[[Tab], bool] | None = None) -> Tab:
        return await _driver_tabs._checkout(self, account, prefer)

    async def _checkin(self, tab: Tab) -> None:
        return await _driver_tabs._checkin(self, tab)

    async def _notify_tabs(self) -> None:
        return await _driver_tabs._notify_tabs(self)

    async def _ensure_browser(self) -> CDPSession:
        return await _driver_browser._ensure_browser(self)

    async def _browser_send(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return await _driver_browser._browser_send(self, method, params)

    async def _context(self, account: Account) -> str:
        return await _driver_browser._context(self, account)

    async def _open_tab(self, account: Account) -> Tab:
        return await _driver_browser._open_tab(self, account)

    async def _close_tab(self, tab: Tab) -> None:
        return await _driver_browser._close_tab(self, tab)

    async def _dispose_tab(self, tab: Tab) -> None:
        return await _driver_browser._dispose_tab(self, tab)

    @staticmethod
    async def _set_cookies(session: CDPSession, account: Account) -> None:
        return await _driver_browser._set_cookies(session, account)

    @staticmethod
    def _forget(tab: Tab) -> None:
        return _driver_browser._forget(tab)

    @staticmethod
    def _turn_pair_text(pair: Any) -> tuple[str, str] | None:
        return _driver_browser._turn_pair_text(pair)

    @staticmethod
    def _restore_turns(hot: dict[str, Any]) -> list[tuple[str, str]]:
        return _driver_browser._restore_turns(hot)

    @staticmethod
    def _parse_image_count(hot: dict[str, Any]) -> int:
        return _driver_browser._parse_image_count(hot)

    def _load_hot(self, tab: Tab, account: Account) -> None:
        return _driver_browser._load_hot(self, tab, account)

    def _save_hot(self, tab: Tab, account: Account, req: ChatRequest, url: str) -> None:
        return _driver_browser._save_hot(self, tab, account, req, url)

    async def _href(self, tab: Tab) -> str:
        return await _driver_hot._href(self, tab)

    def _same_thread(self, href: str, tab: Tab) -> bool:
        return _driver_hot._same_thread(self, href, tab)

    def _chat_blocked(self, state: dict[str, Any]) -> bool:
        return _driver_hot._chat_blocked(self, state)

    async def _on_thread(self, tab: Tab) -> bool:
        return await _driver_hot._on_thread(self, tab)

    async def _soft_new_thread(self, tab: Tab) -> bool:
        return await _driver_hot._soft_new_thread(self, tab)

    async def _new_thread(self, tab: Tab) -> None:
        return await _driver_hot._new_thread(self, tab)

    async def _attach(self, tab: Tab, images: list[InputImage]) -> None:
        return await _driver_hot._attach(self, tab, images)

    async def _send(self, tab: Tab, prompt: str) -> None:
        return await _driver_hot._send(self, tab, prompt)

    def _quota_hint_snippet(self, tail: str) -> tuple[str, str] | None:
        return _driver_hot._quota_hint_snippet(self, tail)

    async def _state(self, tab: Tab, *, full: bool = False) -> dict[str, Any]:
        return await _driver_hot._state(self, tab, full=full)

    async def _prepare(self, tab: Tab, prompt: str, images: list[InputImage]) -> dict[str, Any]:
        return await _driver_hot._prepare(self, tab, prompt, images)

    async def _deny_approvals(self, tab: Tab) -> None:
        return await _driver_hot._deny_approvals(self, tab)

    async def _live_continuation(self, tab: Tab) -> bool:
        return await _driver_thread._live_continuation(self, tab)

    async def _open_saved(self, tab: Tab) -> None:
        return await _driver_thread._open_saved(self, tab)

    async def _pick_chat_tab(self, account: Account, req: ChatRequest) -> Tab:
        return await _driver_thread._pick_chat_tab(self, account, req)

    async def _open_fresh_thread(self, tab: Tab, account: Account, hint: str) -> None:
        return await _driver_thread._open_fresh_thread(self, tab, account, hint)

    async def _continue_existing_thread(self, tab: Tab, follow: str, images: list[InputImage]) -> tuple[str, list[InputImage]] | None:
        return await _driver_thread._continue_existing_thread(self, tab, follow, images)

    async def _try_continue(self, tab: Tab, req: ChatRequest, hint: str) -> tuple[str, list[InputImage]] | None:
        return await _driver_thread._try_continue(self, tab, req, hint)

    async def _resolve_thread(self, tab: Tab, account: Account, req: ChatRequest, hint: str) -> tuple[str, list[InputImage], bool]:
        return await _driver_thread._resolve_thread(self, tab, account, req, hint)

    async def _reject_previous_thread(self, tab: Tab, base: dict[str, Any]) -> None:
        return await _driver_thread._reject_previous_thread(tab, base)
