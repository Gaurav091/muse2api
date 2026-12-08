"""Browser driver: operates the muse.ai web client in headless Chromium over CDP."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import MappingProxyType
from typing import Any

from ...accounts.model import Account
from ...config import Settings
from ...upstream import muse
from ..base import (
    ChatRequest,
    DriverCapabilities,
    ImageRequest,
    InputImage,
    MediaResult,
    ProgressCallback,
    SessionInfo,
    VideoRequest,
)
from . import (
    _driver_media,
    _driver_quota,
    _driver_stream,
    _driver_thread,
)
from ._driver_delegates import _BrowserDriverDelegates
from ._driver_stream import SnapshotDeltas
from ._driver_types import (
    HOT_BUBBLE_LIMIT,
    POLL_INTERVAL,
    QUOTA_CACHE_SECONDS,
    STABLE_POLLS_DONE,
    STABLE_POLLS_FORCE,
    STALL_GIVE_UP,
    AccountBusy,
    Tab,
    _StreamState,
    is_thread_url,
    quota_cache_seconds,
)
from .cdp import CDPSession
from .chromium import ChromiumProcess

__all__ = [
    "AccountBusy",
    "BrowserDriver",
    "HOT_BUBBLE_LIMIT",
    "POLL_INTERVAL",
    "QUOTA_CACHE_SECONDS",
    "STABLE_POLLS_DONE",
    "STABLE_POLLS_FORCE",
    "STALL_GIVE_UP",
    "SnapshotDeltas",
    "Tab",
    "_Tab",
    "_StreamState",
    "asyncio",
    "is_thread_url",
    "muse",
    "quota_cache_seconds",
]


_Tab = Tab


class BrowserDriver(_BrowserDriverDelegates):
    name = "browser"
    capabilities = DriverCapabilities(chat=True, image=True, video=True, quota=True)
    _SOFT_NAV_TIMEOUT = 8.0
    _WARM_REPLY_TIMEOUT = 90.0
    _WARM_RETRY_DELAY = 60.0
    _WARM_MAX_FAILED_ROUNDS = 3
    _MEDIA_GRACE = MappingProxyType({"video": 90.0, "image": 8.0})
    _OVERRUN_FACTOR = 2.5
    _VIDEO_EXT = (".mp4", ".webm", ".mov", ".m4v")
    _IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif")
    _MEDIA_HOSTS = (
        "videodelivery.net", "cloudflarestream.com", "cloudflarestorage.com",
        "r2.cloudflarestorage.com", "amazonaws.com", "googleusercontent.com",
    )
    _MEDIA_PATHS = ("/media/", "/download", "/dl/", "/video", "/attachment", "/files/")
    _QUOTA_CLICK_TIMEOUT = 8.0
    _QUOTA_READ_TIMEOUT = 12.0
    _ESCAPE_PAUSE = 0.1

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chromium: ChromiumProcess | None = None
        self._browser: CDPSession | None = None
        # One browser context (cookie jar) per account, holding up to
        # account_max_concurrency tabs; each request checks one tab out.
        self._contexts: dict[str, str] = {}
        self._tabs: dict[str, list[Tab]] = {}
        self._opening: dict[str, int] = {}
        self._tab_cond = asyncio.Condition()
        self._ctx_lock = asyncio.Lock()
        # Last quota snapshot per account (see ``quota``) and the lock serialising reads.
        self._quota_cache: dict[str, dict[str, Any]] = {}
        self._quota_locks: dict[str, asyncio.Lock] = {}
        self._warming: dict[str, asyncio.Task[None]] = {}

    async def chat_stream(self, account: Account, req: ChatRequest) -> AsyncIterator[str]:
        async for delta in _driver_stream.chat_stream(self, account, req):
            yield delta

    async def chat_complete(self, account: Account, req: ChatRequest) -> str:
        return await _driver_stream.chat_complete(self, account, req)

    async def _begin_chat(self, account: Account, req: ChatRequest):
        return await _driver_thread._begin_chat(self, account, req)

    def _enforce_stream_deadlines(self, req: ChatRequest, elapsed: float, *, got_first: bool) -> None:
        return _driver_thread._enforce_stream_deadlines(self, req, elapsed, got_first=got_first)

    @staticmethod
    def _raise_if_stalled(elapsed: float, st: dict[str, Any]) -> None:
        return _driver_thread._raise_if_stalled(elapsed, st)

    @staticmethod
    def _stream_settled(st: dict[str, Any], stable: int, text: str = '') -> bool:
        return _driver_thread._stream_settled(st, stable, text)

    async def _finish_stream(self, tab: Tab, account: Account, req: ChatRequest, *, finished: bool) -> None:
        return await _driver_thread._finish_stream(self, tab, account, req, finished=finished)

    @staticmethod
    def _reply_text(st: dict[str, Any], base_count: int) -> str:
        return _driver_stream._reply_text(st, base_count)

    async def _poll_stream(self, tab: Tab, req: ChatRequest, state: _StreamState) -> tuple[_StreamState, bool, str | None]:
        return await _driver_stream._poll_stream(self, tab, req, state)

    def _poll_reply(self, tab: Tab, base: dict[str, Any], req: ChatRequest) -> AsyncIterator[str]:
        return _driver_stream._poll_reply(self, tab, base, req)

    def prewarm(self, account: Account) -> None:
        return _driver_stream.prewarm(self, account)

    async def _fill_warm(self, account: Account) -> None:
        return await _driver_stream._fill_warm(self, account)

    async def _warm_one(self, account: Account, tab: Tab) -> bool:
        return await _driver_stream._warm_one(self, account, tab)

    def _has_warm_slot(self, tabs: list[Tab], pending: int) -> bool:
        return _driver_stream._has_warm_slot(self, tabs, pending)

    def _free_slots(self, account: Account, tabs: list[Tab]) -> int:
        return _driver_stream._free_slots(self, account, tabs)

    async def _checkout_for_warming(self, account: Account, pending: int = 0) -> Tab | None:
        return await _driver_stream._checkout_for_warming(self, account, pending)

    async def _warm_up(self, tab: Tab) -> None:
        return await _driver_stream._warm_up(self, tab)

    @staticmethod
    def _media_prompt(prompt: str, kind: str, size: str | None, duration: int | None = None) -> str:
        return _driver_media._media_prompt(prompt, kind, size, duration)

    async def _text_only_action(self, tab: Tab, kind: str, text: str, grace: float, *, denied: bool, asked: bool) -> tuple[str, str | None]:
        return await _driver_media._text_only_action(self, tab, kind, text, grace, denied=denied, asked=asked)

    async def _settle_text_only(self, tab: Tab, st: dict[str, Any], kind: str, ctx: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        return await _driver_media._settle_text_only(self, tab, st, kind, ctx)

    @staticmethod
    def _fresh_attachment(new_atts: list[Any], kind: str) -> dict[str, Any] | None:
        return _driver_media._fresh_attachment(new_atts, kind)

    @staticmethod
    def _has_pending_attachment(new_atts: list[Any], kind: str) -> bool:
        return _driver_media._has_pending_attachment(new_atts, kind)

    async def _step_media(self, tab: Tab, st: dict[str, Any], kind: str, ctx: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        return await _driver_media._step_media(self, tab, st, kind, ctx)

    def _wait_expired(self, elapsed: float, timeout: float, ctx: dict[str, Any]) -> bool:
        return _driver_media._wait_expired(self, elapsed, timeout, ctx)

    async def _wait_media(self, tab: Tab, base: dict[str, Any], kind: str, timeout: float, *, on_progress: ProgressCallback | None, cancel: asyncio.Event | None) -> dict[str, Any]:
        return await _driver_media._wait_media(self, tab, base, kind, timeout, on_progress=on_progress, cancel=cancel)

    @classmethod
    def _pick_media_url(cls, links: list[str], kind: str) -> str | None:
        return _driver_media._pick_media_url(cls, links, kind)

    async def _download(self, tab: Tab, att: dict[str, Any], kind: str) -> MediaResult:
        return await _driver_media._download(self, tab, att, kind)

    async def _generate(self, account: Account, prompt: str, images: list[InputImage], kind: str, timeout: float, *, on_progress: ProgressCallback | None, cancel: asyncio.Event | None) -> MediaResult:
        return await _driver_media._generate(self, account, prompt, images, kind, timeout, on_progress=on_progress, cancel=cancel)

    async def generate_image(self, account: Account, req: ImageRequest) -> list[MediaResult]:
        return await _driver_media.generate_image(self, account, req)

    async def generate_video(self, account: Account, req: VideoRequest) -> MediaResult:
        return await _driver_media.generate_video(self, account, req)

    def _live_tabs(self, account: Account) -> list[Tab]:
        return _driver_quota._live_tabs(self, account)

    def _retire_tabs(self, account: Account) -> list[Tab]:
        return _driver_quota._retire_tabs(self, account)

    async def renew_session(self, account: Account) -> SessionInfo:
        return await _driver_quota.renew_session(self, account)

    def forget_quota(self, account_id: str) -> None:
        return _driver_quota.forget_quota(self, account_id)

    def _cached_quota(self, account_id: str) -> dict[str, Any] | None:
        return _driver_quota._cached_quota(self, account_id)

    async def quota(self, account: Account) -> dict[str, Any]:
        return await _driver_quota.quota(self, account)

    def _idle_tabs(self, tabs: list[Tab]) -> list[Tab]:
        return _driver_quota._idle_tabs(self, tabs)

    @staticmethod
    def _first_free_idle(idle: list[Tab]) -> Tab:
        return _driver_quota._first_free_idle(idle)

    def _all_busy(self, tabs: list[Tab], account: Account) -> bool:
        return _driver_quota._all_busy(self, tabs, account)

    async def _checkout_idle(self, account: Account) -> Tab:
        return await _driver_quota._checkout_idle(self, account)

    async def _click_js(self, tab: Tab, expr: str) -> bool:
        return await _driver_quota._click_js(self, tab, expr)

    async def _escape(self, tab: Tab) -> None:
        return await _driver_quota._escape(self, tab)

    async def _poll_quota_dialog(self, tab: Tab) -> dict[str, Any]:
        return await _driver_quota._poll_quota_dialog(self, tab)

    async def _close_settings_dialog(self, tab: Tab) -> None:
        return await _driver_quota._close_settings_dialog(self, tab)

    async def _read_quota(self, tab: Tab) -> dict[str, Any]:
        return await _driver_quota._read_quota(self, tab)
