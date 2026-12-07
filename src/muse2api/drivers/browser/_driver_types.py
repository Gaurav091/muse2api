"""Shared constants and data models for BrowserDriver."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from ...errors import Muse2APIError
from .cdp import CDPSession

# The poll is now a cheap queue drain (the page's MutationObserver does the DOM
# work), so the interval dropped from 150ms to 40ms and then 25ms —
# time-to-first-token overhead is bounded by this interval plus one trivial
# evaluate; the in-page observer batches mutations at 12ms, so a 25ms drain
# catches every snapshot without ever double-reading one.
POLL_INTERVAL = 0.025
# The stop-button ("generating") flag is a reliable end-of-reply signal, so two
# stable polls after it clears is enough — it used to require four, adding
# ~0.6s+ of pure tail latency to every request.
STABLE_POLLS_DONE = 2
STABLE_POLLS_FORCE = 40
# Past this many assistant bubbles the page gets slow and a new thread is cheaper.
HOT_BUBBLE_LIMIT = 16
# A new thread often shows "Connecting..." for 10-30s and then answers normally.
STALL_GIVE_UP = 45.0
QUOTA_CACHE_SECONDS = 1800.0


def quota_cache_seconds() -> float:
    """``MUSE2API_QUOTA_CACHE_S`` (read here: config.py has no knob for it)."""
    try:
        return max(0.0, float(os.environ.get("MUSE2API_QUOTA_CACHE_S", QUOTA_CACHE_SECONDS)))
    except ValueError:
        return QUOTA_CACHE_SECONDS


class AccountBusy(Muse2APIError):
    """Every tab of the account is serving a request; a quota read never takes one over."""

    status_code = 409
    error_type = "server_error"
    code = "account_busy"


def is_thread_url(url: str) -> bool:
    """A real muse conversation, not the empty "new thread" page."""
    path = urlsplit(url).path.rstrip("/")
    return path.startswith("/thread/") and path != "/thread/new"


@dataclass
class Tab:
    account_id: str
    context_id: str
    target_id: str
    session: CDPSession
    hint: str | None = None
    turns: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    image_count: int = 0
    thread_url: str = ""
    quota_note: str = ""
    """Last ignored quota-hint snippet, so a page polled every 0.6s logs it once."""
    warm: bool = False
    """The page shows a started thread holding only the warm-up exchange."""
    busy: bool = False
    stale: bool = False
    """Cookies were renewed; close this tab once it is idle."""
    closed: bool = False

    @property
    def has_state(self) -> bool:
        return bool(self.turns or self.thread_url)


_Tab = Tab




@dataclass
class _StreamState:
    """Mutable polling state shared across stream iterations."""
    base_count: int
    base_text: str
    started: float
    emitted: str = ""
    last: str | None = None
    stable: int = 0
    got_first: bool = False
    polls: int = 0
