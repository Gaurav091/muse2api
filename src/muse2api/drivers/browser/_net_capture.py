"""Env-gated XHR capture for the HTTP-driver feasibility spike.

``MUSE2API_NET_CAPTURE=1`` makes the browser driver enable the CDP Network
domain on its session and log every XHR/fetch request (method, URL, and
post body for the ones that carry one). The log answers the only question
the HTTP driver hinges on: is muse.ai's chat a plain authenticated
JSON API, or a websocket/SSE stream that still needs the browser?

Off by default; a capture never alters the request path.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("muse2api.net_capture")
# Opt-in diagnostic (MUSE2API_NET_CAPTURE=1): the root logger's default WARNING
# level must not swallow it when armed.
log.setLevel(logging.INFO)

_SKIP_SUFFIXES = (".js", ".css", ".png", ".jpg", ".jpeg", ".svg", ".woff", ".woff2", ".ico")


_ENV_ANCHOR = Path(__file__).resolve().parents[4] / ".env"
_env_cache: bool | None = None


def _env_file_flag() -> bool:
    """Fallback read of the repo .env — pydantic loads it into Settings, which
    never lands in os.environ, so an os.environ-only check misses it."""
    global _env_cache
    if _env_cache is not None:
        return _env_cache
    flag = False
    try:
        for line in _ENV_ANCHOR.read_text(encoding="utf-8").splitlines():
            if line.strip() == "MUSE2API_NET_CAPTURE=1":
                flag = True
                break
    except OSError:
        flag = False
    _env_cache = flag
    return flag


def capture_enabled() -> bool:
    return os.environ.get("MUSE2API_NET_CAPTURE", "") == "1" or _env_file_flag()


def _interesting(url: str) -> bool:
    low = url.lower()
    if low.startswith(("data:", "blob:", "chrome-extension:")):
        return False
    return not low.split("?", 1)[0].endswith(_SKIP_SUFFIXES)


async def enable_on(session: Any) -> None:
    """Enable Network capture on a CDP session (best-effort, never raises)."""
    if not capture_enabled():
        return
    try:
        session.on(
            "Network.requestWillBeSent",
            _on_request,
        )
        await session.send("Network.enable", {"maxResourceBufferSize": 5_000_000, "maxTotalBufferSize": 20_000_000})
        log.info("[NET-CAPTURE] armed: XHR/fetch requests will be logged")
    except Exception as exc:  # noqa: BLE001 — capture is diagnostic-only
        log.warning("[NET-CAPTURE] could not arm: %s", exc)


def _on_request(params: dict[str, Any]) -> None:
    """CDP hands listeners the event PARAMS object (cdp._safe_callback), not the
    ``{method, params}`` envelope — accept both shapes."""
    try:
        msg = params.get("params", params) if isinstance(params, dict) else {}
        req = msg.get("request", {})
        url = str(req.get("url", ""))
        if not _interesting(url):
            return
        kind = params.get("type", "?")
        body = req.get("postData") or ""
        body_preview = body[:600] if body else ""
        log.info(
            "[NET-CAPTURE] %s %s type=%s%s",
            req.get("method", "?"),
            url[:400],
            kind,
            f" body={body_preview}" if body_preview else "",
        )
    except Exception:  # noqa: BLE001 — logging must never raise
        pass
