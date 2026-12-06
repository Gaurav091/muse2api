"""BrowserDriver helper functions (_driver_media)."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any, Literal, cast

from ...accounts.model import Account
from ...errors import (
    UpstreamError,
    UpstreamRefused,
    UpstreamTimeout,
)
from ..base import ImageRequest, InputImage, MediaResult, ProgressCallback, VideoRequest
from . import dom
from ._driver_types import (
    Tab,
)
from .cdp import CDPError

log = logging.getLogger(__name__)


def _media_prompt(prompt: str, kind: str, size: str | None, duration: int | None = None) -> str:
    hints: list[str] = []
    if size:
        hints.append(f"aspect ratio {size}")
    if duration:
        hints.append(f"{duration} seconds long")
    verb = "Generate an image" if kind == "image" else "Generate a video"
    suffix = f" ({', '.join(hints)})" if hints else ""
    return f"{verb}{suffix}: {prompt}"


async def _text_only_action(drv: Any, tab: Tab, kind: str, text: str, grace: float,
                            *, denied: bool, asked: bool) -> tuple[str, str | None]:
    """Handle a text-only reply: ask once, then probe for a link, else refuse."""
    if not asked:
        # The agent often finishes with the file only in its workspace:
        # after a denied upload, after post-processing that it shows as
        # an image gallery (raw, QC crops and final mixed together), or
        # when it recognises a repeat request and points at the earlier
        # file. Asking once gets the final file attached in chat.
        log.info("%s not attached (%s); asking for it in chat: %.120s", kind,
                 "denied approval" if denied else "text-only reply", text)
        await drv._send(tab, f"Please attach the final {kind} file here in "
                              "the chat" + (" instead of uploading it." if denied
                                            else ", as a single attachment."))
        return "ask", None
    probe: dict[str, Any] = await tab.session.evaluate(dom.LAST_BUBBLE_MEDIA) or {}
    links = [str(link) for link in cast(list[Any], probe.get("links", [])) if link]
    url = drv._pick_media_url(links, kind)
    if url:
        log.info("%s delivered as link in text bubble: %s", kind, url)
        return "link", url
    log.info("%s: no media after %.0fs grace; links=%s html=%.300s",
             kind, grace, links, probe.get("html", ""))
    return "refuse", text


async def _settle_text_only(drv: Any, tab: Tab, st: dict[str, Any], kind: str,
                            ctx: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Wait out text-only replies; ask once, then probe links or refuse."""
    text = st.get("lastText", "")
    if not (st.get("agentCount", 0) > ctx["base_count"] and text
            and not st.get("generating")):
        ctx["text_done_at"] = None
        return "continue", None
    if ctx["text_done_at"] is None:
        ctx["text_done_at"] = time.monotonic()
    if time.monotonic() - ctx["text_done_at"] < ctx["grace"]:
        return "continue", None
    action, payload = await drv._text_only_action(
        tab, kind, text, ctx["grace"], denied=ctx["denied"], asked=ctx["asked"])
    if action == "ask":
        ctx["asked"] = True
        ctx["text_done_at"] = None
        ctx["base_count"] = st.get("agentCount", 0)
        return "continue", None
    if action == "link":
        return "link", {"src": payload, "kind": kind}
    message = f"upstream replied with text only: {text[:200]}"
    raise UpstreamRefused(message)


def _fresh_attachment(new_atts: list[Any], kind: str) -> dict[str, Any] | None:
    """First ready attachment of ``kind``, or None."""
    for a in new_atts:
        if not isinstance(a, dict):
            continue
        d = cast(dict[str, Any], a)
        if d.get("src") and d.get("kind") == kind:
            return d
    return None


def _has_pending_attachment(new_atts: list[Any], kind: str) -> bool:
    """An attachment node for ``kind`` is present but its blob src is not ready."""
    for a in new_atts:
        if isinstance(a, dict) and kind in (cast(dict[str, Any], a).get("tid") or ""):
            return True
    return False


async def _step_media(drv: Any, tab: Tab, st: dict[str, Any], kind: str,
                      ctx: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Advance one media-wait iteration; returns (action, payload)."""
    new_atts = st.get("attachments", [])[ctx["base_atts"]:]
    fresh = drv._fresh_attachment(new_atts, kind)
    if fresh is not None:
        return "fresh", fresh
    ctx["busy"] = bool(st.get("generating")) or drv._has_pending_attachment(new_atts, kind)
    # An attachment node for this kind is on the page but its (blob) src
    # has not loaded yet -> media is still finalising, keep waiting.
    if drv._has_pending_attachment(new_atts, kind):
        ctx["text_done_at"] = None
        return "continue", None
    return await drv._settle_text_only(tab, st, kind, ctx)


def _wait_expired(drv: Any, elapsed: float, timeout: float, ctx: dict[str, Any]) -> bool:
    """The wait has run out and media is not visibly still finishing."""
    return elapsed >= timeout and not (ctx["busy"] and elapsed < timeout * drv._OVERRUN_FACTOR)


async def _wait_media(drv: Any, tab: Tab, base: dict[str, Any], kind: str, timeout: float,
                      *, on_progress: ProgressCallback | None,
                      cancel: asyncio.Event | None) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "base_atts": len(base.get("attachments", [])),
        "base_count": base.get("agentCount", 0),
        "grace": drv._MEDIA_GRACE.get(kind, 8.0),
        "denied": False,
        "asked": False,
        "text_done_at": None,
        "busy": False,
    }
    started = time.monotonic()
    while True:
        elapsed = time.monotonic() - started
        if drv._wait_expired(elapsed, timeout, ctx):
            break
        if cancel and cancel.is_set():
            raise asyncio.CancelledError
        await asyncio.sleep(0.6)
        st = await drv._state(tab)
        if st.get("approval"):
            await drv._deny_approvals(tab)
            ctx["denied"], ctx["text_done_at"] = True, None
            continue
        if on_progress:
            on_progress(min(95, int(elapsed / timeout * 100)))
        outcome, payload = await drv._step_media(tab, st, kind, ctx)
        if outcome in ("fresh", "link"):
            return payload  # type: ignore[return-value]  # payload non-None for these outcomes
    if ctx["busy"]:
        log.warning("%s still generating after %.0fs; giving up", kind, elapsed)
    message = f"{kind} generation timed out"
    raise UpstreamTimeout(message)


def _pick_media_url(drv: Any, links: list[str], kind: str) -> str | None:
    """Best media URL from a reply bubble, or None if nothing looks like one."""
    exts = drv._VIDEO_EXT if kind == "video" else drv._IMAGE_EXT

    def score(u: str) -> int:
        low = u.lower()
        path = low.split("?", 1)[0].split("#", 1)[0]
        if u.startswith("blob:") or path.endswith(exts):
            return 3
        if any(h in low for h in drv._MEDIA_HOSTS):
            return 2
        if any(seg in low for seg in drv._MEDIA_PATHS):
            return 1
        return 0

    cands = [u for u in links if u and not u.startswith(("mailto:", "javascript:"))]
    cands.sort(key=score, reverse=True)
    return cands[0] if cands and score(cands[0]) > 0 else None


async def _download(drv: Any, tab: Tab, att: dict[str, Any], kind: str) -> MediaResult:
    res: dict[str, Any] = await tab.session.evaluate(dom.fetch_as_base64(att["src"]),
                                                     await_promise=True, timeout=300)
    if not (res or {}).get("ok"):
        message = f"failed to download generated {kind}: {(res or {}).get('err')}"
        raise UpstreamError(message)
    mime = res.get("mime") or ("video/mp4" if kind == "video" else "image/png")
    media_kind = cast(Literal["image", "video"], kind)
    return MediaResult(data=base64.b64decode(res["b64"]), mime=mime, kind=media_kind,
                       width=att.get("w") or None, height=att.get("h") or None)


async def _generate(drv: Any, account: Account, prompt: str, images: list[InputImage],
                    kind: str, timeout: float, *,
                    on_progress: ProgressCallback | None,
                    cancel: asyncio.Event | None) -> MediaResult:
    # Media always starts a fresh thread, so keep tabs holding a chat (or a warm
    # thread) for chats.
    tab = await drv._checkout(account, prefer=lambda t: not t.has_state and not t.warm)
    try:
        base = await drv._prepare(tab, prompt, images)
        att = await drv._wait_media(
            tab, base, kind, timeout, on_progress=on_progress, cancel=cancel,
        )
        return await drv._download(tab, att, kind)
    except CDPError as exc:
        await drv._close_tab(tab)
        message = f"browser error: {exc}"
        raise UpstreamError(message) from exc
    finally:
        await drv._checkin(tab)


async def generate_image(drv: Any, account: Account, req: ImageRequest) -> list[MediaResult]:
    prompt = drv._media_prompt(req.prompt, "image", req.size)
    results: list[MediaResult] = []
    for _ in range(max(1, req.n)):
        r = await drv._generate(
            account, prompt, req.reference_images, "image", req.timeout,
            on_progress=req.on_progress, cancel=req.cancel,
        )
        r.revised_prompt = req.prompt
        results.append(r)
    return results


async def generate_video(drv: Any, account: Account, req: VideoRequest) -> MediaResult:
    prompt = drv._media_prompt(req.prompt, "video", req.size, req.duration)
    images = [req.first_frame] if req.first_frame else []
    return await drv._generate(
        account, prompt, images, "video", req.timeout,
        on_progress=req.on_progress, cancel=req.cancel,
    )
