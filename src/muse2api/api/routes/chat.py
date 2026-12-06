from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ...core.media import load_image_ref
from ...core.models import resolve_model
from ...core.prompt import FlatPrompt, flatten_messages, message_turns
from ...core.tools import (
    extract_tool_calls,
    is_refusal,
    needs_tool_nudge,
    sanitize_response_text,
    synthesize_tool_response,
)
from ...drivers.base import ChatRequest, InputImage
from ...errors import InvalidRequest, Muse2APIError
from ...services.container import Services
from ..deps import conversation_key, get_services, require_api_key
from ..schemas import ChatCompletionRequest

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"], dependencies=[Depends(require_api_key)])


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _sse(payload: dict[str, Any] | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n".encode()


def _derive_conversation_hint(request: Request, body: ChatCompletionRequest) -> str | None:
    """Return explicit conversation key, or derive one for multi-turn tool sessions."""
    explicit = conversation_key(request, body.user)
    if explicit:
        return explicit
    if not body.tools:
        return None
    session_hdr = (
        request.headers.get("x-session-id")
        or request.headers.get("x-conversation-id")
        or ""
    ).strip()
    if session_hdr:
        return f"{getattr(request.state, 'key_id', '')}:sess:{session_hdr}"
    seed_parts: list[str] = []
    for m in body.messages:
        if m.role in ("system", "developer", "user"):
            txt = _user_text_from_message(m) or ""
            if txt:
                seed_parts.append(f"{m.role}:{txt[:500]}")
        if len(seed_parts) >= 2:
            break
    if not seed_parts:
        return None
    digest = hashlib.sha256("\n".join(seed_parts).encode()).hexdigest()[:16]
    return f"{getattr(request.state, 'key_id', '')}:tools:{digest}"


async def _build_chat_request(request: Request, body: ChatCompletionRequest,
                              svc: Services, flat: FlatPrompt) -> tuple[ChatRequest, asyncio.Event]:
    """Assemble the upstream ChatRequest from the flattened message payload."""
    images = [InputImage(*(await load_image_ref(ref))) for ref in flat.images]
    cancel = asyncio.Event()
    req = ChatRequest(
        prompt=flat.text,
        model=resolve_model(body.model, "chat").id,
        images=images,
        timeout=svc.settings.chat_timeout,
        first_token_timeout=svc.settings.first_token_timeout,
        conversation_hint=_derive_conversation_hint(request, body),
        turns=message_turns([m.model_dump() for m in body.messages]),
        cancel=cancel,
    )
    return req, cancel


def _completion_payload(ids: _CompletionIds, text: str,
                        prompt_text: str) -> dict[str, Any]:
    """Assemble the non-streaming chat completion response."""
    return {
        "id": ids.completion_id,
        "object": "chat.completion",
        "created": ids.created,
        "model": ids.model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": _usage(prompt_text, text),
    }


def _usage(prompt_text: str, completion_text: str) -> dict[str, Any]:
    pt = _approx_tokens(prompt_text)
    ct = _approx_tokens(completion_text)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


def _tool_calls_payload(ids: _CompletionIds, text: str,
                        tool_calls: list[dict[str, Any]],
                        prompt_text: str) -> dict[str, Any]:
    """Assemble a non-streaming completion that ends in tool calls."""
    return {
        "id": ids.completion_id,
        "object": "chat.completion",
        "created": ids.created,
        "model": ids.model_name,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": text,
                "tool_calls": tool_calls,
            },
            "finish_reason": "tool_calls",
        }],
        "usage": _usage(prompt_text, text),
    }


def _tool_deltas(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Render tool calls as streaming delta fragments."""
    out: list[dict[str, Any]] = []
    for i, tc in enumerate(tool_calls):
        out.append({
            "index": i,
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
            },
        })
    return out


_CHUNK_OBJECT = "chat.completion.chunk"

def _tool_calls_chunk(completion_id: str, created: int, model_name: str,
                      remaining: str, tool_calls: list[dict[str, Any]]) -> bytes:
    return _sse({
        "id": completion_id,
        "object": _CHUNK_OBJECT,
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": {
                "role": "assistant",
                "content": remaining,
                "tool_calls": _tool_deltas(tool_calls),
            },
            "finish_reason": None,
        }],
    })


def _tool_calls_finish(completion_id: str, created: int, model_name: str) -> bytes:
    return _sse({
        "id": completion_id,
        "object": _CHUNK_OBJECT,
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
    })


def _usage_chunk(completion_id: str, created: int, model_name: str,
                 prompt_text: str, completion_text: str) -> bytes:
    return _sse({
        "id": completion_id,
        "object": _CHUNK_OBJECT,
        "created": created,
        "model": model_name,
        "choices": [],
        "usage": _usage(prompt_text, completion_text),
    })


async def _collect_first(stream: AsyncIterator[str], svc: Services) -> tuple[str, list[bytes]]:
    """Pre-fetch the first delta; emit SSE heartbeats while waiting (C4)."""
    interval = float(svc.settings.stream_heartbeat_interval)
    if interval <= 0:
        try:
            return await anext(stream), []
        except StopAsyncIteration:
            return "", []
    pending = asyncio.ensure_future(anext(stream))
    heartbeats: list[bytes] = []
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if done:
                try:
                    return pending.result(), heartbeats
                except StopAsyncIteration:
                    return "", heartbeats
            heartbeats.append(b": keepalive\n\n")
    finally:
        if not pending.done():
            pending.cancel()


def _available_tool_names(body: ChatCompletionRequest) -> list[str]:
    return [t.get("function", t).get("name") for t in (body.tools or [])]


def _message_has_tool_run(m: Any) -> bool:
    """A message that either returned a tool result or requested tool calls."""
    return m.role == "tool" or bool(getattr(m, "tool_calls", None))


def _user_text_from_message(m: Any) -> str | None:
    """Plain text of a user message, or None when it carries none."""
    content = getattr(m, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in cast(list[Any], content):
            if isinstance(p, dict):
                text = cast(dict[str, Any], p).get("text")
                if text is not None:
                    parts.append(str(text))
        return " ".join(parts)
    return None


def _last_user_query_from_body(body: ChatCompletionRequest) -> str:
    has_tool_run = False
    for m in reversed(body.messages):
        if _message_has_tool_run(m):
            has_tool_run = True
        elif m.role == "user":
            if has_tool_run:
                return ""
            text = _user_text_from_message(m)
            if text is not None:
                return text
    return ""


async def _run_nudge_once(
    svc: Services,
    body: ChatCompletionRequest,
    request_hint: str | None,
    raw_msgs: list[dict[str, Any]],
    prior_reply: str,
    nudge: str,
    cancel: asyncio.Event | None,
) -> str:
    """Send one in-thread nudge turn to Muse and return its raw text."""
    spec = resolve_model(body.model, "chat")
    nudged_msgs = raw_msgs + [
        {"role": "assistant", "content": prior_reply},
        {"role": "user", "content": nudge},
    ]
    nudged_flat = flatten_messages(nudged_msgs, tools=body.tools)
    turns = message_turns(raw_msgs) + [("assistant", prior_reply), ("user", nudge)]
    req = ChatRequest(
        prompt=nudged_flat.text or nudge,
        model=spec.id,
        images=[],
        timeout=svc.settings.chat_timeout,
        first_token_timeout=svc.settings.first_token_timeout,
        conversation_hint=request_hint,
        turns=turns,
        cancel=cancel or asyncio.Event(),
    )
    return "".join([d async for d in svc.gateway.chat_stream(req)])


def _latest_user_text(body: ChatCompletionRequest) -> str:
    """Return the most recent non-empty user message text, even after tool turns."""
    for m in reversed(body.messages):
        if m.role == "user":
            text = _user_text_from_message(m)
            if text:
                return text
    return ""


def _parse_tool_args(fn: dict[str, Any]) -> tuple[str, str]:
    """Parse tool name and target from a function dict.

    Returns: (name_lower, normalized_target) or (\"\", \"\") when unavailable.
    """
    name = str(fn.get("name", "")).lower()
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except (TypeError, ValueError):
        args = {}
    target = str(
        args.get("filePath") or args.get("path") or args.get("command") or "",
    ).strip()
    return name, target


def _already_called_keys(raw_msgs: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Return (tool_name_lower, normalized_target) pairs already run in the current turn."""
    seen: set[tuple[str, str]] = set()
    for m in reversed(raw_msgs):
        if m.get("role") == "user":
            break
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name, target = _parse_tool_args(fn)
            if name and target:
                seen.add((name, target))
    return seen


def _is_duplicate_fallback(
    calls: list[dict[str, Any]], seen: set[tuple[str, str]],
) -> bool:
    """True when every synthesized call repeats one already executed this turn."""
    if not seen:
        return False
    for tc in calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name", "")).lower()
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {}
        target = str(
            args.get("filePath") or args.get("path") or args.get("command") or "",
        ).strip()
        if (name, target) not in seen:
            return False
    return True


def _fallback_from_candidates(
    candidates: tuple[str, ...],
    tool_names: list[str],
    effective_q: str,
    raw_msgs: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str | None, str] | None:
    """Try synthesizing non-duplicate fallback tool calls from candidate responses."""
    if not effective_q:
        return None
    seen = _already_called_keys(raw_msgs or [])
    for candidate in candidates:
        calls, rem = extract_tool_calls(candidate, tool_names, user_query=effective_q)
        if calls and not _is_duplicate_fallback(calls, seen):
            return calls, rem, candidate
    return None


async def _try_tool_nudge(
    svc: Services,
    body: ChatCompletionRequest,
    request_hint: str | None,
    produced: str,
    user_q: str,
    cancel: asyncio.Event | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None, str]:
    """If Muse promised a tool call, refused, or faked an edit in prose, nudge in-thread."""
    raw_msgs = [m.model_dump() for m in body.messages]
    tool_names = _available_tool_names(body)
    nudge = needs_tool_nudge(produced, raw_msgs, tool_names)
    if not nudge:
        return None, None, produced

    log.info("tool_nudge triggered (produced len=%d)", len(produced))
    nudged_text = await _run_nudge_once(svc, body, request_hint, raw_msgs, produced, nudge, cancel)

    calls, remaining = extract_tool_calls(nudged_text, tool_names, user_query=user_q)
    if calls:
        return calls, remaining, nudged_text

    if retry_nudge := needs_tool_nudge(nudged_text, raw_msgs, tool_names):
        log.info("tool_nudge retry after incomplete turn (len=%d)", len(nudged_text))
        nudged_text = await _run_nudge_once(
            svc, body, request_hint, raw_msgs, nudged_text, retry_nudge, cancel,
        )
        calls, remaining = extract_tool_calls(nudged_text, tool_names, user_query=user_q)
        if calls:
            return calls, remaining, nudged_text

    fb = _fallback_from_candidates(
        (nudged_text, produced), tool_names, user_q or _latest_user_text(body), raw_msgs,
    )
    if fb is not None:
        return fb

    if nudged_text.strip() and not is_refusal(nudged_text):
        return None, None, nudged_text

    return None, None, produced


async def _non_streaming(stream: AsyncIterator[str], body: ChatCompletionRequest,
                         flat: FlatPrompt, ids: _CompletionIds,
                         svc: Services | None = None,
                         hint: str | None = None) -> dict[str, Any]:
    """Non-streaming completion, with optional tool-call reconstruction."""
    text = "".join([d async for d in stream])
    user_q = _last_user_query_from_body(body)
    if body.tools:
        tool_names = _available_tool_names(body)
        tool_calls, remaining = extract_tool_calls(text, tool_names)
        if not tool_calls and svc is not None:
            tool_calls, remaining, text = await _try_tool_nudge(svc, body, hint, text, user_q)
        elif not tool_calls and user_q:
            tool_calls, remaining = extract_tool_calls(text, tool_names, user_query=user_q)
        if tool_calls:
            return _tool_calls_payload(ids, sanitize_response_text(remaining or ""),
                                       tool_calls, flat.text)
    clean_text = sanitize_response_text(text)
    if is_refusal(text):
        syn = synthesize_tool_response([m.model_dump() for m in body.messages])
        if syn:
            clean_text = syn
    return _completion_payload(ids, clean_text, flat.text)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(body: ChatCompletionRequest, request: Request,
                           svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any] | StreamingResponse:
    request.state.model = body.model  # logged even if it does not resolve
    spec = resolve_model(body.model, "chat")
    request.state.model = body.model or spec.id
    user_q = _last_user_query_from_body(body)
    tool_names = _available_tool_names(body)
    log.info("chat_completions: stream=%s, tools=%s, user_q=%r, msgs=%d",
             body.stream, tool_names, user_q, len(body.messages))
    flat = flatten_messages([m.model_dump() for m in body.messages], tools=body.tools)
    if not flat.text and not flat.images:
        message = "messages contain no text or images"
        raise InvalidRequest(message)

    req, cancel = await _build_chat_request(request, body, svc, flat)
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    model_name = body.model or spec.id
    stream = svc.gateway.chat_stream(req)

    ids = _CompletionIds(completion_id, created, model_name)
    if not body.stream:
        return await _non_streaming(stream, body, flat, ids, svc=svc, hint=req.conversation_hint)

    return await _streaming(stream, _StreamCtx(svc, body, flat, ids, cancel, req.conversation_hint))


@dataclass(frozen=True)
class _CompletionIds:
    """Identifiers shared by every completion response built in this module."""
    completion_id: str
    created: int
    model_name: str


@dataclass(frozen=True)
class _StreamCtx:
    """Bundle passed to the streaming SSE builders."""
    svc: Services
    body: ChatCompletionRequest
    flat: FlatPrompt
    ids: _CompletionIds
    cancel: asyncio.Event
    conversation_hint: str | None = None


def _chunk(ids: _CompletionIds, delta: dict[str, Any],
           finish: str | None = None) -> dict[str, Any]:
    return {
        "id": ids.completion_id, "object": _CHUNK_OBJECT,
        "created": ids.created, "model": ids.model_name,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


async def _stream_tools(stream: AsyncIterator[str], ctx: _StreamCtx,
                        first: str) -> AsyncIterator[bytes]:
    """Streamed chat with tool extraction (full output is buffered)."""
    produced = first or ""
    async for delta in stream:
        produced += delta
    user_q = _last_user_query_from_body(ctx.body)
    log.info("_stream_tools: produced len=%d, user_q=%r, text_preview=%r",
             len(produced), user_q, produced[:100])
    tool_calls, remaining = extract_tool_calls(produced, _available_tool_names(ctx.body))
    if not tool_calls:
        tool_calls, remaining, produced = await _try_tool_nudge(
            ctx.svc, ctx.body, ctx.conversation_hint, produced, user_q, ctx.cancel,
        )
    if tool_calls:
        clean_remaining = sanitize_response_text(remaining or "")
        yield _tool_calls_chunk(ctx.ids.completion_id, ctx.ids.created, ctx.ids.model_name,
                                clean_remaining, tool_calls)
        yield _tool_calls_finish(ctx.ids.completion_id, ctx.ids.created, ctx.ids.model_name)
    else:
        clean_text = sanitize_response_text(produced)
        if is_refusal(produced):
            syn = synthesize_tool_response([m.model_dump() for m in ctx.body.messages])
            if syn:
                clean_text = syn
        yield _sse(_chunk(ctx.ids, {"role": "assistant", "content": clean_text}))
        yield _sse(_chunk(ctx.ids, {}, "stop"))
    if (ctx.body.stream_options or {}).get("include_usage"):
        yield _usage_chunk(ctx.ids.completion_id, ctx.ids.created, ctx.ids.model_name,
                           ctx.flat.text, produced)


async def _stream_plain(stream: AsyncIterator[str], ctx: _StreamCtx,
                        first: str) -> AsyncIterator[bytes]:
    """Streamed chat without tool extraction (deltas are forwarded)."""
    produced = first or ""
    yield _sse(_chunk(ctx.ids, {"role": "assistant", "content": produced}))
    async for delta in stream:
        produced += delta
        yield _sse(_chunk(ctx.ids, {"content": delta}))
    yield _sse(_chunk(ctx.ids, {}, "stop"))
    if (ctx.body.stream_options or {}).get("include_usage"):
        yield _usage_chunk(ctx.ids.completion_id, ctx.ids.created, ctx.ids.model_name,
                           ctx.flat.text, produced)


async def _stream_events(stream: AsyncIterator[str], ctx: _StreamCtx,
                         first: str | None) -> AsyncIterator[bytes]:
    # ``first`` is the pre-fetched first delta when heartbeats are disabled;
    # when enabled it is None and the first token is awaited here, after the
    # 200 (headers) has already been committed to the client.
    try:
        if first is None:
            first, heartbeats = await _collect_first(stream, ctx.svc)
            for beat in heartbeats:
                yield beat
        if ctx.body.tools:
            async for ev in _stream_tools(stream, ctx, first):
                yield ev
        else:
            async for ev in _stream_plain(stream, ctx, first):
                yield ev
    except Muse2APIError as exc:
        yield _sse(exc.to_body())
    except Exception:
        log.exception("stream crashed")
        yield _sse({"error": {"message": "internal error", "type": "server_error"}})
    finally:
        ctx.cancel.set()
        await stream.aclose()  # type: ignore[attr-defined]  # upstream stream is an async generator
    yield _sse("[DONE]")


async def _streaming(stream: AsyncIterator[str], ctx: _StreamCtx) -> StreamingResponse:
    """Build the streaming SSE response (with or without first-delta pre-fetch)."""
    # With stream_heartbeat_interval set (C4), the 200 goes out immediately and
    # ': keepalive' SSE comments are sent while the first token is pending;
    # upstream errors then surface as SSE error events instead of HTTP codes.
    if ctx.svc.settings.stream_heartbeat_interval > 0:
        return StreamingResponse(_stream_events(stream, ctx, None),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # Default: pull the first delta before committing to a 200 so that
    # account/upstream failures surface as proper HTTP errors instead of a
    # broken event stream.
    try:
        first = await anext(stream)
    except StopAsyncIteration:
        first = ""

    return StreamingResponse(_stream_events(stream, ctx, first),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})
