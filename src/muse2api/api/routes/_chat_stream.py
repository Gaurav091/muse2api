"""Streaming SSE and payload helpers for chat completions."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi.responses import StreamingResponse

from ...core.prompt import FlatPrompt
from ...core.tools import (
    extract_tool_calls,
    is_refusal,
    sanitize_response_text,
    synthesize_tool_response,
    tool_param_map,
)
from ...errors import Muse2APIError
from ...services.container import Services
from ..schemas import ChatCompletionRequest
from ._chat_nudge import _available_tool_names, _last_user_query_from_body, _try_tool_nudge
from ._chat_payloads import (
    _CompletionIds,
    _sse,
    _tool_calls_chunk,
    _tool_calls_finish,
    _usage_chunk,
)

log = logging.getLogger(__name__)
_CHUNK_OBJECT = "chat.completion.chunk"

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
    tool_calls, remaining = extract_tool_calls(
        produced, _available_tool_names(ctx.body), tool_schemas=tool_param_map(ctx.body.tools),
    )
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

