"""SSE and payload builders for /v1/responses."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from ...core.prompt import FlatPrompt
from ...errors import Muse2APIError
from ...services.container import Services

log = logging.getLogger(__name__)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _sse(payload: dict[str, Any] | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n".encode()


def _message_item(msg_id: str, text: str) -> dict[str, Any]:
    return {"id": msg_id, "type": "message", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "annotations": [], "text": text}]}


def _usage(input_text: str, output_text: str) -> dict[str, Any]:
    i, o = _approx_tokens(input_text), _approx_tokens(output_text)
    return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0}}


def _response_object(ids: _ResponseIds, text: str, input_text: str,
                     *, status: str = "completed") -> dict[str, Any]:
    return {"id": ids.resp_id, "object": "response", "created_at": ids.created,
            "model": ids.model_name, "status": status,
            "output": [_message_item(ids.msg_id, text)] if status == "completed" else [],
            "usage": _usage(input_text, text), "parallel_tool_calls": True,
            "tool_choice": "auto", "tools": []}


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
class _RespStreamCtx:
    """Bundle passed to the Responses-API streaming event builder."""
    svc: Services
    cancel: asyncio.Event
    ids: _ResponseIds
    flat: FlatPrompt


async def _response_events(
    stream: AsyncIterator[str], ctx: _RespStreamCtx, first: str | None = None,
) -> AsyncIterator[bytes]:
    """SSE event stream for a Responses-API request (heartbeat-aware)."""
    ids = ctx.ids
    msg_id = ids.msg_id
    seq = 0
    try:
        if first is None:
            first, heartbeats = await _collect_first(stream, ctx.svc)
            for beat in heartbeats:
                yield beat
        yield _sse({"type": "response.created", "sequence_number": seq,
                    "response": _response_object(ids, "", ctx.flat.text,
                                                 status="in_progress")})
        seq += 1
        yield _sse({"type": "response.in_progress", "sequence_number": seq,
                    "response": _response_object(ids, "", ctx.flat.text,
                                                 status="in_progress")})
        seq += 1
        yield _sse({"type": "response.output_item.added", "sequence_number": seq,
                    "output_index": 0,
                    "item": {"id": msg_id, "type": "message", "status": "in_progress",
                             "role": "assistant", "content": []}})
        seq += 1
        yield _sse({"type": "response.content_part.added", "sequence_number": seq,
                    "item_id": msg_id, "output_index": 0, "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}})
        seq += 1
        produced = first or ""

        def delta_event(delta: str) -> dict[str, Any]:
            return {"type": "response.output_text.delta", "sequence_number": seq,
                    "item_id": msg_id, "output_index": 0, "content_index": 0,
                    "delta": delta, "logprobs": []}

        if produced:
            yield _sse(delta_event(produced))
            seq += 1
        async for delta in stream:
            produced += delta
            yield _sse(delta_event(delta))
            seq += 1
        yield _sse({"type": "response.output_item.done", "sequence_number": seq,
                    "output_index": 0, "item": _message_item(msg_id, produced)})
        seq += 1
        yield _sse({"type": "response.completed", "sequence_number": seq,
                    "response": _response_object(ids, produced, ctx.flat.text)})
    except Muse2APIError as exc:
        yield _sse(exc.to_body())
    except Exception:
        log.exception("responses stream crashed")
        yield _sse({"error": {"message": "internal error", "type": "server_error"}})
    finally:
        ctx.cancel.set()
        await stream.aclose()  # type: ignore[attr-defined]  # upstream stream is an async generator


@dataclass(frozen=True)
class _ResponseIds:
    resp_id: str
    msg_id: str
    created: int
    model_name: str

