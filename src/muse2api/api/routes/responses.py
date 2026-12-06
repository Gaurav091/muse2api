"""OpenAI-compatible /v1/responses endpoint."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from ...core.media import load_image_ref
from ...core.models import resolve_model
from ...core.prompt import FlatPrompt, flatten_messages, message_turns
from ...drivers.base import ChatRequest, InputImage
from ...errors import InvalidRequest
from ...services.container import Services
from ..deps import conversation_key, get_services, require_api_key
from ._responses_stream import (
    _response_events,
    _response_object,
    _ResponseIds,
    _RespStreamCtx,
)

_TOOL_ITEMS = {"function_call", "function_call_output", "reasoning", "computer_call", "file_search_call", "web_search_call"}

router = APIRouter(tags=["responses"], dependencies=[Depends(require_api_key)])

class ResponseRequest(BaseModel):
    model: str | None = None
    input: Any = None
    instructions: str | None = None
    stream: bool = False
    user: str | None = None
    max_output_tokens: int | None = None

    model_config = ConfigDict(extra="allow")


def _input_item_to_message(item: Any) -> dict[str, Any]:
    """Convert one Responses ``input`` list item to a chat-style message."""
    if not isinstance(item, dict):
        message = "input items must be objects"
        raise InvalidRequest(message)
    d = cast(dict[str, Any], item)
    itype = d.get("type")
    if itype in _TOOL_ITEMS:
        message = (
            f"input item type '{itype}' is not supported: "
            "muse.ai has no function calling"
        )
        raise InvalidRequest(message)
    if "role" in d or itype in ("message", None):
        return {"role": d.get("role", "user"),
                "content": d.get("content")}
    message = f"unsupported input item type '{itype}'"
    raise InvalidRequest(message)


def _to_messages(body: ResponseRequest) -> list[dict[str, Any]]:
    """Convert Responses ``input`` / ``instructions`` to chat-style messages."""
    messages: list[dict[str, Any]] = []
    if body.instructions:
        messages.append({"role": "system", "content": body.instructions})
    inp = body.input
    if isinstance(inp, str):
        if inp.strip():
            messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        items = cast(list[Any], inp)
        messages.extend(_input_item_to_message(item) for item in items)
    elif inp is not None:
        message = "input must be a string or a list of items"
        raise InvalidRequest(message)
    return messages


async def _build_response_chat(
    body: ResponseRequest, request: Request, svc: Services, flat: FlatPrompt,
) -> tuple[ChatRequest, asyncio.Event]:
    """Assemble the upstream ChatRequest plus a cancellation event."""
    images = [InputImage(*(await load_image_ref(ref))) for ref in flat.images]
    cancel = asyncio.Event()
    req = ChatRequest(
        prompt=flat.text,
        model=resolve_model(body.model, "chat").id,
        images=images,
        timeout=svc.settings.chat_timeout,
        first_token_timeout=svc.settings.first_token_timeout,
        conversation_hint=conversation_key(request, body.user),
        turns=message_turns(_to_messages(body)),
        cancel=cancel,
    )
    return req, cancel


async def _non_streaming_response(
    stream: AsyncIterator[str], ids: _ResponseIds, flat: FlatPrompt,
) -> dict[str, Any]:
    text = "".join([d async for d in stream])
    return _response_object(ids, text, flat.text)


@router.post("/v1/responses", response_model=None)
async def create_response(body: ResponseRequest, request: Request,
                          svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any] | StreamingResponse:
    request.state.model = body.model  # logged even if it does not resolve
    spec = resolve_model(body.model, "chat")
    request.state.model = body.model or spec.id
    flat = flatten_messages(_to_messages(body))
    if not flat.text and not flat.images:
        message = "input contains no text or images"
        raise InvalidRequest(message)

    req, cancel = await _build_response_chat(body, request, svc, flat)
    stream = svc.gateway.chat_stream(req)
    ids = _ResponseIds(
        resp_id="resp_" + uuid.uuid4().hex[:24],
        msg_id="msg_" + uuid.uuid4().hex[:24],
        created=int(time.time()),
        model_name=body.model or spec.id,
    )

    if not body.stream:
        return await _non_streaming_response(stream, ids, flat)

    ctx = _RespStreamCtx(svc, cancel, ids, flat)

    def streaming(first: str | None) -> StreamingResponse:
        return StreamingResponse(
            _response_events(stream, ctx, first),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # With stream_heartbeat_interval set (C4), the 200 goes out immediately;
    # upstream errors then surface as SSE error events instead of HTTP codes.
    if svc.settings.stream_heartbeat_interval > 0:
        return streaming(None)

    # Default: pull the first delta before committing to a 200 so that
    # account/upstream failures surface as proper HTTP errors instead of a
    # broken event stream.
    try:
        first = await anext(stream)
    except StopAsyncIteration:
        first = ""

    return streaming(first)

