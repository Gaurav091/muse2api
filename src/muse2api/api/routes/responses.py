"""OpenAI-compatible /v1/responses endpoint.

Muse Code support: accepts reasoning / function_call /
function_call_output input items (reasoning replay is dropped, tool
items become chat messages), flattens namespace tools, and emits
function_call output items via the chat route's prompt-emulated tool
pipeline. Tool turns are buffered; SSE events carry sequence_number.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Annotated, Any, AsyncGenerator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from ...core.media import load_image_ref
from ...core.models import resolve_model
from ...core.prompt import FlatPrompt, flatten_messages, message_turns
from ...core.tools import (
    extract_tool_calls,
    sanitize_response_text,
    tool_param_map,
)
from ...drivers.base import ChatRequest, InputImage
from ...errors import InvalidRequest
from ...services.container import Services
from ..deps import conversation_key, get_services, require_api_key
from ._responses_stream import _response_events, _response_object, _ResponseIds, _RespStreamCtx
from ._responses_tools import (
    flatten_responses_tools,
    input_item_to_message,
    normalize_tool_calls,
    sse_events_for_result,
)

router = APIRouter(tags=["responses"], dependencies=[Depends(require_api_key)])


class ResponseRequest(BaseModel):
    model: str | None = None
    input: Any = None
    instructions: str | None = None
    stream: bool = False
    user: str | None = None
    max_output_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    reasoning: dict[str, Any] | None = None
    previous_response_id: str | None = None
    store: bool | None = None

    model_config = ConfigDict(extra="allow")


def _to_messages(
    body: ResponseRequest,
) -> list[dict[str, Any]]:
    """Convert Responses ``input`` / ``instructions`` to chat-style messages."""
    messages: list[dict[str, Any]] = []
    if body.instructions:
        messages.append({"role": "system", "content": body.instructions})
    inp = body.input
    if isinstance(inp, str):
        if inp.strip():
            messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if not isinstance(item, dict):
                message = "input items must be objects"
                raise InvalidRequest(message)
            converted = input_item_to_message(item)
            if converted is not None:
                messages.append(converted)
    elif inp is not None:
        message = "input must be a string or a list of items"
        raise InvalidRequest(message)
    return messages


async def _build_response_chat(
    body: ResponseRequest,
    request: Request,
    svc: Services,
    flat: FlatPrompt,
    messages: list[dict[str, Any]],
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
        turns=message_turns(messages),
        cancel=cancel,
    )
    return req, cancel


def _response_frame(
    ids: _ResponseIds, text: str, tool_items: list[dict[str, Any]]
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if text:
        output.append(
            {
                "type": "message",
                "id": ids.msg_id,
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    output.extend(tool_items)
    return {
        "id": ids.resp_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": ids.model_name,
        "output": output,
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }


@router.post("/v1/responses", response_model=None)
async def create_response(
    body: ResponseRequest,
    request: Request,
    svc: Annotated[Services, Depends(get_services)],
) -> dict[str, Any] | StreamingResponse:
    request.state.model = body.model  # logged even if it does not resolve
    spec = resolve_model(body.model, "chat")
    request.state.model = body.model or spec.id
    chat_tools, decode = flatten_responses_tools(body.tools)
    messages = _to_messages(body)
    flat = flatten_messages(messages, tools=chat_tools or None)
    if not flat.text and not flat.images:
        message = "input contains no text or images"
        raise InvalidRequest(message)

    req, cancel = await _build_response_chat(body, request, svc, flat, messages)
    ids = _ResponseIds(
        resp_id="resp_" + uuid.uuid4().hex[:24],
        msg_id="msg_" + uuid.uuid4().hex[:24],
        created=int(time.time()),
        model_name=body.model or spec.id,
    )

    if chat_tools:
        return await _handle_tool_turn(body, ids, chat_tools, decode, req, svc)

    if not body.stream:
        # The driver's final reply text itself, not a join of streamed deltas.
        text = await svc.gateway.chat_complete(req)
        return _response_object(ids, text, flat.text)

    stream = svc.gateway.chat_stream(req)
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


async def _run_tool_turn(
    svc: Services, req: ChatRequest, chat_tools: list[dict[str, Any]], decode: dict[str, tuple[str | None, str]]
) -> tuple[str, list[dict[str, Any]]]:
    """Buffer chat, extract tool calls, return (clean_text, tool_items)."""
    text = await svc.gateway.chat_complete(req)
    tool_names = [t["function"]["name"] for t in chat_tools]
    calls, remaining = extract_tool_calls(
        text, tool_names, tool_schemas=tool_param_map(chat_tools)
    )
    tool_items = normalize_tool_calls(calls or [], decode)
    clean = sanitize_response_text(remaining or "") if tool_items else text
    return clean, tool_items


async def _tool_event_stream(
    ids: _ResponseIds, model_name: str, run_turn
) -> AsyncGenerator[str, None]:
    """SSE event stream for a buffered tool turn."""
    created = {
        "type": "response.created",
        "sequence_number": 1,
        "response": {
            "id": ids.resp_id,
            "object": "response",
            "model": model_name,
            "status": "in_progress",
            "output": [],
        },
    }
    yield f"event: response.created\ndata: {json.dumps(created)}\n\n"
    task = asyncio.create_task(run_turn())
    while not task.done():
        done, _ = await asyncio.wait({task}, timeout=10)
        if not done:
            yield ": heartbeat\n\n"
    try:
        clean_text, tool_items = task.result()
    except Exception as exc:  # noqa: BLE001 - surface as SSE error
        failed = {
            "type": "response.failed",
            "sequence_number": 2,
            "response": {
                "id": ids.resp_id,
                "object": "response",
                "model": model_name,
                "status": "failed",
                "output": [],
                "error": {
                    "code": type(exc).__name__,
                    "message": str(exc),
                },
            },
        }
        yield f"event: response.failed\ndata: {json.dumps(failed)}\n\n"
        return
    for event in sse_events_for_result(
        ids.resp_id,
        model_name,
        clean_text,
        tool_items,
        seq_offset=1,
        skip_created=True,
    ):
        yield event


async def _handle_tool_turn(
    body: ResponseRequest,
    ids: _ResponseIds,
    chat_tools: list[dict[str, Any]],
    decode: dict[str, tuple[str | None, str]],
    req: ChatRequest,
    svc: Services,
) -> dict[str, Any] | StreamingResponse:
    """Handle tool-enabled turn: buffer chat, extract calls, emit result SSE or frame."""
    if body.stream:
        async def run_turn():
            return await _run_tool_turn(svc, req, chat_tools, decode)

        return StreamingResponse(
            _tool_event_stream(ids, ids.model_name, run_turn),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    clean_text, tool_items = await _run_tool_turn(svc, req, chat_tools, decode)
    return _response_frame(ids, clean_text, tool_items)
