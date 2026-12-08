"""OpenAI-compatible /v1/chat/completions endpoint."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ...core.media import load_image_ref
from ...core.models import resolve_model
from ...core.prompt import FlatPrompt, flatten_messages, message_turns
from ...core.tools import (
    extract_tool_calls,
    is_refusal,
    sanitize_response_text,
    synthesize_tool_response,
    tool_param_map,
)
from ...drivers.base import ChatRequest, InputImage
from ...errors import InvalidRequest
from ...services.container import Services
from ..deps import conversation_key, get_services, require_api_key
from ..schemas import ChatCompletionRequest
from ._chat_nudge import (
    _available_tool_names,
    _fallback_from_candidates,
    _last_user_query_from_body,
    _try_tool_nudge,
    _user_text_from_message,
)

__all__ = ["_fallback_from_candidates", "chat_completions", "router"]
from ._chat_payloads import _completion_payload, _tool_calls_payload
from ._chat_stream import _CompletionIds, _StreamCtx, _streaming

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"], dependencies=[Depends(require_api_key)])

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


async def _non_streaming(text: str, body: ChatCompletionRequest,
                         flat: FlatPrompt, ids: _CompletionIds,
                         svc: Services | None = None,
                         hint: str | None = None) -> dict[str, Any]:
    """Non-streaming completion, with optional tool-call reconstruction.

    ``text`` is the driver's final reply snapshot (``gateway.chat_complete``),
    not a join of streamed deltas: joining deltas can duplicate or garble text
    when the page rewrites a growing reply.
    """
    user_q = _last_user_query_from_body(body)
    if body.tools:
        tool_names = _available_tool_names(body)
        schemas = tool_param_map(body.tools)
        tool_calls, remaining = extract_tool_calls(text, tool_names, tool_schemas=schemas)
        if not tool_calls and svc is not None:
            tool_calls, remaining, text = await _try_tool_nudge(svc, body, hint, text, user_q)
        elif not tool_calls and user_q:
            tool_calls, remaining = extract_tool_calls(
                text, tool_names, user_query=user_q, tool_schemas=schemas,
            )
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
        # The driver's final reply text itself, not a join of streamed deltas.
        text = await svc.gateway.chat_complete(req)
        return await _non_streaming(text, body, flat, ids, svc=svc, hint=req.conversation_hint)

    return await _streaming(stream, _StreamCtx(svc, body, flat, ids, cancel, req.conversation_hint))

