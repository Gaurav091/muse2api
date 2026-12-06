"""Payload and SSE chunk builders for /v1/chat/completions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

_CHUNK_OBJECT = "chat.completion.chunk"

@dataclass(frozen=True)
class _CompletionIds:
    """Identifiers shared by every completion response built in this module."""
    completion_id: str
    created: int
    model_name: str




def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _sse(payload: dict[str, Any] | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n".encode()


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


