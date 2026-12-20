"""DRAFT: Responses-API tool support helpers for muse2api.

Target: new module src/muse2api/api/routes/_responses_tools.py, wired into
src/muse2api/api/routes/responses.py and _responses_stream.py.

Reuses the chat route's prompt-emulated tool pipeline:
  core.tools.extract_tool_calls / tool_param_map / sanitize_response_text
  api.routes._chat_nudge._try_tool_nudge (optional second pass)

Wire format basis: PLAN.md Sources (Meta tool-calling docs, Responses
schemas, muse-shim namespace flattening). Items marked ASSUMED need a
live capture from Muse Code 1.4.20.
"""

import json
import uuid
from typing import Any

# Encoded flat name separator. Namespace and child names may contain dots
# (inner name up to one dot) but not "__" in practice. ASSUMED; the decode
# map below is authoritative, encoding only needs uniqueness per request.
SEP = "__"

# Prompt-size control: Muse Code sends large namespace tool schemas;
# flattening them verbatim into the web prompt makes every turn slow.
# Strip nested descriptions/examples and cap tool descriptions.
_DESC_CAP = 240


def _compress_schema(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            k: _compress_schema(v)
            for k, v in node.items()
            if k not in ("description", "examples", "example", "title", "default")
        }
    if isinstance(node, list):
        return [_compress_schema(v) for v in node]
    return node


def _add_flattened_tool(
    namespace: str | None,
    tool: dict[str, Any],
    chat_tools: list[dict[str, Any]],
    decode: dict[str, tuple[str | None, str]],
) -> None:
    name = tool.get("name")
    if not name:
        return
    encoded = f"{namespace}{SEP}{name}" if namespace else name
    if encoded in decode:
        raise ValueError(f"duplicate tool name after flattening: {encoded}")
    decode[encoded] = (namespace, name)
    if tool.get("type") == "custom":
        # ASSUMED: freeform custom tool emulated as one string arg.
        parameters = {
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
        }
    else:
        parameters = _compress_schema(
            tool.get("parameters") or {"type": "object", "properties": {}}
        )
    chat_tools.append(
        {
            "type": "function",
            "function": {
                "name": encoded,
                "description": (tool.get("description", "") or "")[:_DESC_CAP],
                "parameters": parameters,
            },
        }
    )


def _process_tool(
    tool: dict[str, Any],
    chat_tools: list[dict[str, Any]],
    decode: dict[str, tuple[str | None, str]],
) -> None:
    """Process one top-level tool entry into chat_tools + decode map."""
    if not isinstance(tool, dict):
        return
    ttype = tool.get("type")
    if ttype == "namespace":
        for child in tool.get("tools") or []:
            if isinstance(child, dict) and child.get("type") in (
                "function",
                "custom",
            ):
                _add_flattened_tool(tool.get("name"), child, chat_tools, decode)
    elif ttype in ("function", "custom"):
        _add_flattened_tool(None, tool, chat_tools, decode)


def flatten_responses_tools(
    tools: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[str | None, str]]]:
    """Responses tools -> chat-style tools + decode map.

    Returns (chat_tools, decode) where chat_tools entries are
    {"type":"function","function":{name,description,parameters}} as
    flatten_messages(tools=...) and tool_param_map() expect, and
    decode[encoded_name] = (namespace_or_None, child_name).
    Non-function built-ins (web_search, tool_search, computer...) are
    dropped: the web upstream cannot execute them as client tools.
    """
    chat_tools: list[dict[str, Any]] = []
    decode: dict[str, tuple[str | None, str]] = {}

    for tool in tools or []:
        _process_tool(tool, chat_tools, decode)
    return chat_tools, decode


def input_item_to_message(
    item: dict[str, Any],
) -> dict[str, Any] | None:
    """Convert one Responses input item to a chat-style message.

    Returns None for items with no prompt value (reasoning replay).
    ASSUMED: flatten_messages/message_turns handle assistant tool_calls
    and role="tool" messages as the chat route produces them; verify
    against core/prompt.py before applying.
    """
    itype = item.get("type")
    if itype in ("function_call", "custom_tool_call"):
        namespace, name = item.get("namespace"), item.get("name", "")
        encoded = f"{namespace}{SEP}{name}" if namespace else name
        arguments = item.get("arguments")
        if arguments is None:  # custom_tool_call freeform input
            arguments = json.dumps({"input": item.get("input", "")})
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": item.get("call_id", ""),
                    "type": "function",
                    "function": {"name": encoded, "arguments": arguments},
                }
            ],
        }
    if itype in ("function_call_output", "custom_tool_call_output"):
        output = item.get("output", "")
        if isinstance(output, list):  # content parts -> join text parts
            output = "\n".join(
                str(part.get("text", "")) for part in output if isinstance(part, dict)
            )
        return {
            "role": "tool",
            "tool_call_id": item.get("call_id", ""),
            "content": str(output),
        }
    if itype == "reasoning":
        return None  # web upstream has no reasoning replay
    if "role" in item or itype in ("message", None):
        return {"role": item.get("role", "user"), "content": item.get("content")}
    return None  # unknown item type: ignore rather than 400 (ASSUMED safe)


def normalize_tool_calls(
    raw_calls: list[Any], decode: dict[str, tuple[str | None, str]]
) -> list[dict[str, Any]]:
    """extract_tool_calls() output -> Responses function_call items.

    ASSUMED raw shape: dicts like {"name":..., "arguments": dict|str}
    or chat-style {"id":..., "function":{name,arguments}}. Adapt after
    reading core/tools.py extract_tool_calls return type.
    """
    items: list[dict[str, Any]] = []
    for raw in raw_calls:
        if isinstance(raw, dict) and "function" in raw:
            name = raw["function"].get("name", "")
            arguments = raw["function"].get("arguments", {})
            call_id = raw.get("id")
        elif isinstance(raw, dict):
            name = raw.get("name", "")
            arguments = raw.get("arguments", raw.get("args", {}))
            call_id = raw.get("call_id") or raw.get("id")
        else:  # object with attributes
            name = getattr(raw, "name", "")
            arguments = getattr(raw, "arguments", {})
            call_id = getattr(raw, "call_id", None) or getattr(raw, "id", None)
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        namespace, child = decode.get(name, (None, name))
        item: dict[str, Any] = {
            "type": "function_call",
            "id": "fc_" + uuid.uuid4().hex[:24],
            "call_id": call_id or ("call_" + uuid.uuid4().hex[:24]),
            "name": child,
            "arguments": arguments,
            "status": "completed",
        }
        if namespace:
            item["namespace"] = namespace
        items.append(item)
    return items


def sse_events_for_result(
    response_id: str,
    model: str,
    text: str,
    tool_items: list[dict[str, Any]],
    seq_offset: int = 0,
    skip_created: bool = False,
) -> list[str]:
    """Full SSE sequence for a buffered result (tools present or not).

    Every event carries monotonic sequence_number (required by Muse
    Code; verified by pproxy experiment). event: lines included.
    """
    events: list[dict[str, Any]] = []
    output: list[dict[str, Any]] = []
    seq = seq_offset

    def frame(status: str, out: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "id": response_id,
            "object": "response",
            "model": model,
            "status": status,
            "output": out,
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }

    def emit(event: dict[str, Any]) -> None:
        nonlocal seq
        seq += 1
        event["sequence_number"] = seq
        events.append(event)

    if not skip_created:
        emit({"type": "response.created", "response": frame("in_progress", [])})

    index = 0
    if text:
        msg = {
            "type": "message",
            "id": "msg_" + uuid.uuid4().hex[:24],
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        emit({"type": "response.output_item.added", "output_index": index, "item": msg})
        emit(
            {
                "type": "response.output_text.delta",
                "output_index": index,
                "item_id": msg["id"],
                "content_index": 0,
                "delta": text,
            }
        )
        emit(
            {
                "type": "response.output_text.done",
                "output_index": index,
                "item_id": msg["id"],
                "content_index": 0,
                "text": text,
            }
        )
        emit({"type": "response.output_item.done", "output_index": index, "item": msg})
        output.append(msg)
        index += 1

    for item in tool_items:
        emit({"type": "response.output_item.added", "output_index": index, "item": item})
        emit(
            {
                "type": "response.function_call_arguments.delta",
                "output_index": index,
                "item_id": item["id"],
                "delta": item["arguments"],
            }
        )
        done: dict[str, Any] = {
            "type": "response.function_call_arguments.done",
            "output_index": index,
            "item_id": item["id"],
            "name": item["name"],
            "arguments": item["arguments"],
        }
        if item.get("namespace"):
            done["namespace"] = item["namespace"]
        emit(done)
        emit({"type": "response.output_item.done", "output_index": index, "item": item})
        output.append(item)
        index += 1

    emit({"type": "response.completed", "response": frame("completed", output)})
    return [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events]


# --- Wiring sketch for responses.py (adapt names to actual code) ---
#
# class ResponseRequest(BaseModel):
#     model: str | None = None
#     input: Any = None
#     instructions: str | None = None
#     stream: bool = False
#     tools: list[dict[str, Any]] | None = None
#     tool_choice: Any = None            # accepted, emulation ignores
#     parallel_tool_calls: bool | None = None
#     reasoning: dict[str, Any] | None = None  # xhigh/ultra: ignore (web)
#     previous_response_id: str | None = None  # stateless: ignore
#     store: bool | None = None
#     ... existing fields, extra="allow" kept
#
# In create_response():
#     chat_tools, decode = flatten_responses_tools(body.tools)
#     messages = [m for item in input_items
#                 if (m := input_item_to_message(item, decode))]
#     flat = flatten_messages(messages, tools=chat_tools or None)
#     text = await svc.gateway.chat_complete(req)   # buffer when tools
#     tool_items = []
#     if chat_tools:
#         calls, remaining = extract_tool_calls(
#             text, [t["function"]["name"] for t in chat_tools],
#             tool_schemas=tool_param_map(chat_tools))
#         if not calls:  # optional nudge pass, as chat route does
#             calls, remaining, text = await _try_tool_nudge(...)
#         tool_items = normalize_tool_calls(calls, decode)
#         text = sanitize_response_text(remaining or "")
#     if body.stream:
#         return StreamingResponse(
#             iter(sse_events_for_result(resp_id, model, text, tool_items)),
#             media_type="text/event-stream")
#     return response object with output = [message?] + tool_items
#
# NOTE: buffering kills token streaming for tool turns; acceptable v1.
# Text-only turns may keep existing _responses_stream path once its
# sequence_number handling is verified.
