from __future__ import annotations

import base64
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.test_api import _capture_image_requests


def _capture_chat_requests(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    gateway = getattr(client.app, "state").services.gateway
    original_stream, original_complete = gateway.chat_stream, gateway.chat_complete
    seen = []

    async def spy_stream(req):
        seen.append(req)
        async for d in original_stream(req):
            yield d

    async def spy_complete(req):
        seen.append(req)
        return await original_complete(req)

    monkeypatch.setattr(gateway, "chat_stream", spy_stream)
    monkeypatch.setattr(gateway, "chat_complete", spy_complete)
    return seen


def test_conversation_key_is_scoped_by_api_key(client: TestClient, auth: dict[str, str], admin: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _capture_chat_requests(client, monkeypatch)
    other = client.post("/admin/keys", headers=admin, json={"name": "other"}).json()
    body = {"model": "muse-chat", "user": "alice", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", headers=auth, json=body).status_code == 200
    assert client.post("/v1/chat/completions", json=body,
                       headers={"Authorization": f"Bearer {other['api_key']}"}).status_code == 200
    assert client.post("/v1/responses", headers=auth,
                       json={"model": "muse-chat", "user": "alice", "input": "hi"}).status_code == 200
    anon = {"model": "muse-chat", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", headers=auth, json=anon).status_code == 200
    hints = [r.conversation_hint for r in seen]
    assert hints == ["legacy:alice", f"{other['key']['id']}:alice", "legacy:alice", None]


def test_responses_non_stream_string_input(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/responses", headers=auth, json={"input": "hello"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["id"].startswith("resp_")
    out = body["output"][0]
    assert out["type"] == "message" and out["role"] == "assistant"
    assert "hello" in out["content"][0]["text"]
    assert body["usage"]["total_tokens"] > 0


def test_responses_items_and_instructions(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _capture_chat_requests(client, monkeypatch)
    r = client.post("/v1/responses", headers=auth, json={
        "instructions": "be terse",
        "input": [{"role": "user", "content": "what time"},
                  {"type": "message", "role": "assistant", "content": "noon"},
                  {"role": "user", "content": "and date"}]})
    assert r.status_code == 200
    # instructions folded into the leading system-instructions block, turns preserved.
    assert "<system_instructions>\nbe terse\n</system_instructions>" in seen[0].prompt
    assert seen[0].turns[0] == ("system", "be terse")


def _responses_events(r: Any) -> list[dict[str, Any]]:
    return [json.loads(ln[6:]) for ln in r.iter_lines() if ln.startswith("data: ")]


def _event_types(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


def _delta_text(events: list[dict[str, Any]]) -> str:
    return "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")


def _sequence_numbers(events: list[dict[str, Any]]) -> list[int]:
    return [e["sequence_number"] for e in events]


def _is_continuous(seqs: list[int]) -> bool:
    return seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


def test_responses_stream(client: TestClient, auth: dict[str, str]):
    with client.stream("POST", "/v1/responses", headers=auth, json={
        "input": "stream me", "stream": True,
    }) as r:
        assert r.status_code == 200
        events = _responses_events(r)
    types = _event_types(events)
    assert types[:4] == ["response.created", "response.in_progress",
                        "response.output_item.added", "response.content_part.added"]
    assert set(types[4:-2]) == {"response.output_text.delta"}
    assert types[-2:] == ["response.output_item.done", "response.completed"]
    first, last = events[0], events[-1]
    assert (first["response"]["status"], first["response"]["output"]) == ("in_progress", [])
    final = last["response"]
    text = _delta_text(events)
    assert (final["status"], final["output"][0]["content"][0]["text"]) == ("completed", text)
    assert "stream me" in text
    assert _is_continuous(_sequence_numbers(events))


def test_responses_rejects_bad_input(client: TestClient, auth: dict[str, str]):
    empty = client.post("/v1/responses", headers=auth, json={"input": "  "})
    assert empty.status_code == 400
    tools = client.post("/v1/responses", headers=auth, json={
        "input": [{"type": "function_call", "name": "get_weather",
                   "arguments": "{}"}]})
    assert tools.status_code == 400
    assert "function calling" in tools.json()["error"]["message"]


_PNG_DATA_URL = "data:image/png;base64," + base64.b64encode(b"\x89PNG-ref").decode()


def test_image_generation_with_reference(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _capture_image_requests(client, monkeypatch)
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "same fox, wearing a scarf", "image": _PNG_DATA_URL})
    assert r.status_code == 200
    refs = seen[0].reference_images
    assert [(i.data, i.mime) for i in refs] == [(b"\x89PNG-ref", "image/png")]


def test_image_generation_reference_list_limit(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "x", "image": [_PNG_DATA_URL] * 5})
    assert r.status_code == 400


def test_image_edits_multipart(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _capture_image_requests(client, monkeypatch)
    r = client.post("/v1/images/edits", headers=auth,
                    data={"prompt": "put them in a cafe", "n": "1", "response_format": "b64_json"},
                    files=[("image[]", ("a.png", b"img-a", "image/png")),
                           ("image[]", ("b.jpg", b"img-b", "application/octet-stream"))])
    assert r.status_code == 200
    assert r.json()["data"][0]["b64_json"]
    req = seen[0]
    assert req.prompt == "put them in a cafe"
    # A generic upload type falls back to the filename's type.
    assert [(i.data, i.mime) for i in req.reference_images] == [
        (b"img-a", "image/png"), (b"img-b", "image/jpeg")]


def test_image_edits_rejects_bad_input(client: TestClient, auth: dict[str, str]):
    png = ("image", ("a.png", b"img", "image/png"))
    no_image = client.post("/v1/images/edits", headers=auth, data={"prompt": "x"})
    assert no_image.status_code == 400
    mask = client.post("/v1/images/edits", headers=auth, data={"prompt": "x"},
                       files=[png, ("mask", ("m.png", b"mask", "image/png"))])
    assert mask.status_code == 400
    bad_n = client.post("/v1/images/edits", headers=auth, data={"prompt": "x", "n": "9"},
                        files=[png])
    assert bad_n.status_code == 400


def test_admin_account_quota(client: TestClient, admin: dict[str, str]):
    r = client.post("/admin/accounts", headers=admin,
                    json={"label": "q1", "cookies": {"hatch_sess": "secretvalue123"}})
    acc_id = r.json()["account"]["id"]

    q = client.get(f"/admin/accounts/{acc_id}/quota", headers=admin)
    assert q.status_code == 200
    body = q.json()
    assert body["account_id"] == acc_id
    assert body["quota"]["plan"] == "free"
    assert body["quota"]["messages_remaining"] == 100
    assert "checked_at" in body["quota"]

    # The snapshot is persisted in meta and visible in the account list view.
    listed = client.get("/admin/accounts", headers=admin).json()["data"][0]
    assert listed["meta"]["quota"]["plan"] == "free"


def test_admin_accounts_crud(client: TestClient, auth: dict[str, str], admin: dict[str, str]):
    assert client.get("/admin/accounts", headers=auth).status_code == 401

    r = client.post("/admin/accounts", headers=admin,
                    json={"label": "a1", "cookies": {"hatch_sess": "secretvalue123"}})
    assert r.status_code == 200
    acc = r.json()["account"]
    assert acc["cookies"]["hatch_sess"] != "secretvalue123"
    assert r.json()["missing_cookies"] == ["hatch_native_auth_device"]

    patched = client.patch(f"/admin/accounts/{acc['id']}", headers=admin, json={"enabled": False})
    assert patched.json()["account"]["enabled"] is False

    assert len(client.get("/admin/accounts", headers=admin).json()["data"]) == 1
    renewed = client.post(f"/admin/accounts/{acc['id']}/renew", headers=admin).json()
    deleted = client.delete(f"/admin/accounts/{acc['id']}", headers=admin)
    total = client.get("/admin/status", headers=admin).json()["accounts"]["total"]
    assert (renewed["ok"], deleted.status_code, total) == (True, 200, 0)
