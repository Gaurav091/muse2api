from __future__ import annotations

import base64
import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient


def test_health(client: TestClient):
    assert client.get("/healthz").json()["ok"] is True
    assert client.get("/readyz").json()["ready"] is True


def test_auth_required(client: TestClient):
    r = client.get("/v1/models")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


def test_models(client: TestClient, auth: dict[str, str]):
    ids = {m["id"] for m in client.get("/v1/models", headers=auth).json()["data"]}
    assert {"muse-chat", "muse-image", "muse-video", "gpt-4o"} <= ids


def test_chat_non_stream(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/chat/completions", headers=auth, json={
        "model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "gpt-4o"
    assert "hello" in body["choices"][0]["message"]["content"]


def _sse_lines(r: Any) -> list[str]:
    return [ln[6:] for ln in r.iter_lines() if ln.startswith("data: ")]


def _chat_chunks(lines: list[str]) -> list[dict[str, Any]]:
    return [json.loads(x) for x in lines[:-1]]


def _chunk_text(chunks: list[dict[str, Any]]) -> str:
    return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])


def test_chat_stream(client: TestClient, auth: dict[str, str]):
    with client.stream("POST", "/v1/chat/completions", headers=auth, json={
        "messages": [{"role": "user", "content": "stream me"}], "stream": True,
        "stream_options": {"include_usage": True},
    }) as r:
        assert r.status_code == 200
        lines = _sse_lines(r)
    assert lines[-1] == "[DONE]"
    chunks = _chat_chunks(lines)
    assert "stream me" in _chunk_text(chunks)
    assert chunks[-1]["usage"]["total_tokens"] > 0


def test_chat_wrong_model_kind(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/chat/completions", headers=auth, json={
        "model": "muse-video", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400


def test_image_url_and_media(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a cat", "n": 2, "size": "1:1"})
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data) == 2
    path = data[0]["url"].split("testserver", 1)[1]
    media = client.get(path)
    assert media.status_code == 200
    assert media.headers["content-type"] == "image/png"


def test_image_b64(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a dog", "response_format": "b64_json"})
    assert r.json()["data"][0]["b64_json"]


def _fake_matting(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    seen: list[bytes] = []

    async def fake_remove(data: bytes) -> bytes:
        seen.append(data)
        return b"cutout-png"

    monkeypatch.setattr(getattr(client.app, "state").services.matting, "remove", fake_remove)
    return seen


def test_image_transparent_background(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _fake_matting(client, monkeypatch)
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a fox", "n": 2, "background": "transparent",
                          "response_format": "b64_json"})
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(seen) == 2
    assert all(base64.b64decode(d["b64_json"]) == b"cutout-png" for d in data)
    # The upstream prompt asks for an easy-to-cut background, never "transparent".
    assert "plain" in data[0]["revised_prompt"]
    assert "transparent" not in data[0]["revised_prompt"]


def test_image_transparent_saved_as_png(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    _fake_matting(client, monkeypatch)
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a fox", "background": "transparent"})
    assert r.json()["data"][0]["url"].endswith(".png")


def test_image_opaque_background_skips_matting(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _fake_matting(client, monkeypatch)
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a fox", "background": "opaque"})
    assert r.status_code == 200
    assert seen == []
    assert r.json()["data"][0]["revised_prompt"] == "a fox"


def _capture_image_requests(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    seen = []
    gateway = getattr(client.app, "state").services.gateway
    original = gateway.generate_image

    async def spy(req):
        seen.append(req)
        return await original(req)

    monkeypatch.setattr(gateway, "generate_image", spy)
    return seen


def test_image_reference_images(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _capture_image_requests(client, monkeypatch)
    png = base64.b64encode(b"\x89PNG fake").decode()
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a model wearing this hoodie",
                          "image": [f"data:image/png;base64,{png}", f"data:image/jpeg;base64,{png}"]})
    assert r.status_code == 200
    refs = seen[0].reference_images
    assert [i.mime for i in refs] == ["image/png", "image/jpeg"]
    assert refs[0].data == b"\x89PNG fake"


def test_image_single_reference_string(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    seen = _capture_image_requests(client, monkeypatch)
    png = base64.b64encode(b"x").decode()
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "p", "image": f"data:image/png;base64,{png}"})
    assert r.status_code == 200
    assert len(seen[0].reference_images) == 1


def test_image_too_many_references(client: TestClient, auth: dict[str, str]):
    png = "data:image/png;base64," + base64.b64encode(b"x").decode()
    r = client.post("/v1/images/generations", headers=auth, json={"prompt": "p", "image": [png] * 5})
    assert r.status_code == 400


def test_image_invalid_background(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a fox", "background": "glass"})
    assert r.status_code == 400


def test_image_async_task(client: TestClient, auth: dict[str, str]):
    import time
    png = "data:image/png;base64," + base64.b64encode(b"x").decode()
    r = client.post("/v1/images/generations", headers=auth,
                    json={"prompt": "a fox", "image": png, "async": True, "response_format": "b64_json"})
    assert r.status_code == 200
    task = r.json()
    assert task["object"] == "image.task" and task["id"].startswith("task_")
    for _ in range(50):
        view = client.get(f"/v1/images/generations/{task['id']}", headers=auth).json()
        if view["status"] == "succeeded":
            break
        time.sleep(0.02)
    assert view["status"] == "succeeded"  # type: ignore[possibly-unbound]
    url = view["result"]["data"][0]["url"]  # async results are always stored as media URLs  # type: ignore[possibly-unbound]
    media = client.get(url.split("http://testserver", 1)[-1], headers=auth)
    assert media.status_code == 200 and media.headers["content-type"] == "image/png"


def test_image_task_not_found(client: TestClient, auth: dict[str, str]):
    assert client.get("/v1/images/generations/task_nope", headers=auth).status_code == 404


def test_video_task(client: TestClient, auth: dict[str, str]):
    r = client.post("/v1/videos", headers=auth, json={"prompt": "waves", "duration": 5})
    task_id = r.json()["id"]
    for _ in range(50):
        task = client.get(f"/v1/videos/{task_id}", headers=auth).json()
        if task["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    assert task["status"] == "succeeded", task  # type: ignore[possibly-unbound]
    assert task["result"]["url"].endswith(".mp4")  # type: ignore[possibly-unbound]
