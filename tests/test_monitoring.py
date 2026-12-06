from __future__ import annotations

import json

from fastapi.testclient import TestClient

from muse2api.auth.keys import hash_key
from muse2api.config import Settings


def _bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def _requests(client: TestClient, admin: dict[str, str], **params):
    r = client.get("/admin/requests", headers=admin, params=params)
    assert r.status_code == 200
    return r.json()["data"]


def _assert_created_key(plaintext: str, key: dict, stored_text: str) -> None:
    assert plaintext.startswith("m2a-")
    assert key["prefix"] == plaintext[:8]
    assert "hash" not in key
    assert plaintext not in stored_text
    assert json.loads(stored_text)[0]["hash"] == hash_key(plaintext)


def _assert_listed_key(listed: list[dict]) -> None:
    assert [k["name"] for k in listed] == ["alice"]
    assert "hash" not in listed[0]
    assert listed[0]["last_used_at"] > 0



def test_key_lifecycle(client: TestClient, admin: dict[str, str], settings: Settings):
    r = client.post("/admin/keys", headers=admin, json={"name": "alice", "note": "laptop"})
    assert r.status_code == 200
    body = r.json()
    plaintext, key = body["api_key"], body["key"]
    _assert_created_key(plaintext, key, settings.keys_file.read_text(encoding="utf-8"))

    assert client.get("/v1/models", headers=_bearer(plaintext)).status_code == 200
    _assert_listed_key(client.get("/admin/keys", headers=admin).json()["data"])

    revoked = client.patch(f"/admin/keys/{key['id']}", headers=admin, json={"revoked": True})
    assert (revoked.json()["key"]["revoked"], client.get("/v1/models", headers=_bearer(plaintext)).status_code) == (True, 401)

    renamed = client.patch(f"/admin/keys/{key['id']}", headers=admin,
                           json={"revoked": False, "name": "alice2"})
    assert (renamed.json()["key"]["name"], client.get("/v1/models", headers=_bearer(plaintext)).status_code) == ("alice2", 200)

    deleted = client.delete(f"/admin/keys/{key['id']}", headers=admin)
    again = client.delete(f"/admin/keys/{key['id']}", headers=admin)
    assert (deleted.status_code, again.status_code,
            client.get("/v1/models", headers=_bearer(plaintext)).status_code) == (200, 404, 401)


def test_keys_require_admin(client: TestClient, auth: dict[str, str]):
    assert client.get("/admin/keys", headers=auth).status_code == 401
    assert client.post("/admin/keys", headers=auth, json={"name": "x"}).status_code == 401


def test_legacy_and_admin_keys_still_work(client: TestClient, auth: dict[str, str], admin: dict[str, str]):
    assert client.get("/v1/models", headers=auth).status_code == 200
    assert client.get("/v1/models", headers=admin).status_code == 200
    assert client.get("/v1/models", headers=_bearer("m2a-nope")).status_code == 401
    names = [r["key_name"] for r in _requests(client, admin)]
    assert names == [None, "admin", "legacy"]


def _assert_request_identity(row: dict, key: dict) -> None:
    assert row["method"] == "POST"
    assert row["path"] == "/v1/chat/completions"
    assert row["model"] == "gpt-4o"
    assert row["key_id"] == key["key"]["id"]
    assert row["key_name"] == "bob"
    assert row["account_id"] == "anonymous"  # mock driver without accounts


def _assert_request_outcome(row: dict) -> None:
    assert row["status_code"] == 200
    assert row["latency_ms"] >= 0
    assert row["client_ip"] == "203.0.113.7"
    assert row["stream"] is False
    assert row["error"] is None


def test_request_logged(client: TestClient, admin: dict[str, str]):
    key = client.post("/admin/keys", headers=admin, json={"name": "bob"}).json()
    headers = {**_bearer(key["api_key"]), "cf-connecting-ip": "203.0.113.7"}
    r = client.post("/v1/chat/completions", headers=headers, json={
        "model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    row = _requests(client, admin)[0]
    _assert_request_identity(row, key)
    _assert_request_outcome(row)


def test_stream_and_error_logged(client: TestClient, auth: dict[str, str], admin: dict[str, str]):
    with client.stream("POST", "/v1/chat/completions", headers=auth, json={
        "messages": [{"role": "user", "content": "s"}], "stream": True}) as r:
        assert r.status_code == 200
        list(r.iter_lines())
    r = client.post("/v1/chat/completions", headers=auth, json={
        "model": "muse-video", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400

    bad, streamed = _requests(client, admin)[:2]
    assert streamed["stream"] is True and streamed["status_code"] == 200
    assert bad["status_code"] == 400
    assert bad["model"] == "muse-video"
    assert bad["error"]

    assert [x["id"] for x in _requests(client, admin, status="4xx")] == [bad["id"]]
    assert [x["id"] for x in _requests(client, admin, status="2xx")] == [streamed["id"]]


def test_polls_flagged_and_media_skipped(client: TestClient, auth: dict[str, str], admin: dict[str, str]):
    task = client.post("/v1/videos", headers=auth, json={"prompt": "a wave"}).json()
    assert client.get(f"/v1/videos/{task['id']}", headers=auth).status_code == 200
    client.get("/v1/media/does-not-exist.png")

    rows = _requests(client, admin)
    assert [r["path"] for r in rows] == [f"/v1/videos/{task['id']}", "/v1/videos"]
    poll, submit = rows
    assert poll["poll"] is True and poll["task_id"] == task["id"]
    assert submit["poll"] is False and submit["task_id"] == task["id"]
    assert submit["model"] == "muse-video"
    assert [r["path"] for r in _requests(client, admin, hide_polls="true")] == ["/v1/videos"]


def _assert_group_shapes(s: dict) -> None:
    for group in ("by_key", "by_account", "by_model", "by_status"):
        assert isinstance(s[group], list)


def test_stats_shape(client: TestClient, auth: dict[str, str], admin: dict[str, str]):
    client.get("/v1/models", headers=auth)
    client.get("/v1/models")  # 401
    r = client.get("/admin/stats", headers=admin, params={"window": "1h"})
    assert r.status_code == 200
    s = r.json()
    assert s["window"] == "1h"
    assert (s["total"], s["errors"], s["error_rate"]) == (2, 1, 0.5)
    assert set(s["latency_ms"]) == {"p50", "p95"}
    _assert_group_shapes(s)
    assert {g["status_code"] for g in s["by_status"]} == {200, 401}
    assert len(s["series"]) >= 59
    assert sum(p["count"] for p in s["series"]) == 2
    assert client.get("/admin/stats", headers=admin, params={"window": "2y"}).status_code == 400


def _assert_key_usage_summary(body: dict) -> None:
    by_name = {k["name"]: k for k in body["data"]}
    assert by_name["alice"]["usage"]["total"] == 3
    assert by_name["alice"]["usage"]["requests_24h"] == 3
    assert by_name["alice"]["usage"]["errors_24h"] == 1
    assert by_name["alice"]["usage"]["last_request_at"] > 0
    assert by_name["idle"]["usage"] == {"total": 0, "requests_24h": 0, "errors_24h": 0,
                                        "last_request_at": None}


def _assert_builtin_usage(body: dict) -> None:
    builtin = {b["id"]: b["usage"] for b in body["builtin"]}
    assert set(builtin) == {"legacy", "admin"}
    assert builtin["legacy"]["total"] == 1 and builtin["legacy"]["errors_24h"] == 0
    assert builtin["admin"]["total"] == 0  # /admin/* calls are not logged


def _assert_raw_usage_rows(raw: dict, alice_key_id: str) -> None:
    assert raw["since"] > 0
    rows = {row["key_id"]: row for row in raw["data"]}
    assert rows[alice_key_id]["key_name"] == "alice"
    assert rows[alice_key_id]["total"] == 3
    assert None not in rows  # unauthenticated requests have no key
