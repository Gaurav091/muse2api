from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from tests.test_monitoring import (
    _assert_builtin_usage,
    _assert_key_usage_summary,
    _assert_raw_usage_rows,
)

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



def test_key_usage(client: TestClient, auth: dict[str, str], admin: dict[str, str]):
    alice = client.post("/admin/keys", headers=admin, json={"name": "alice"}).json()
    client.post("/admin/keys", headers=admin, json={"name": "idle"})
    a = _bearer(alice["api_key"])
    assert client.get("/v1/models", headers=a).status_code == 200
    assert client.post("/v1/chat/completions", headers=a, json={
        "model": "muse-video", "messages": [{"role": "user", "content": "x"}]}).status_code == 400
    task = client.post("/v1/videos", headers=a, json={"prompt": "a wave"}).json()
    client.get(f"/v1/videos/{task['id']}", headers=a)  # poll: not counted
    client.get("/v1/models", headers=auth)

    r = client.get("/admin/keys", headers=admin)
    assert r.status_code == 200
    body = r.json()
    _assert_key_usage_summary(body)
    _assert_builtin_usage(body)

    raw = client.get("/admin/keys/usage", headers=admin).json()
    _assert_raw_usage_rows(raw, alice["key"]["id"])
    assert client.get("/admin/keys/usage", headers=auth).status_code == 401


async def test_key_usage_windows(settings: Settings):
    import time

    from muse2api.services.request_log import RequestLog

    log = RequestLog(settings.requests_db)
    base = {"method": "GET", "path": "/v1/models", "latency_ms": 1, "key_id": "k1"}
    now = time.time()
    await log.add({**base, "ts": now - 3 * 86400, "status_code": 500, "key_name": "old"})
    await log.add({**base, "ts": now - 60, "status_code": 200, "key_name": "new"})
    await log.add({**base, "ts": now - 30, "status_code": 503, "key_name": "new"})
    await log.add({**base, "ts": now - 10, "status_code": 200, "poll": 1})
    (row,) = (await log.key_usage())["data"]
    assert row["total"] == 3
    assert row["requests_24h"] == 2
    assert row["errors_24h"] == 1
    assert row["key_name"] == "new"
    assert abs(row["last_request_at"] - (now - 30)) < 1e-3
    await log.close()


async def test_prune(settings: Settings):
    from muse2api.services.request_log import RequestLog

    log = RequestLog(settings.requests_db)
    base = {"method": "GET", "path": "/v1/models", "status_code": 200, "latency_ms": 1}
    await log.add({**base, "ts": 1.0})
    await log.add({**base, "ts": 9e12})
    assert await log.prune(14) == 1
    assert (await log.query())["total"] == 1
    await log.close()


def test_dashboard_html(client: TestClient):
    r = client.get("/dashboard")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "<title>muse2api dashboard</title>" in r.text


def _wait_task(client: TestClient, auth: dict[str, str], task_id: str):
    import time

    for _ in range(200):
        body = client.get(f"/v1/videos/{task_id}", headers=auth).json()
        if body["status"] in ("completed", "failed", "succeeded", "cancelled"):
            return body
        time.sleep(0.01)
    raise AssertionError(f"task {task_id} did not finish")


def _poll_task_rows(client: TestClient, admin: dict[str, str]) -> dict[str, dict]:
    """Wait until every submit row carries a task outcome, then return by task_id."""
    import time

    rows: dict[str, dict] = {}
    for _ in range(100):
        rows = {r["task_id"]: r for r in _requests(client, admin, hide_polls="true")}
        if all(r["task_status"] for r in rows.values()):
            break
        time.sleep(0.01)
    return rows


def test_failed_task_counts_as_error(client: TestClient, auth: dict[str, str], admin: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    from muse2api.drivers.mock import MockDriver
    from muse2api.errors import UpstreamTimeout

    ok = client.post("/v1/videos", headers=auth, json={"prompt": "a wave"}).json()
    _wait_task(client, auth, ok["id"])

    async def boom(self, account, req):
        raise UpstreamTimeout("video generation timed out")

    monkeypatch.setattr(MockDriver, "generate_video", boom)
    bad = client.post("/v1/videos", headers=auth, json={"prompt": "a wave"}).json()
    _wait_task(client, auth, bad["id"])

    rows = _poll_task_rows(client, admin)
    # Both submits answered 200; only the task outcome tells them apart.
    assert rows[ok["id"]]["status_code"] == rows[bad["id"]]["status_code"] == 200
    assert (rows[ok["id"]]["task_status"], rows[bad["id"]]["task_status"]) == ("succeeded", "failed")
    assert rows[bad["id"]]["error"] == "video generation timed out"
    assert rows[bad["id"]]["task_ms"] >= 0
    assert [r["task_id"] for r in _requests(client, admin, status="failed")] == [bad["id"]]

    s = client.get("/admin/stats", headers=admin, params={"window": "1h"}).json()
    assert (s["total"], s["errors"], s["server_errors"]) == (2, 1, 0)
    assert (sum(p["count"] for p in s["series"]), sum(p["errors"] for p in s["series"])) == (2, 1)
    usage = client.get("/admin/keys", headers=admin).json()["builtin"][0]["usage"]
    assert (usage["requests_24h"], usage["errors_24h"]) == (2, 1)


async def test_task_outcome_before_row_and_backfill(settings: Settings):
    import time
    from types import SimpleNamespace

    from muse2api.services.request_log import RequestLog
    from muse2api.services.tasks import TaskStatus

    log = RequestLog(settings.requests_db)
    now = time.time()
    base = {"method": "POST", "path": "/v1/images/generations", "status_code": 200,
            "latency_ms": 5, "ts": now}
    # The task fails before the middleware has written its submit row.
    await log.finish_task("task_early", "failed", now + 1, "no usable account", None)
    await log.add({**base, "task_id": "task_early"})
    # A row from before outcomes were recorded, filled in at startup.
    await log.add({**base, "task_id": "task_old"})
    old = SimpleNamespace(id="task_old", status=TaskStatus.FAILED, finished=True,
                          updated_at=now + 2, error={"message": "interrupted"})
    await log.backfill_tasks([old])

    rows = {r["task_id"]: r for r in (await log.query())["data"]}
    assert rows["task_early"]["task_status"] == "failed"
    assert rows["task_early"]["error"] == "no usable account"
    assert rows["task_old"]["task_status"] == "failed"
    assert (await log.stats("1h"))["errors"] == 2
    await log.close()
