from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from muse2api.config import Settings


def test_admin_account_cookie_header_string(client: TestClient, admin: dict[str, str]):
    r = client.post("/admin/accounts", headers=admin,
                    json={"label": "hdr", "cookies": "hatch_sess=abc123; hatch_vml=xyz; empty="})
    assert r.status_code == 200
    # The empty value is dropped, like with the dict format.
    acc_id = r.json()["account"]["id"]
    listed = {a["id"]: a for a in client.get("/admin/accounts", headers=admin).json()["data"]}
    masked = listed[acc_id]["cookies"]
    assert set(masked) == {"hatch_sess", "hatch_vml"}
    assert "hatch_vml" not in r.json()["missing_cookies"]
    assert "hatch_gw" not in r.json()["missing_cookies"]


def test_admin_account_cookie_export_list(client: TestClient, admin: dict[str, str]):
    r = client.post("/admin/accounts", headers=admin, json={
        "label": "exp", "cookies": [
            {"name": "hatch_sess", "value": "abc123", "expirationDate": 1790000000.5,
             "domain": ".muse.ai", "httpOnly": True},
            {"name": "hatch_vml", "value": "xyz"},
        ]})
    assert r.status_code == 200
    acc_id = r.json()["account"]["id"]
    listed = {a["id"]: a for a in client.get("/admin/accounts", headers=admin).json()["data"]}
    assert listed[acc_id]["cookie_expires"] == {"hatch_sess": 1790000000}


def test_admin_account_cookie_bad_format(client: TestClient, admin: dict[str, str]):
    bad_entry = client.post("/admin/accounts", headers=admin,
                            json={"cookies": [{"value": "no-name"}]})
    assert bad_entry.status_code == 400
    empty = client.post("/admin/accounts", headers=admin, json={"cookies": "  ;  "})
    assert empty.status_code == 400


def test_admin_accounts_bulk_import(client: TestClient, admin: dict[str, str]):
    r = client.post("/admin/accounts/import", headers=admin, json={"accounts": [
        {"label": "b1", "cookies": {"hatch_sess": "one"}},
        {"label": "b2", "cookies": "hatch_sess=two; hatch_vml=three"},
        {"label": "b3", "cookies": {}},  # fails, but must not abort the batch
    ]})
    assert r.status_code == 200
    rows = r.json()["data"]
    assert [x["ok"] for x in rows] == [True, True, False]
    assert rows[2]["code"] == "invalid_request"
    assert client.get("/admin/status", headers=admin).json()["accounts"]["total"] == 2


def _keepalive_parts(lines: list[str]) -> tuple[list[str], list[str]]:
    keepalives = [ln for ln in lines if ln.startswith(":")]
    data_lines = [ln for ln in lines if ln.startswith("data: ")]
    return keepalives, data_lines


def _streamed_text(data_lines: list[str]) -> str:
    return "".join(
        json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
        for ln in data_lines[:-1] if json.loads(ln[6:])["choices"])


def test_chat_stream_heartbeat(settings: Settings, auth: dict[str, str]):
    # C4: with stream_heartbeat_interval set, the 200 goes out immediately and
    # ': keepalive' SSE comments precede the first data chunk.
    from fastapi.testclient import TestClient

    from muse2api.app import create_app
    from muse2api.drivers.mock import MockDriver

    settings.stream_heartbeat_interval = 0.05
    app = create_app(settings, MockDriver(delay=0.3))
    with TestClient(app) as c:
        with c.stream("POST", "/v1/chat/completions", headers=auth, json={
            "messages": [{"role": "user", "content": "slow stream"}], "stream": True,
        }) as r:
            assert r.status_code == 200
            lines = list(r.iter_lines())
    keepalives, data_lines = _keepalive_parts(lines)
    assert len(keepalives) >= 1, lines
    assert lines.index(keepalives[0]) < lines.index(data_lines[0])
    assert data_lines[-1][6:] == "[DONE]"
    assert "slow stream" in _streamed_text(data_lines)


def test_chat_stream_no_heartbeat_by_default(client: TestClient, auth: dict[str, str]):
    # Default (interval 0): no ': keepalive' comments; first token awaited pre-200.
    with client.stream("POST", "/v1/chat/completions", headers=auth, json={
        "messages": [{"role": "user", "content": "no heartbeat"}], "stream": True,
    }) as r:
        assert r.status_code == 200
        lines = list(r.iter_lines())
    assert not any(ln.startswith(":") for ln in lines)


def test_chat_stream_heartbeat_upstream_error(settings: Settings, auth: dict[str, str]):
    # Heartbeat mode commits the 200 before the first token, so an upstream
    # failure surfaces as an SSE error event instead of an HTTP error.
    from fastapi.testclient import TestClient

    from muse2api.app import create_app
    from muse2api.drivers.mock import MockDriver
    from muse2api.errors import UpstreamError

    class FailingDriver(MockDriver):
        async def chat_stream(self, account, req):
            if False:
                yield
            raise UpstreamError("boom")

    settings.stream_heartbeat_interval = 0.05
    app = create_app(settings, FailingDriver())
    with TestClient(app) as c:
        with c.stream("POST", "/v1/chat/completions", headers=auth, json={
            "messages": [{"role": "user", "content": "x"}], "stream": True,
        }) as r:
            assert r.status_code == 200
            lines = list(r.iter_lines())
    assert any("boom" in ln for ln in lines), lines


# --- SSRF guard for load_image_ref ---

def test_ssrf_rejects_non_http_scheme():

    from muse2api.core.media import _assert_public_url
    from muse2api.errors import InvalidRequest
    with pytest.raises(InvalidRequest):
        _assert_public_url("ftp://example.com/x.png")
    with pytest.raises(InvalidRequest):
        _assert_public_url("file:///etc/passwd")


async def test_ssrf_rejects_non_public_ips():

    from muse2api.core.media import _assert_public_host
    from muse2api.errors import InvalidRequest
    for host in ("127.0.0.1", "10.0.0.1", "192.168.1.1", "169.254.169.254", "::1"):
        with pytest.raises(InvalidRequest):
            await _assert_public_host(host)


async def test_ssrf_accepts_public_ip():
    from muse2api.core.media import _assert_public_host
    await _assert_public_host("8.8.8.8")  # literal IP, no DNS needed


async def test_load_image_ref_rejects_loopback_url():

    from muse2api.core.media import load_image_ref
    from muse2api.errors import InvalidRequest
    with pytest.raises(InvalidRequest):
        await load_image_ref("http://127.0.0.1:9999/x.png")


def test_missing_session_cookies_vm_cookies_optional():
    from muse2api.upstream.muse import missing_session_cookies

    assert missing_session_cookies({"hatch_sess": "s", "hatch_native_auth_device": "d"}) == []
    assert missing_session_cookies({"hatch_sess": "s"}) == ["hatch_native_auth_device"]


async def test_browser_set_cookies_host_prefix_uses_url():
    from muse2api.accounts import Account
    from muse2api.drivers.browser.driver import BrowserDriver

    sent = []

    class FakeSession:
        async def send(self, method, params=None):
            sent.append((method, params))

    acc = Account(cookies={"hatch_sess": "s", "__Host-hatch_one_tap": "t"})
    await BrowserDriver._set_cookies(FakeSession(), acc)  # type: ignore[arg-type]
    by_name = {p["name"]: p for _, p in sent}  # type: ignore[unsupported-operation]
    assert by_name["hatch_sess"]["domain"] == ".muse.ai"  # type: ignore[unsupported-operation]
    host = by_name["__Host-hatch_one_tap"]  # type: ignore[unsupported-operation]
    assert "domain" not in host  # type: ignore[not-iterable]
    assert host["url"] == "https://muse.ai/" and host["path"] == "/" and host["secure"]  # type: ignore[unsupported-operation]
