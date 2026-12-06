"""VM wake confirmation: an HTTP 200 wake is only an acknowledgement; the VM counts
as woken once the session endpoint reports it RUNNING. An account whose wake was not
confirmed is skipped for video through the pool's per-kind block."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from muse2api.accounts import Account
from muse2api.accounts.pool import note_wake
from muse2api.drivers.base import SessionInfo
from muse2api.upstream import muse

COOKIES = {"hatch_sess": "s1", "hatch_gw": "g", "hatch_vml": "v", "hatch_native_auth_device": "d"}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch):
    """Route muse.renew_session's HTTP calls to a scripted fake muse.ai.

    ``sessions`` is the list of responses for successive GET /api/session calls
    (the last one repeats); ``wake`` is the POST /api/hatch/vm/wake response."""
    real = httpx.AsyncClient
    state = {"sessions": [], "wake": httpx.Response(200, json={"accepted": True}),
             "gets": 0, "posts": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/hatch/vm/wake":
            state["posts"] += 1
            wake = state["wake"]
            if isinstance(wake, Exception):
                raise wake
            return wake
        assert request.url.path == "/api/session"
        idx = min(state["gets"], len(state["sessions"]) - 1)
        state["gets"] += 1
        resp = state["sessions"][idx]
        if isinstance(resp, Exception):
            raise resp
        return resp

    monkeypatch.setattr(muse.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    return state


def session(vm_state: str | None, status: str = "assigned", **headers) -> httpx.Response:
    body = {"status": status, "vm_id": "vm-1"}
    if vm_state is not None:
        body["vm_state"] = vm_state
    return httpx.Response(200, json=body, headers=headers)


async def _renew(clock: FakeClock, **kw) -> SessionInfo:
    return await muse.renew_session(dict(COOKIES), sleep=clock.sleep, clock=clock, **kw)



async def test_wake_confirmed_once_running(upstream: dict[str, Any]):
    upstream["sessions"] = [session("SUSPENDED"), session("STARTING"), session("RUNNING")]
    clock = FakeClock()
    info = await _renew(clock, confirm_s=20, poll_s=2)
    assert info.ok
    assert info.meta["vm_state"] == "SUSPENDED"  # as found, before the wake
    assert info.meta["vm_state_after"] == "RUNNING"
    assert info.meta["vm_wake_ok"] is True
    assert upstream["posts"] == 1 and upstream["gets"] == 3
    assert clock.sleeps == [2]


async def test_already_running_needs_no_sleep(upstream: dict[str, Any]):
    upstream["sessions"] = [session("RUNNING")]
    clock = FakeClock()
    info = await _renew(clock, confirm_s=20)
    assert info.meta["vm_wake_ok"] is True and clock.sleeps == []


async def test_never_running_is_not_ok_and_stops_at_the_deadline(upstream: dict[str, Any]):
    upstream["sessions"] = [session("SUSPENDED")]
    clock = FakeClock()
    info = await _renew(clock, confirm_s=6, poll_s=2)
    assert info.meta["vm_wake_ok"] is False
    assert info.meta["vm_state_after"] == "SUSPENDED"
    assert clock.now <= 6
    assert upstream["gets"] == 1 + 4  # the initial read, then polls at t=0, 2, 4, 6


@pytest.mark.parametrize("failure", [httpx.Response(503, text="busy"),
                                     httpx.ConnectError("connection reset")])
async def test_session_errors_while_confirming(upstream: dict[str, Any], failure):
    upstream["sessions"] = [session("SUSPENDED"), failure]
    clock = FakeClock()
    info = await _renew(clock, confirm_s=4, poll_s=2)
    assert info.ok  # the renewal itself worked
    assert info.meta["vm_wake_ok"] is None  # unknown, not down
    assert info.meta["vm_state_after"] is None


async def test_error_then_running_still_confirms(upstream: dict[str, Any]):
    upstream["sessions"] = [session("SUSPENDED"), httpx.Response(502), session("RUNNING")]
    info = await _renew(FakeClock(), confirm_s=10, poll_s=2)
    assert info.meta["vm_wake_ok"] is True


@pytest.mark.parametrize("wake,code", [
    # Observed live 2026-10-24: muse.ai answers 403 to waking a RUNNING VM.
    (httpx.Response(403, json={"error": "Forbidden"}), "403"),
    (httpx.Response(500), "500"),
    (httpx.ConnectTimeout("slow"), "ConnectTimeout"),
])
async def test_rejected_wake_on_a_running_vm_is_still_ok(upstream: dict[str, Any], wake, code):
    upstream["sessions"] = [session("RUNNING")]
    upstream["wake"] = wake
    clock = FakeClock()
    info = await _renew(clock, confirm_s=20)
    assert info.meta["vm_wake_ok"] is True and info.meta["vm_state_after"] == "RUNNING"
    assert info.meta["vm_wake_http"] == code
    assert clock.sleeps == []


async def test_rejected_wake_on_a_stopped_vm_is_not_ok(upstream: dict[str, Any]):
    upstream["sessions"] = [session("SUSPENDED")]
    upstream["wake"] = httpx.Response(403, json={"error": "Forbidden"})
    info = await _renew(FakeClock(), confirm_s=4, poll_s=2)
    assert info.meta["vm_wake_ok"] is False and info.meta["vm_state_after"] == "SUSPENDED"


def test_unknown_wake_outcome_does_not_block_video():
    acc = Account(id="a1", cookies=dict(COOKIES))
    note_wake(acc, {"vm_wake_ok": None, "vm_state_after": None})
    assert not (acc.meta.get("kind_blocked_until") or {}).get("video")


async def test_no_wake_without_vm(upstream: dict[str, Any]):
    upstream["sessions"] = [httpx.Response(200, json={"status": "assigned"})]
    info = await _renew(FakeClock())
    assert "vm_wake_ok" not in info.meta and "vm_state_after" not in info.meta
    assert upstream["posts"] == 0


async def test_cookies_rotated_while_confirming_are_kept(upstream: dict[str, Any]):
    upstream["sessions"] = [
        session("SUSPENDED"),
        session("RUNNING", **{"set-cookie": "hatch_vml=v2; Domain=muse.ai; Path=/"}),
    ]
    info = await _renew(FakeClock(), confirm_s=10)
    assert info.cookies["hatch_vml"] == "v2"
