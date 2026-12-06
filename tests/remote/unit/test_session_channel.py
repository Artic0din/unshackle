"""The server side of the remote session channel: what it sends on attach, and how it lets go of a socket."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from aiohttp import WSCloseCode, WSMessage
from aiohttp.http_websocket import WS_CLOSED_MESSAGE

from tests.remote.unit.test_tunnel import wait_until
from unshackle.core.api.input_bridge import InputBridge
from unshackle.core.api.session_channel import LOG_QUEUE_LIMIT
from unshackle.core.api.session_log import SessionLogBuffer
from unshackle.core.api.session_store import SessionEntry
from unshackle.core.approval import ApprovalNotice
from unshackle.core.authentication import AuthenticationObservation, AuthenticationState
from unshackle.core.remote_protocol import AuthStatus

pytestmark = pytest.mark.unit


class FakeSocket:
    """A server WebSocket that records what it sends, and ends its read loop when it closes."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed = asyncio.Event()

    async def send_json(self, message: dict[str, Any]) -> None:
        self.sent.append(message)

    async def close(self, code: int = 1000, message: bytes = b"") -> bool:
        self.closed.set()
        return True

    async def receive(self) -> WSMessage:
        await self.closed.wait()
        return WS_CLOSED_MESSAGE


def entry_with_logs(count: int) -> SessionEntry:
    entry = SessionEntry("s", "EXAMPLE", None, log_buffer=SessionLogBuffer(), input_bridge=InputBridge())
    for n in range(count):
        entry.log_buffer.append(logging.INFO, f"EXAMPLE line {n + 1}")
    return entry


def log_seqs(socket: FakeSocket) -> list[int]:
    return [m["seq"] for m in socket.sent if m["type"] == "log"]


class SlowSocket(FakeSocket):
    """A client that reads log records only once the test releases it, and keeps the code of its close."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.close_code: int | None = None

    async def send_json(self, message: dict[str, Any]) -> None:
        if message["type"] == "log":
            await self.release.wait()
        await super().send_json(message)

    async def close(self, code: int = 1000, message: bytes = b"") -> bool:
        self.close_code = code
        return await super().close(code, message)


async def test_a_slow_client_is_closed_past_the_log_bound_and_replays_the_gap_after_since() -> None:
    entry = entry_with_logs(0)
    assert entry.log_buffer is not None and entry.input_bridge is not None
    slow = SlowSocket()
    serving = asyncio.create_task(entry.channel.serve(slow, entry, 0, False))  # type: ignore[arg-type]
    assert await asyncio.to_thread(wait_until, lambda: {"type": "status", "status": "authenticating"} in slow.sent, 5)
    total = LOG_QUEUE_LIMIT + 200
    for n in range(total):
        entry.log_buffer.append(logging.INFO, f"EXAMPLE line {n + 1}")
    await asyncio.sleep(0.05)
    # the writer holds record 1; records 2 to LOG_QUEUE_LIMIT and the close wait, and the rest are dropped
    assert entry.channel.queue is not None and entry.channel.queue.qsize() == LOG_QUEUE_LIMIT
    entry.input_bridge.set_approval(ApprovalNotice("Approve this device"))  # a control message is never dropped

    slow.release.set()
    await asyncio.wait_for(serving, 5)
    assert slow.close_code == WSCloseCode.OK
    received = log_seqs(slow)
    assert received == list(range(1, LOG_QUEUE_LIMIT + 1))

    again = FakeSocket()
    serving = asyncio.create_task(entry.channel.serve(again, entry, received[-1], False))  # type: ignore[arg-type]
    assert await asyncio.to_thread(wait_until, lambda: {"type": "status", "status": "authenticating"} in again.sent, 5)
    assert received + log_seqs(again) == list(range(1, total + 1))
    assert {"type": "approval", "approval": {"message": "Approve this device"}} in again.sent
    await again.close()
    await serving


async def test_a_socket_that_cannot_send_is_closed_and_detached() -> None:
    entry = entry_with_logs(1)
    broken = FakeSocket()

    async def fail(message: dict[str, Any]) -> None:
        raise RuntimeError("EXAMPLE socket gone")

    broken.send_json = fail  # type: ignore[method-assign]
    await asyncio.wait_for(entry.channel.serve(broken, entry, 0, False), 5)  # type: ignore[arg-type]
    assert broken.closed.is_set()
    assert not entry.channel.attached


async def test_the_channel_carries_the_device_approval_and_its_end() -> None:
    entry = entry_with_logs(0)
    bridge = entry.input_bridge
    assert bridge is not None
    bridge.set_approval(ApprovalNotice("Approve this device", code="AB", qr="https://tv.example/pair"))
    socket = FakeSocket()
    serving = asyncio.create_task(entry.channel.serve(socket, entry, 0, False))  # type: ignore[arg-type]
    shown = {"message": "Approve this device", "code": "AB", "qr": "https://tv.example/pair"}

    async def sent(message: dict[str, Any]) -> None:
        for _ in range(200):
            if message in socket.sent:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"not sent: {message}")

    await sent({"type": "approval", "approval": shown})
    status = {"type": "status", "status": "authenticating"}
    await sent(status)
    assert socket.sent.index({"type": "approval", "approval": shown}) < socket.sent.index(status)
    bridge.set_approval(None)
    await sent({"type": "approval", "approval": None})
    await socket.close()
    await serving


async def snapshot_on_attach(entry: SessionEntry) -> list[dict[str, Any]]:
    """What the channel sends a socket that attaches, up to the login state, after which the socket closes."""
    socket = FakeSocket()
    serving = asyncio.create_task(entry.channel.serve(socket, entry, 0, False))  # type: ignore[arg-type]
    status = {"type": "status", "status": "authenticating"}
    assert await asyncio.to_thread(wait_until, lambda: status in socket.sent, 5)
    await socket.close()
    await serving
    return socket.sent[: socket.sent.index(status)]


async def test_a_reattached_channel_clears_what_the_server_cleared_while_detached() -> None:
    entry = entry_with_logs(0)
    bridge = entry.input_bridge
    assert bridge is not None
    bridge.set_approval(ApprovalNotice("Approve this device", code="AB"))
    bridge.set_authentication_observation(AuthenticationObservation(AuthenticationState.WAITING, method="pairing"))
    await snapshot_on_attach(entry)

    bridge.set_approval(None)
    bridge.set_authentication_observation(None)
    snapshot = await snapshot_on_attach(entry)
    assert {"type": "approval", "approval": None} in snapshot
    assert {"type": "authentication", "authentication": None} in snapshot

    # nothing changed while detached: no clear that could wipe a login state the client recorded itself
    snapshot = await snapshot_on_attach(entry)
    assert [m for m in snapshot if m["type"] in ("approval", "authentication")] == []


async def test_a_clear_the_socket_never_wrote_reaches_the_next_attach() -> None:
    entry = entry_with_logs(0)
    bridge = entry.input_bridge
    assert bridge is not None
    bridge.set_approval(ApprovalNotice("Approve this device", code="AB"))
    bridge.set_authentication_observation(AuthenticationObservation(AuthenticationState.WAITING, method="pairing"))
    socket = FakeSocket()
    serving = asyncio.create_task(entry.channel.serve(socket, entry, 0, False))  # type: ignore[arg-type]
    assert await asyncio.to_thread(wait_until, lambda: {"type": "status", "status": "authenticating"} in socket.sent, 5)
    bridge.set_approval(None)
    assert await asyncio.to_thread(wait_until, lambda: {"type": "approval", "approval": None} in socket.sent, 5)

    taken = asyncio.Event()

    async def stall(message: dict[str, Any]) -> None:  # the network stops taking writes
        taken.set()
        await asyncio.Event().wait()

    socket.send_json = stall  # type: ignore[method-assign]
    bridge.set_authentication_observation(None)
    await asyncio.wait_for(taken.wait(), 5)
    await socket.close()
    await serving

    snapshot = await snapshot_on_attach(entry)
    assert {"type": "authentication", "authentication": None} in snapshot
    assert [m for m in snapshot if m["type"] == "approval"] == [], "the socket wrote that clear"
    snapshot = await snapshot_on_attach(entry)
    assert [m for m in snapshot if m["type"] in ("approval", "authentication")] == []


async def test_the_channel_carries_the_login_lifecycle_state() -> None:
    entry = entry_with_logs(0)
    bridge = entry.input_bridge
    assert bridge is not None
    bridge.set_authentication_observation(AuthenticationObservation(AuthenticationState.WAITING, method="pairing"))
    socket = FakeSocket()
    serving = asyncio.create_task(entry.channel.serve(socket, entry, 0, False))  # type: ignore[arg-type]
    waiting = {"type": "authentication", "authentication": {"state": "waiting", "method": "pairing"}}

    async def sent(message: dict[str, Any]) -> None:
        for _ in range(200):
            if message in socket.sent:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"not sent: {message}")

    await sent(waiting)
    status = {"type": "status", "status": "authenticating"}
    await sent(status)
    assert socket.sent.index(waiting) < socket.sent.index(status)
    bridge.login_status = AuthStatus.AUTHENTICATED
    await sent({"type": "authentication", "authentication": {"state": "authenticated", "method": "pairing"}})
    await socket.close()
    await serving
