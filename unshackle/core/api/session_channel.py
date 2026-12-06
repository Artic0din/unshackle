"""The messages a remote session's server starts, and the session channel that carries them to the client.

Service threads (prompts, CDM calls, device approvals and login states in the input bridge, the session log
mirror), the drain and the session store hand each message to the remote session's :class:`SessionChannel`. While
the client holds the channel's WebSocket open, the channel sends the message at once. Otherwise the message waits
(in the input bridge, the log buffer of the remote session, the drain flag) until the client attaches the channel
again; a prompt route of a sign-in client without the channel serves the input bridge's asks.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

from aiohttp import WSCloseCode, WSMsgType, web

from unshackle.core.api.sanitize import sanitize_log
from unshackle.core.api.session_log import MAX_RECORDS
from unshackle.core.remote_protocol import (
    CHANNEL_SESSION_GONE,
    ChannelAnswer,
    ChannelApproval,
    ChannelAuthentication,
    ChannelCdmCall,
    ChannelDrain,
    ChannelLog,
    ChannelMessage,
    ChannelPrompt,
    ChannelStatus,
    LogRecord,
)
from unshackle.core.tunnel import HEARTBEAT

if TYPE_CHECKING:
    from unshackle.core.api.input_bridge import Ask
    from unshackle.core.api.session_store import SessionEntry
    from unshackle.core.approval import ApprovalNotice
    from unshackle.core.authentication import AuthenticationObservation

Message = (
    ChannelPrompt | ChannelCdmCall | ChannelLog | ChannelStatus | ChannelDrain | ChannelApproval | ChannelAuthentication
)
GONE = object()
BEHIND = object()
# Log messages a channel queues for a client that reads slower than the service logs; past it the server closes the
# socket, and the client replays the rest from the session log buffer. It leaves room for that whole buffer on attach.
LOG_QUEUE_LIMIT = 2 * MAX_RECORDS


def drain_message(draining: bool) -> ChannelDrain:
    return ChannelDrain(type=ChannelMessage.DRAIN, draining=draining)


def status_message(session: SessionEntry) -> ChannelStatus:
    """The login state of the remote session, with the same redacted error that the prompt route gives."""
    message = ChannelStatus(type=ChannelMessage.STATUS, status=session.auth_status.value)
    if session.auth_error:
        message["error"] = session.auth_error
    return message


class SessionChannel:
    """The WebSocket of one remote session, while the client holds it open.

    Any thread can hand a message to :meth:`send`: it goes to the event loop through ``call_soon_threadsafe``,
    and one writer task sends the messages in order. Nothing here takes a lock or waits on a worker.
    """

    def __init__(self) -> None:
        self.ws: web.WebSocketResponse | None = None
        self.queue: asyncio.Queue[Any] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.ended = False
        self.behind = False  # the socket's queue took its last log message, and closes the socket after it
        # the last approval and login state change of each kind, and the last one a socket wrote: while the two
        # differ, the client missed a change, and the next attach sends the current state, a clear too
        self.queued: dict[ChannelMessage, ChannelApproval | ChannelAuthentication] = {}
        self.written: dict[ChannelMessage, ChannelApproval | ChannelAuthentication] = {}

    @property
    def attached(self) -> bool:
        return self.ws is not None

    def send(self, message: Any) -> bool:
        """Queue *message* for the attached WebSocket, from any thread; False when no WebSocket is attached."""
        loop, queue = self.loop, self.queue
        if loop is None or queue is None:
            return False
        try:
            loop.call_soon_threadsafe(queue.put_nowait, message)
        except RuntimeError:  # the loop closed at server shutdown
            return False
        return True

    def offer(self, ask: Ask) -> bool:
        """Send a prompt or CDM call that service code waits on; False when the prompt routes must serve it."""
        return self.send(ask_message(ask))

    def log(self, record: LogRecord) -> None:
        """Send one record of the service log mirror; the buffer keeps it for the next attach too."""
        loop, queue = self.loop, self.queue
        if loop is None or queue is None:
            return
        with suppress(RuntimeError):  # the loop closed at server shutdown
            loop.call_soon_threadsafe(self.queue_log, queue, log_message(record))

    def queue_log(self, queue: asyncio.Queue[Any], message: ChannelLog) -> None:
        """Queue a log message on the event loop; past LOG_QUEUE_LIMIT, close the socket after what waits instead.

        The client reconnects with ``since`` and gets the rest from the session log buffer.
        """
        if queue is not self.queue or self.behind:
            return
        if queue.qsize() >= LOG_QUEUE_LIMIT:
            self.behind = True
            queue.put_nowait(BEHIND)
            return
        queue.put_nowait(message)

    def approval(self, approval: ApprovalNotice | None) -> None:
        """Send the device approval the remote session shows now, or None once it ends; the bridge keeps it too."""
        self.queued[ChannelMessage.APPROVAL] = message = approval_message(approval)
        self.send(message)

    def authentication(self, observation: AuthenticationObservation | None) -> None:
        """Send the redacted login lifecycle state, or None once it clears; the bridge keeps it too."""
        self.queued[ChannelMessage.AUTHENTICATION] = message = authentication_message(observation)
        self.send(message)

    def end(self) -> None:
        """Close the channel for good, with the close code that tells the client the remote session is gone."""
        self.ended = True
        self.send(GONE)

    async def serve(self, ws: web.WebSocketResponse, session: SessionEntry, since: int, draining: bool) -> None:
        """Attach *ws* until the client or the server closes it.

        The client first gets what it missed: the log records after *since*, a drain notice, the prompts and CDM
        calls the prompt routes did not serve, the device approval it shows and where the login stands (a clear of
        either that it missed too), then the login state. A log record can come twice; its ``seq`` tells the client.
        A close frame comes to the read loop only when the client starts the close; the loop of a socket that the
        server closes, or that the network loses, ends with another message.
        """
        if self.ended:
            await ws.close(code=CHANNEL_SESSION_GONE, message=b"session closed")
            return
        previous, left = self.ws, False
        queue: asyncio.Queue[Any] = asyncio.Queue()
        self.loop, self.ws, self.queue, self.behind = asyncio.get_running_loop(), ws, queue, False
        session.presence.attached()
        backlog: list[Any] = []
        if session.log_buffer is not None:
            backlog += [log_message(r) for r in session.log_buffer.since(since)]
        backlog.append(drain_message(draining))
        bridge = session.input_bridge
        backlog += [ask_message(ask) for ask in (bridge.claim_for_channel() if bridge else [])]
        if bridge is not None:
            approval, observation = bridge.get_pending_approval(), bridge.get_authentication_observation()
            if approval is not None or self.missed(ChannelMessage.APPROVAL):
                backlog.append(approval_message(approval))
            if observation is not None or self.missed(ChannelMessage.AUTHENTICATION):
                backlog.append(authentication_message(observation))
        backlog.append(status_message(session))
        for message in backlog:
            queue.put_nowait(message)
        writer = asyncio.create_task(self.write(ws, queue, session))
        try:
            if previous is not None:
                await previous.close()
            while (msg := await ws.receive()).type not in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                if msg.type == WSMsgType.TEXT and bridge is not None:
                    receive(msg.data, bridge)
            left = msg.type == WSMsgType.CLOSE and msg.data == WSCloseCode.OK
        finally:
            writer.cancel()
            if self.ws is ws:
                self.ws = self.queue = None
                session.presence.detached(left)
                if bridge is not None:
                    bridge.release_channel_asks()
            session.touch()

    def missed(self, kind: ChannelMessage) -> bool:
        """Whether no socket wrote the last change of *kind*: it found none, or one that went before writing it."""
        return self.queued.get(kind) != self.written.get(kind)

    async def write(self, ws: web.WebSocketResponse, queue: asyncio.Queue[Any], session: SessionEntry) -> None:
        """Send the queued messages in order; the idle timer moves while the channel is open, for the dashboard."""
        try:
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), HEARTBEAT)
                except TimeoutError:
                    session.touch()
                    continue
                if message is GONE:
                    await ws.close(code=CHANNEL_SESSION_GONE, message=b"session closed")
                    return
                if message is BEHIND:
                    await ws.close(code=WSCloseCode.OK, message=b"too far behind, reconnect with since")
                    return
                await ws.send_json(message)
                if message["type"] in (ChannelMessage.APPROVAL, ChannelMessage.AUTHENTICATION):
                    self.written[message["type"]] = message
                session.touch()
        except Exception:  # a writer that cannot send closes the socket, so the session does not stay attached
            await ws.close()


def log_message(record: LogRecord) -> ChannelLog:
    return cast(ChannelLog, {"type": ChannelMessage.LOG, **record})


def approval_message(approval: ApprovalNotice | None) -> ChannelApproval:
    return ChannelApproval(type=ChannelMessage.APPROVAL, approval=approval.to_dict() if approval is not None else None)


def authentication_message(observation: AuthenticationObservation | None) -> ChannelAuthentication:
    return ChannelAuthentication(
        type=ChannelMessage.AUTHENTICATION,
        authentication=observation.to_dict() if observation is not None else None,
    )


def ask_message(ask: Ask) -> ChannelPrompt | ChannelCdmCall:
    if ask.cdm_call is not None:
        return ChannelCdmCall(type=ChannelMessage.CDM_CALL, id=ask.id, call=ask.cdm_call)
    message = ChannelPrompt(type=ChannelMessage.PROMPT, id=ask.id, prompt=ask.prompt)
    if ask.qr:
        message["qr"] = ask.qr
    return message


def receive(text: str, bridge: Any) -> None:
    """Hand the client's answer to the ask it names; any other message is ignored."""
    try:
        data: ChannelAnswer = json.loads(text)
    except ValueError:
        return
    if (
        isinstance(data, dict)
        and data.get("type") == ChannelMessage.ANSWER
        and isinstance(data.get("id"), str)
        and isinstance(data.get("response"), str)
    ):
        error = data.get("error")
        bridge.answer(data["id"], data["response"], sanitize_log(error)[:500] if isinstance(error, str) else None)


async def close_channels(_: web.Application) -> None:
    """End the work of every remote session at server shutdown, so no WebSocket or service thread holds it open."""
    from unshackle.core.api.session_store import get_session_store

    for entry in get_session_store().list():
        entry.end()
