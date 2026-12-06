import asyncio
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from tests.remote.sessions import hold_session
from unshackle.core import remote_service
from unshackle.core.api import handlers
from unshackle.core.api.errors import APIError
from unshackle.core.api.key_policy import KeyPolicy
from unshackle.core.approval import ApprovalNotice
from unshackle.core.config import config
from unshackle.core.remote_protocol import APIErrorCode

SERVICES = [
    {
        "tag": "EXAMPLE",
        "aliases": ["sample"],
        "cli_params": [{"kind": "option", "name": "extras"}, {"kind": "argument", "name": "title"}],
    }
]
INFO = SERVICES[0]


class FakeRemote:
    service_tag = "EXAMPLE"

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def pool(monkeypatch):
    logins = []

    def fake_setup(data, server, profile, title_id, request=None):
        time.sleep(0.05)  # long enough that every request queues on the lease lock
        logins.append(title_id)
        return FakeRemote()

    monkeypatch.setattr(handlers, "setup_remote_service", fake_setup)
    monkeypatch.setattr(handlers, "_remote_pool", {})
    return logins


def lease(data, request=None, **extra):
    return handlers.lease_remote_service({**data, **extra}, "srv", INFO, None, "show", request)


DATA = {"service": "EXAMPLE", "title_id": "show", "remote": "srv"}


async def test_a_broken_session_leaves_the_pool_at_once_but_closes_after_its_last_holder(pool):
    first = await lease(DATA)
    second = await lease(DATA)
    first.dead = True

    await handlers.release_remote_service(first)
    assert not handlers._remote_pool and not first.service.closed

    await handlers.release_remote_service(second)
    assert first.service.closed
    assert (await lease(DATA)).service is not first.service


async def test_only_options_that_reach_the_remote_split_the_pool(pool):
    a = await lease(DATA, extras="a")
    b = await lease(DATA, extras="b")
    c = await lease(DATA, extras="a", tvdb_id="1", client_name="x")
    assert a.service is not b.service
    assert a.service is c.service


def keyed(key):
    return SimpleNamespace(headers={"X-Secret-Key": key})


async def test_each_api_key_gets_its_own_pooled_session(pool):
    a = await lease(DATA, keyed("a"), proxy="us")
    again = await lease(DATA, keyed("a"), proxy="us")
    b = await lease(DATA, keyed("b"), proxy="us")
    assert a.service is again.service
    assert b.service is not a.service
    assert pool == ["show", "show"]


@pytest.fixture
def remote_config(monkeypatch):
    monkeypatch.setattr(config, "remote_services", {"srv": {"url": "https://srv", "api_key": "k"}})
    monkeypatch.setattr(remote_service, "remote_service_list", lambda name: SERVICES)
    monkeypatch.setattr(handlers, "request_policy", lambda request=None: KeyPolicy())


def test_remote_server_resolves_case_and_aliases(remote_config):
    assert handlers.remote_server({"remote": "srv", "service": "example"}) == ("srv", INFO)
    assert handlers.remote_server({"remote": "srv", "service": "Sample"}) == ("srv", INFO)
    assert handlers.remote_server({"service": "EXAMPLE"}) is None


@pytest.mark.parametrize(
    "data, code",
    [
        ({"remote": "nope", "service": "EXAMPLE"}, APIErrorCode.INVALID_PARAMETERS),
        ({"remote": ["srv"], "service": "EXAMPLE"}, APIErrorCode.INVALID_PARAMETERS),
        ({"remote": "srv", "service": "OTHER"}, APIErrorCode.INVALID_SERVICE),
    ],
)
def test_remote_server_rejects(remote_config, data, code):
    with pytest.raises(APIError) as e:
        handlers.remote_server(data)
    assert e.value.error_code == code


@pytest.mark.parametrize(("entry", "proxy"), [({"server_proxy": True}, {"proxy": "ca"}), ({}, {})])
def test_a_relayed_request_gets_the_geofence_proxy_only_under_server_proxy(remote_config, monkeypatch, entry, proxy):
    fenced = {**INFO, "geofence": ["ca"]}
    monkeypatch.setattr(remote_service, "remote_service_list", lambda name: [fenced])
    monkeypatch.setattr(handlers, "request_policy", lambda request=None: KeyPolicy(entry))
    data = {"remote": "srv", "service": "example"}
    assert asyncio.run(handlers.relay_target(data)) == ("srv", fenced, {**data, "service": "EXAMPLE", **proxy})


def test_remote_server_applies_the_allowlist_and_reports_an_unreachable_server(remote_config, monkeypatch):
    monkeypatch.setattr(handlers, "request_policy", lambda request=None: KeyPolicy({"services": ["OTHER"]}))
    with pytest.raises(APIError) as e:
        handlers.remote_server({"remote": "srv", "service": "EXAMPLE"})
    assert e.value.error_code == APIErrorCode.INVALID_SERVICE

    monkeypatch.setattr(remote_service, "remote_service_list", lambda name: None)
    with pytest.raises(APIError) as e:
        handlers.remote_server({"remote": "srv", "service": "EXAMPLE"})
    assert e.value.error_code == APIErrorCode.SERVICE_UNAVAILABLE


def test_make_remote_service_passes_only_cli_options(remote_config, monkeypatch):
    built = {}
    monkeypatch.setattr(remote_service, "resolve_server", lambda name: ("https://srv", "k", {"EXAMPLE": {"x": 1}}))
    monkeypatch.setattr(remote_service, "RemoteService", lambda *a, **kw: built.update(args=a, **kw))

    remote_service.make_remote_service(
        None, "srv", "EXAMPLE", "id", {"service_params": {"extras": "y", "service": "OTHER", "proxy": "x"}}, False
    )
    assert built["service_params"] == {"extras": "y"}
    assert "EXAMPLE" not in built["args"][5]  # apply_overrides=False keeps the remote's overrides out

    remote_service.make_remote_service(None, "srv", "EXAMPLE", "id", {"extras": "z", "service": "OTHER", "quality": 1})
    assert built["service_params"] == {"extras": "z"}
    assert built["args"][5]["EXAMPLE"] == {"x": 1}


def test_quiet_mutes_a_remote_error_the_caller_reports(caplog):
    with caplog.at_level("DEBUG", logger="remote_service"), remote_service.quiet():
        with remote_service.quiet(lambda: False):
            remote_service.RemoteError("Server error [SERVICE_ERROR]: refused", "SERVICE_ERROR")
        remote_service.RemoteError("Remote auth failed: bad key", "AUTH")
    remote_service.RemoteError("Server error [NOT_FOUND]: outside", "NOT_FOUND")

    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("DEBUG", "Server error [SERVICE_ERROR]: refused"),
        ("DEBUG", "Remote auth failed: bad key"),
        ("ERROR", "Server error [NOT_FOUND]: outside"),
    ]


def test_an_unreachable_server_list_logs_one_warning(monkeypatch, caplog):
    class Down:
        def get(self, endpoint):
            raise remote_service.RemoteError("Could not connect to remote server at http://srv", "CONNECT")

    monkeypatch.setattr(remote_service, "remote_client", lambda name: Down())
    monkeypatch.setattr(remote_service, "_remote_lists", {})

    assert remote_service.remote_service_list("down") is None
    assert [r.levelname for r in caplog.records if r.levelname in ("WARNING", "ERROR")] == ["WARNING"]


def test_a_relayed_login_keeps_its_qr_code_until_the_login_ends(monkeypatch):
    import logging

    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_notice", lambda message, qr=None: shown.append(message))
    monkeypatch.setattr(remote_channel, "show_qr", lambda data: pytest.fail("a relaying serve has no terminal"))
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)
    remote = object.__new__(remote_service.RemoteService)
    remote.auth_notice, remote.auth_qr, remote._input_bridge = None, None, object()
    remote.log = logging.getLogger("test")
    messages = remote_channel.ServerMessages(remote)
    messages.show_logs([{"seq": 1, "level": "INFO", "message": "Scan the code", "qr": "https://login.example/scan"}])
    assert remote.auth_qr == "https://login.example/scan"
    messages.login_done()
    assert remote.auth_qr is None and shown == [None]


PAIRING_NOTICE = ApprovalNotice("Approve this device", "https://tv.example/pair", "ABCD", "2030-01-01T00:00:00Z")


def test_a_relayed_jobs_approval_qr_code_stays_out_of_its_dashboard_view(monkeypatch):
    import os

    from unshackle.core import remote_channel
    from unshackle.core.api import download_worker
    from unshackle.core.api.download_manager import dashboard_job_view
    from unshackle.core.console import (
        set_approval_handler,
        set_authentication_handler,
        set_notice_handler,
        set_prompt_handler,
    )

    code = "https://login.example/approve?code=EXAMPLE"
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: read_fd))
    job: dict = {}
    download_worker.relay_prompts(job.update)
    try:
        messages = remote_channel.ServerMessages(approval_remote(client=None))
        messages.relay_approval(ApprovalNotice("Scan to approve", qr=code).to_dict())
        messages.show_logs([{"seq": 1, "level": "INFO", "message": "Waiting for device approval"}])
        messages.note_waiting(1)

        assert job["notice"] == "Waiting for device approval"
        assert job["approval"] == {"message": "Scan to approve", "qr": code}
        assert code not in json.dumps(dashboard_job_view(job))
    finally:
        set_prompt_handler(None)
        set_notice_handler(None)
        set_approval_handler(None)
        set_authentication_handler(None)
        os.close(write_fd)


def approval_remote(client: object, bridge: object = None) -> remote_service.RemoteService:
    import logging

    remote = object.__new__(remote_service.RemoteService)
    remote.client, remote.auth_notice, remote.auth_qr, remote._input_bridge = client, None, None, bridge
    hold_session(remote)
    remote.log = logging.getLogger("test")
    return remote


def socket_login(remote, steps):
    """A session channel whose server sends the messages of one step before each wait of the login.

    A step is a list of messages, a callable that returns one, or an exception that the wait raises.
    """
    from unshackle.core import remote_channel

    remote.service_tag = "EXAMPLE"
    channel = remote_channel.WebSocketChannel(remote_channel.ServerMessages(remote))
    channel.thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    wait, script = channel.auth_step, iter(steps)

    def step() -> bool:
        sent = next(script)
        if isinstance(sent, BaseException):
            raise sent
        for message in sent() if callable(sent) else sent:
            asyncio.run(channel.receive(None, message))  # type: ignore[arg-type]
        return wait()

    channel.auth_step = step  # type: ignore[method-assign]
    return channel


def status(state: str, **fields: object) -> dict:
    return {"type": "status", "status": state, **fields}


def approval(raw: object) -> dict:
    return {"type": "approval", "approval": raw}


def authentication(raw: object) -> dict:
    return {"type": "authentication", "authentication": raw}


@pytest.mark.parametrize("outcome", ["authenticated", "failed", "invalid", "timeout", "cancelled"])
def test_remote_login_shows_structured_approval_instead_of_server_logs(monkeypatch, outcome):
    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_approval", lambda approval, owner=None: shown.append(approval))
    monkeypatch.setattr(remote_channel, "AUTH_POLL_INTERVAL", 0)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)
    clock = [0.0]
    monkeypatch.setattr(remote_channel, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def steps():
        clock[0] += 1
        yield [status("authenticating"), approval(PAIRING_NOTICE.to_dict())]
        while True:
            clock[0] += 1
            if outcome == "cancelled":
                yield KeyboardInterrupt()
            elif outcome == "invalid":
                yield [approval({"message": "Pair", "extra": "private-fixture"})]
            elif outcome == "timeout":
                yield [approval(PAIRING_NOTICE.to_dict())]
            else:
                yield [status(outcome)]

    channel = socket_login(approval_remote(SimpleNamespace(session=SimpleNamespace(headers={}))), steps())

    if outcome == "authenticated":
        channel.wait_auth()
    elif outcome == "cancelled":
        with pytest.raises(KeyboardInterrupt):
            channel.wait_auth()
    else:
        error = {
            "invalid": "^Remote auth returned an invalid approval payload$",
            "timeout": "timed out",
            "failed": "auth failed",
        }[outcome]
        with pytest.raises(remote_service.RemoteError, match=error):
            channel.wait_auth(timeout=3 if outcome == "timeout" else 600)
    assert shown == [PAIRING_NOTICE, None]
    assert channel.messages.approval is None


def test_remote_login_relays_redacted_authentication_observations(monkeypatch):
    from unshackle.core import remote_channel
    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    observed = []
    monkeypatch.setattr(remote_service, "publish_authentication", observed.append)
    monkeypatch.setattr(remote_channel, "AUTH_POLL_INTERVAL", 0)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)
    steps = [
        [status("authenticating"), authentication({"state": "session_present", "method": "pairing"})],
        [authentication({"state": "authenticated", "method": "pairing"}), status("authenticated")],
    ]

    socket_login(approval_remote(SimpleNamespace(session=SimpleNamespace(headers={}))), steps).wait_auth()

    assert observed == [
        AuthenticationObservation(AuthenticationState.SESSION_PRESENT, method="pairing"),
        AuthenticationObservation(AuthenticationState.AUTHENTICATED, method="pairing"),
    ]


def test_remote_login_rejects_unstructured_authentication_observation_without_echoing_it(monkeypatch):
    from unshackle.core import remote_channel

    monkeypatch.setattr(remote_service, "publish_authentication", lambda observation: None)
    monkeypatch.setattr(remote_channel, "AUTH_POLL_INTERVAL", 0)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)
    steps = [[status("authenticating"), authentication({"state": "waiting", "message": "private material"})]]

    channel = socket_login(approval_remote(SimpleNamespace(session=SimpleNamespace(headers={}))), steps)
    with pytest.raises(remote_service.RemoteError) as exc_info:
        channel.wait_auth()
    assert exc_info.value.message == "Remote auth returned an invalid authentication observation"
    assert "private material" not in exc_info.value.message


@pytest.mark.parametrize(
    "failure_kind, expected_state, expected_failure",
    [
        ("CONNECT", "error", "network"),
        ("CANCEL", "cancelled", None),
    ],
)
def test_remote_login_classifies_transport_failure_and_cancellation(
    monkeypatch,
    failure_kind,
    expected_state,
    expected_failure,
):
    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    observed = []
    monkeypatch.setattr(remote_service, "publish_authentication", observed.append)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)

    remote = approval_remote(SimpleNamespace(session=SimpleNamespace(headers={})))
    remote.auth_observation = AuthenticationObservation(AuthenticationState.WAITING, method="pairing")
    raised = (
        KeyboardInterrupt()
        if failure_kind == "CANCEL"
        else remote_service.RemoteError("Remote transport unavailable", failure_kind)
    )
    channel = socket_login(remote, [raised])

    expected_exception = KeyboardInterrupt if failure_kind == "CANCEL" else remote_service.RemoteError
    with pytest.raises(expected_exception):
        channel.wait_auth()

    payload = observed[-1].to_dict()
    assert payload["state"] == expected_state
    assert payload.get("failure") == expected_failure
    assert payload["method"] == "pairing"


@pytest.mark.parametrize("terminal", ["timed_out", "cancelled"])
def test_remote_login_preserves_its_session_bridges_terminal_result(monkeypatch, terminal):
    from unshackle.core.api.input_bridge import InputBridge
    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    bridge = InputBridge()
    waiting = AuthenticationObservation(AuthenticationState.WAITING, method="pairing")
    bridge.set_authentication_observation(waiting)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)

    if terminal == "timed_out":
        bridge.request_input = lambda prompt, qr=None: InputBridge.request_input(bridge, prompt, timeout=0)
    else:
        bridge.cancel()

    def ended() -> list[dict]:
        """The server fails the login once the client's answer reports that its user gave none."""
        _wait_for(lambda: (seen := bridge.get_authentication_observation()) is not None and seen.is_terminal)
        return [status("failed", error="no answer")]

    remote = approval_remote(SimpleNamespace(session=SimpleNamespace(headers={})), bridge)
    remote.auth_observation = waiting
    channel = socket_login(remote, [[{"type": "prompt", "id": "ask-1", "prompt": "Continue"}], ended])

    with pytest.raises(remote_service.RemoteError, match="auth failed"):
        channel.wait_auth()

    assert remote.auth_observation == bridge.get_authentication_observation()
    assert remote.auth_observation is not None
    assert remote.auth_observation.state.value == terminal


def test_reopening_a_session_clears_its_previous_authentication_result():
    from unshackle.core.api.input_bridge import InputBridge
    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    bridge = InputBridge()
    previous = AuthenticationObservation(AuthenticationState.AUTHENTICATED, method="pairing")
    bridge.set_authentication_observation(previous)
    remote = approval_remote(SimpleNamespace(), bridge)
    remote._segment_filters = {"track": object()}
    remote.auth_observation = previous
    remote.wait_for_server = lambda accepting: False

    assert remote.reopen() is False
    assert remote.auth_observation is None
    assert bridge.get_authentication_observation() is None


async def test_the_session_channel_relays_the_login_lifecycle_state():
    from unshackle.core import remote_channel
    from unshackle.core.api.input_bridge import InputBridge
    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    bridge = InputBridge()
    remote = approval_remote(SimpleNamespace(session=SimpleNamespace(headers={})), bridge)
    remote.service_tag = "EXAMPLE"
    messages = remote_channel.ServerMessages(remote)
    channel = remote_channel.WebSocketChannel(messages)

    await channel.receive(None, {"type": "authentication", "authentication": {"state": "waiting", "method": "pairing"}})
    assert bridge.get_authentication_observation() == AuthenticationObservation(
        AuthenticationState.WAITING, method="pairing"
    )

    await channel.receive(None, {"type": "authentication", "authentication": {"state": "waiting", "note": "private"}})
    assert channel.failure is not None
    assert channel.failure.message == "Remote auth returned an invalid authentication observation"


async def test_a_waiting_ask_is_never_prompted_twice_when_more_than_the_kept_answers_wait():
    """The server sends each waiting ask again after a reconnect; the client must not ask the user a second time."""
    from unshackle.core import remote_channel

    count = remote_channel.KEPT_ANSWERS + 6

    remote = approval_remote(SimpleNamespace(session=SimpleNamespace(headers={})))
    remote.service_tag = "EXAMPLE"
    messages = remote_channel.ServerMessages(remote)
    channel = remote_channel.WebSocketChannel(messages)
    asked: list[str] = []
    release = threading.Event()

    def ask_user(prompt: str, qr: object = None) -> str:
        asked.append(prompt)
        release.wait(5)
        return "1234"

    messages.ask_user = ask_user  # type: ignore[method-assign]
    asks = [{"type": "prompt", "id": f"ask-{n}", "prompt": f"Code {n}?"} for n in range(count)]
    try:
        for ask in asks + asks:
            await channel.receive(None, ask)  # type: ignore[arg-type]
        _wait_for(lambda: len(asked) >= count)
        time.sleep(0.1)
        assert sorted(asked) == sorted(f"Code {n}?" for n in range(count))
    finally:
        release.set()


def test_headless_remote_login_routes_approval_through_its_session_bridge(monkeypatch):
    from unshackle.core import remote_channel
    from unshackle.core.api.input_bridge import InputBridge

    bridge = InputBridge()
    monkeypatch.setattr(remote_channel, "show_approval", lambda *a, **k: pytest.fail("used shared console"))
    monkeypatch.setattr(remote_channel, "AUTH_POLL_INTERVAL", 0)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)

    def authenticated() -> list[dict]:
        assert bridge.get_pending_approval() == ApprovalNotice("Approve this device")
        return [status("authenticated")]

    steps = [[status("authenticating"), approval({"message": "Approve this device"})], authenticated]
    channel = socket_login(approval_remote(SimpleNamespace(session=SimpleNamespace(headers={})), bridge), steps)
    channel.wait_auth()

    assert bridge.get_pending_approval() is None
    assert channel.messages.approval is None


def _wait_for(condition) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


async def test_a_cleared_approval_takes_its_qr_out_of_the_remote_logins(monkeypatch):
    from unshackle.core import remote_channel

    remote = approval_remote(object())
    login = handlers.RemoteLogin("owner", "srv", "EXAMPLE", "show", remote)
    remote._input_bridge = login.bridge
    monkeypatch.setattr(handlers, "_remote_logins", {login.id: login})
    monkeypatch.setattr(handlers, "request_policy", lambda request: KeyPolicy({}))
    monkeypatch.setattr(handlers, "caller_key", lambda request: "owner")
    messages = remote_channel.ServerMessages(remote)

    async def listed() -> dict:
        return json.loads((await handlers.remote_logins_handler(None)).text)["logins"][0]

    messages.relay_approval({"message": "Scan to approve", "qr": "https://tv.example/scan"})
    shown = await listed()
    assert (shown["approval"]["qr"], shown["qr"]) == ("https://tv.example/scan", "https://tv.example/scan")
    messages.relay_approval(None)
    shown = await listed()
    assert (shown["approval"], shown["qr"]) == (None, None)


async def test_a_remote_login_prompt_waits_for_its_owners_answer(monkeypatch):
    import threading as th

    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    class Remote:
        auth_notice = None
        auth_qr = None

    login = handlers.RemoteLogin("owner", "srv", "OTHER", "show", Remote())
    login.bridge.set_authentication_observation(
        AuthenticationObservation(AuthenticationState.WAITING, method="pairing")
    )
    monkeypatch.setattr(handlers, "_remote_logins", {login.id: login})
    monkeypatch.setattr(handlers, "request_policy", lambda request: KeyPolicy({}))
    caller = {"key": "owner"}
    monkeypatch.setattr(handlers, "caller_key", lambda request: caller["key"])
    got = []
    asker = th.Thread(
        target=lambda: got.append(
            login.bridge.request_input("Enter the code sent to your email", qr="https://login.example/scan")
        )
    )
    asker.start()
    while login.bridge.get_pending_ask() is None:
        await asyncio.sleep(0.01)

    listed = json.loads((await handlers.remote_logins_handler(None)).text)["logins"]
    assert listed[0]["prompt"] == "Enter the code sent to your email"
    assert listed[0]["qr"] == "https://login.example/scan"
    assert listed[0]["authentication"] == {"state": "waiting", "method": "pairing"}

    caller["key"] = "someone-else"
    assert json.loads((await handlers.remote_logins_handler(None)).text)["logins"] == []
    with pytest.raises(APIError) as e:
        await handlers.remote_login_input_handler(login.id, {"response": "123456"}, None)
    assert e.value.error_code == APIErrorCode.NOT_FOUND

    caller["key"] = "owner"
    await handlers.remote_login_input_handler(login.id, {"response": "123456"}, None)
    asker.join(2)
    assert got == ["123456"] and login.bridge.get_pending_ask() is None
    with pytest.raises(APIError) as e:
        await handlers.remote_login_input_handler(login.id, {"response": "again"}, None)
    assert e.value.error_code == APIErrorCode.CONFLICT
