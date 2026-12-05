import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable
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


async def test_concurrent_leases_share_one_session(pool):
    leases = await asyncio.gather(*(lease(DATA, wanted=f"S01E0{i}") for i in range(1, 7)))

    assert pool == ["show"]
    assert len({id(x.service) for x in leases}) == 1
    for x in leases:
        await handlers.release_remote_service(x)
    assert not leases[0].service.closed and handlers._remote_pool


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


async def test_client_region_splits_the_pool(pool):
    us = await lease(DATA, client_region="us")
    gb = await lease(DATA, client_region="gb")
    assert us.service is not gb.service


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


def test_a_service_option_named_like_a_dl_value_passes_only_nested():
    info = {"cli_params": [{"kind": "option", "name": "profile"}]}
    assert remote_service.remote_service_params(info, {"service_params": {"profile": "QC"}}) == {"profile": "QC"}
    assert remote_service.remote_service_params(info, {"profile": "QC"}) == {}


def test_remote_error_carries_its_reason_and_exits_a_cli_run():
    err = remote_service.RemoteError("Server error [SESSION_NOT_FOUND]: gone", "SESSION_NOT_FOUND")
    assert isinstance(err, SystemExit) and err.code == 1 and err.kind == "SESSION_NOT_FOUND"
    assert err.session_broke
    assert not remote_service.RemoteError("Server error [NOT_FOUND]: no title", "NOT_FOUND").session_broke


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


def test_a_quiet_remote_login_shows_its_last_server_lines_as_a_notice(monkeypatch):
    import logging

    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_notice", lambda message, qr=None: shown.append(message))
    monkeypatch.setattr(remote_channel, "AUTH_POLL_INTERVAL", 0)
    logs = iter([["+ IP Region: CA"], ["+ Open URL: https://example.test/start\n+ Enter pair code: 9835-2503"], []])
    statuses = iter(["authenticating", "authenticating", "authenticating", "authenticated"])

    class Client:
        def get(self, endpoint):
            return {"status": next(statuses)}

        def get_optional(self, endpoint):
            batch = next(logs, [])
            first = remote.seq + 1
            remote.seq += len(batch)
            records = [{"seq": first + i, "level": "INFO", "message": m} for i, m in enumerate(batch)]
            return {"logs": records, "last_seq": remote.seq}

    remote = object.__new__(remote_service.RemoteService)
    remote.seq = 0
    remote.client, remote.auth_notice, remote.auth_qr = Client(), None, None
    hold_session(remote)
    remote.log = logging.getLogger("test")
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)

    remote_channel.PollingChannel(remote_channel.ServerMessages(remote)).wait_auth()
    # silent while the remote was still logging; the pair code once it went quiet; cleared when done
    assert shown == ["+ IP Region: CA\n+ Open URL: https://example.test/start\n+ Enter pair code: 9835-2503", None]
    assert remote.auth_notice is None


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


@pytest.mark.parametrize("outcome", ["authenticated", "failed", "invalid", "timeout", "cancelled"])
def test_remote_login_shows_structured_approval_instead_of_server_logs(monkeypatch, outcome):
    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_approval", lambda approval, owner=None: shown.append(approval))
    monkeypatch.setattr(remote_channel, "AUTH_POLL_INTERVAL", 0)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)
    clock = [0.0]
    monkeypatch.setattr(remote_channel, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Client:
        polls = 0

        def get(self, endpoint):
            self.polls += 1
            clock[0] += 1
            if self.polls == 1:
                return {"status": "authenticating", "approval": PAIRING_NOTICE.to_dict()}
            if outcome == "cancelled":
                raise KeyboardInterrupt
            if outcome == "invalid":
                return {"status": "authenticating", "approval": {"message": "Pair", "extra": "private-fixture"}}
            if outcome == "timeout":
                return {"status": "authenticating", "approval": PAIRING_NOTICE.to_dict()}
            return {"status": outcome}

        def get_optional(self, endpoint):
            return {"logs": [], "last_seq": 0}

    remote = approval_remote(Client())
    channel = remote_channel.PollingChannel(remote_channel.ServerMessages(remote))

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
    responses = iter(
        [
            {
                "status": "authenticating",
                "authentication": {"state": "session_present", "method": "pairing"},
            },
            {
                "status": "authenticated",
                "authentication": {"state": "authenticated", "method": "pairing"},
            },
        ]
    )

    class Client:
        def get(self, endpoint):
            return next(responses)

        def get_optional(self, endpoint):
            return {"logs": [], "last_seq": 0}

    remote = approval_remote(Client())
    remote_channel.PollingChannel(remote_channel.ServerMessages(remote)).wait_auth()

    assert observed == [
        AuthenticationObservation(AuthenticationState.SESSION_PRESENT, method="pairing"),
        AuthenticationObservation(AuthenticationState.AUTHENTICATED, method="pairing"),
    ]


def test_remote_login_rejects_unstructured_authentication_observation_without_echoing_it(monkeypatch):
    from unshackle.core import remote_channel

    monkeypatch.setattr(remote_service, "publish_authentication", lambda observation: None)
    monkeypatch.setattr(remote_channel, "AUTH_POLL_INTERVAL", 0)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)

    class Client:
        def get(self, endpoint):
            return {
                "status": "authenticating",
                "authentication": {"state": "waiting", "message": "private material"},
            }

        def get_optional(self, endpoint):
            return {"logs": [], "last_seq": 0}

    channel = remote_channel.PollingChannel(remote_channel.ServerMessages(approval_remote(Client())))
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
    from unshackle.core import remote_channel
    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    observed = []
    monkeypatch.setattr(remote_service, "publish_authentication", observed.append)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)

    class Client:
        def get(self, endpoint):
            if failure_kind == "CANCEL":
                raise KeyboardInterrupt
            raise remote_service.RemoteError("Remote transport unavailable", failure_kind)

        def get_optional(self, endpoint):
            return {"logs": [], "last_seq": 0}

    remote = approval_remote(Client())
    remote.auth_observation = AuthenticationObservation(AuthenticationState.WAITING, method="pairing")
    channel = remote_channel.PollingChannel(remote_channel.ServerMessages(remote))

    expected_exception = KeyboardInterrupt if failure_kind == "CANCEL" else remote_service.RemoteError
    with pytest.raises(expected_exception):
        channel.wait_auth()

    payload = observed[-1].to_dict()
    assert payload["state"] == expected_state
    assert payload.get("failure") == expected_failure
    assert payload["method"] == "pairing"


@pytest.mark.parametrize("terminal", ["timed_out", "cancelled"])
def test_remote_login_preserves_its_session_bridges_terminal_result(monkeypatch, terminal):
    from unshackle.core import remote_channel
    from unshackle.core.api.input_bridge import InputBridge
    from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

    bridge = InputBridge()
    waiting = AuthenticationObservation(AuthenticationState.WAITING, method="pairing")
    bridge.set_authentication_observation(waiting)
    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", None)

    if terminal == "timed_out":
        bridge.request_input = lambda prompt, qr=None: InputBridge.request_input(bridge, prompt, timeout=0)
        expected_exception = TimeoutError
    else:
        bridge.cancel()
        expected_exception = RuntimeError

    class Client:
        def get(self, endpoint):
            return {"status": "pending_input", "prompt": "Continue"}

        def get_optional(self, endpoint):
            return {"logs": [], "last_seq": 0}

    remote = approval_remote(Client(), bridge)
    remote.auth_observation = waiting
    channel = remote_channel.PollingChannel(remote_channel.ServerMessages(remote))

    with pytest.raises(expected_exception):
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
    channel = remote_channel.WebSocketChannel(messages, remote_channel.PollingChannel(messages))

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
    channel = remote_channel.WebSocketChannel(messages, remote_channel.PollingChannel(messages))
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

    class Client:
        calls = 0

        def get(self, endpoint):
            self.calls += 1
            if self.calls == 1:
                return {"status": "authenticating", "approval": {"message": "Approve this device"}}
            assert bridge.get_pending_approval() == ApprovalNotice("Approve this device")
            return {"status": "authenticated"}

        def get_optional(self, endpoint):
            return {"logs": [], "last_seq": 0}

    channel = remote_channel.PollingChannel(remote_channel.ServerMessages(approval_remote(Client(), bridge)))
    channel.wait_auth()

    assert bridge.get_pending_approval() is None
    assert channel.messages.approval is None


AGAIN = ApprovalNotice("Approve this device again")
AGAIN_REPLY = {"status": "authenticated", "approval": {"message": "Approve this device again"}}


class _PollsThenStops:
    """A stop event that lets the poller run a fixed number of polls."""

    def __init__(self, polls: int) -> None:
        self.polls = polls

    def wait(self, interval: float) -> bool:
        self.polls -= 1
        return self.polls < 0

    def is_set(self) -> bool:
        return False


class _PromptServer:
    """The prompt replies of an authenticated remote session; the poll numbered *held* waits for the test."""

    def __init__(self, reply: Callable[[int], dict], held: int = 0) -> None:
        self.reply, self.held, self.polls = reply, held, 0
        self.lock = threading.Lock()
        self.holding, self.release = threading.Event(), threading.Event()
        self.answers: list[dict] = []

    def probe(self, endpoint: str) -> dict:
        with self.lock:
            self.polls += 1
            number = self.polls
        if number == self.held:
            self.holding.set()
            assert self.release.wait(5)
        return self.reply(number)

    def post(self, endpoint: str, body: dict) -> None:
        self.answers.append(body)


def _post_login_channel(monkeypatch, server, bridge=None, local_cdm=None):
    from unshackle.core import remote_channel

    monkeypatch.setattr(remote_service.RemoteService, "local_cdm", local_cdm)
    remote = approval_remote(server, bridge)
    remote.service_tag = "EXAMPLE"
    return remote_channel.PollingChannel(remote_channel.ServerMessages(remote))


def _replies(*replies: dict) -> Callable[[int], dict]:
    return lambda number: replies[number - 1]


def _run_polls(channel, polls: int) -> None:
    stop = channel.cdm_stop = _PollsThenStops(polls)
    channel.poll_cdm_calls(stop, 0)


def _request(channel):
    """Run one request through the channel's in_flight hook until the test sets the returned event."""
    from unshackle.core.remote_protocol import TITLES_ROUTE

    entered, done = threading.Event(), threading.Event()

    def run() -> None:
        with channel.in_flight(channel.messages.route(TITLES_ROUTE)):
            entered.set()
            assert done.wait(5)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert entered.wait(5)
    return thread, done


def _wait_for(condition) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _pollers() -> int:
    return len([t for t in threading.enumerate() if t.name == "EXAMPLE-cdm"])


@pytest.mark.parametrize(("reply", "sent"), [({"ask_id": "a1"}, {"ask_id": "a1"}), ({}, {})])
def test_the_poller_answers_a_cdm_call_with_the_ask_id_it_came_with(monkeypatch, reply, sent):
    """The server routes the answer by its ask id; an older server sends none, and the answer carries none."""
    call = {"status": "authenticated", "cdm_call": {"op": "close", "session": "s1"}, **reply}
    server = _PromptServer(_replies(call))
    channel = _post_login_channel(monkeypatch, server)

    _run_polls(channel, 1)

    assert server.answers == [{"response": json.dumps({"error": "no local CDM is loaded"}), **sent}]


def test_the_login_poller_answers_a_prompt_with_its_ask_id(monkeypatch):
    server = _PromptServer(_replies({"status": "pending_input", "prompt": "Code?", "ask_id": "a2"}))
    server.get = server.probe  # type: ignore[attr-defined]
    channel = _post_login_channel(monkeypatch, server)
    monkeypatch.setattr(channel, "drain_logs", lambda: None)
    monkeypatch.setattr(channel.messages, "ask_user", lambda prompt, qr=None: "1234")

    assert channel.auth_step() is False

    assert server.answers == [{"response": "1234", "ask_id": "a2"}]


def test_a_post_login_approval_is_shown_and_cleared_while_requests_run(monkeypatch):
    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_approval", lambda approval, owner=None: shown.append(approval))
    replies = _replies({"status": "authenticated"}, AGAIN_REPLY, AGAIN_REPLY, {"status": "authenticated"})
    channel = _post_login_channel(monkeypatch, _PromptServer(replies))

    _run_polls(channel, 4)

    assert shown == [AGAIN, None]
    assert channel.messages.approval is None


def test_a_post_login_approval_is_cleared_when_the_last_request_ends(monkeypatch):
    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_approval", lambda approval, owner=None: shown.append(approval))
    channel = _post_login_channel(monkeypatch, _PromptServer(_replies(AGAIN_REPLY)))

    _run_polls(channel, 1)

    assert shown == [AGAIN, None]
    assert channel.messages.approval is None


def test_a_replaced_poller_leaves_its_approval_to_the_next_one(monkeypatch):
    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_approval", lambda approval, owner=None: shown.append(approval))
    channel = _post_login_channel(monkeypatch, _PromptServer(_replies(AGAIN_REPLY)))
    stop = _PollsThenStops(1)
    channel.cdm_stop = threading.Event()  # the next request's poller

    channel.poll_cdm_calls(stop, 0)

    assert shown == [AGAIN]


def test_a_post_login_approval_reaches_a_headless_sessions_bridge(monkeypatch):
    from unshackle.core import remote_channel
    from unshackle.core.api.input_bridge import InputBridge

    monkeypatch.setattr(remote_channel, "show_approval", lambda *a, **k: pytest.fail("used shared console"))
    bridge = InputBridge()
    seen = []
    real_set = bridge.set_approval
    bridge.set_approval = lambda approval: (seen.append(approval), real_set(approval))
    channel = _post_login_channel(monkeypatch, _PromptServer(_replies(AGAIN_REPLY)), bridge)

    _run_polls(channel, 1)

    assert seen == [AGAIN, None]
    assert bridge.get_pending_approval() is None


def test_an_invalid_post_login_approval_does_not_stop_the_poller(monkeypatch):
    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_approval", lambda approval, owner=None: shown.append(approval))
    replies = _replies({"status": "authenticated", "approval": {"message": ""}}, AGAIN_REPLY)
    channel = _post_login_channel(monkeypatch, _PromptServer(replies))

    _run_polls(channel, 2)

    assert shown == [AGAIN, None]


def test_a_bridge_with_no_user_does_not_stop_the_poller(monkeypatch):
    """A serve relaying a request with no user refuses the approval; CDM calls of the request must still be answered."""
    from unshackle.core.api.input_bridge import NoUserBridge

    server = _PromptServer(_replies(AGAIN_REPLY, {"status": "authenticated"}))
    channel = _post_login_channel(monkeypatch, server, NoUserBridge())

    _run_polls(channel, 2)

    assert server.polls == 2


def test_a_session_without_a_local_cdm_shows_a_post_login_approval_during_a_request(monkeypatch):
    from unshackle.core import remote_channel

    shown = []
    monkeypatch.setattr(remote_channel, "show_approval", lambda approval, owner=None: shown.append(approval))
    monkeypatch.setattr(remote_channel, "APPROVAL_POLL_INTERVAL", 0.01)
    channel = _post_login_channel(monkeypatch, _PromptServer(lambda number: AGAIN_REPLY))

    request, done = _request(channel)
    _wait_for(lambda: shown)
    done.set()
    request.join(5)
    _wait_for(lambda: shown[-1:] == [None])

    assert shown == [AGAIN, None]


def test_the_next_request_answers_a_cdm_call_while_the_previous_poll_is_still_running(monkeypatch):
    from unshackle.core import remote_channel

    monkeypatch.setattr(remote_channel, "CDM_POLL_INTERVAL", 0.01)
    call = {"status": "pending_input", "cdm_call": {"op": "unknown"}}
    server = _PromptServer(lambda number: call if number > 1 else AGAIN_REPLY, held=1)
    channel = _post_login_channel(monkeypatch, server, local_cdm=SimpleNamespace(is_playready=False))

    first, first_done = _request(channel)
    assert server.holding.wait(5)
    first_done.set()
    first.join(5)

    second, second_done = _request(channel)
    _wait_for(lambda: server.answers)  # the first poll is still inside its GET
    server.release.set()
    second_done.set()
    second.join(5)

    assert server.answers[0] == {"response": json.dumps({"error": "unknown CDM call 'unknown'"})}


def test_a_cdm_call_that_arrives_after_the_last_request_ends_is_refused(monkeypatch):
    from unshackle.core import remote_channel

    monkeypatch.setattr(remote_channel, "CDM_POLL_INTERVAL", 0.01)
    opened: list[bytes] = []
    cdm = SimpleNamespace(is_playready=False, open=lambda: opened.append(b"sid") or b"sid", close=lambda sid: None)
    call = {"status": "pending_input", "cdm_call": {"op": "challenge", "drm": "widevine", "init_data": "AAAA"}}
    server = _PromptServer(lambda number: call, held=1)
    channel = _post_login_channel(monkeypatch, server, local_cdm=cdm)

    request, done = _request(channel)
    assert server.holding.wait(5)
    done.set()
    request.join(5)  # the request's cleanup has stopped the poller and closed its CDM sessions
    server.release.set()
    _wait_for(lambda: _pollers() == 0)

    assert server.answers == [{"response": json.dumps({"error": "the CDM poller has stopped"})}]
    assert opened == []
    assert channel.messages.cdm_sessions == {}


def test_a_stopped_poller_still_answers_a_cdm_call_while_the_next_request_runs(monkeypatch):
    """The next request's cleanup closes the session the call opens, so the call is answered, not refused."""
    from unshackle.core import remote_channel

    monkeypatch.setattr(remote_channel, "CDM_POLL_INTERVAL", 0.01)
    call = {"status": "pending_input", "cdm_call": {"op": "unknown"}}
    server = _PromptServer(lambda number: call if number == 1 else {"status": "authenticated"}, held=1)
    channel = _post_login_channel(monkeypatch, server, local_cdm=SimpleNamespace(is_playready=False))

    first, first_done = _request(channel)
    assert server.holding.wait(5)
    first_done.set()
    first.join(5)
    second, second_done = _request(channel)
    server.release.set()
    _wait_for(lambda: server.answers)
    second_done.set()
    second.join(5)

    assert server.answers == [{"response": json.dumps({"error": "unknown CDM call 'unknown'"})}]


class _FakeLive:
    def __init__(self, renderable, **kwargs):
        self.running = False

    def start(self):
        self.running = True

    def update(self, renderable, refresh=False):
        pass

    def stop(self):
        self.running = False


@pytest.fixture
def terminal_console(monkeypatch):
    from unshackle.core import console as console_module

    monkeypatch.setattr(console_module, "console", SimpleNamespace(is_terminal=True))
    monkeypatch.setattr(console_module, "SyncLive", _FakeLive)
    monkeypatch.setattr(console_module, "_approval_handler", None)
    monkeypatch.setattr(console_module, "_approval_live", None)
    monkeypatch.setattr(console_module, "_approval_renderables", {})
    return console_module


def _overlapping_requests(channel, server, between: Callable[[], bool]):
    """End a request while its poll is held, start the next, and release the held poll once *between* holds.

    Returns the still-running second request for `_end_request`.
    """
    first, first_done = _request(channel)
    assert server.holding.wait(5)
    first_done.set()
    first.join(5)
    second = _request(channel)
    _wait_for(between)
    server.release.set()
    _wait_for(lambda: _pollers() == 1)  # the first poller has exited
    return second


def _end_request(request) -> None:
    thread, done = request
    done.set()
    thread.join(5)
    _wait_for(lambda: _pollers() == 0)


def test_a_delayed_prompt_response_does_not_clear_the_next_requests_approval_notice(monkeypatch, terminal_console):
    from unshackle.core import remote_channel

    monkeypatch.setattr(remote_channel, "CDM_POLL_INTERVAL", 0.01)
    server = _PromptServer(lambda number: AGAIN_REPLY, held=1)
    channel = _post_login_channel(monkeypatch, server, local_cdm=SimpleNamespace(is_playready=False))

    second = _overlapping_requests(
        channel, server, lambda: server.polls >= 2 and terminal_console._approval_renderables
    )

    assert len(terminal_console._approval_renderables) == 1
    _end_request(second)
    assert terminal_console._approval_renderables == {}
    assert terminal_console._approval_live is None


def test_a_delayed_prompt_response_does_not_clear_the_next_requests_headless_approval(monkeypatch):
    from unshackle.core import remote_channel
    from unshackle.core.api.input_bridge import InputBridge

    monkeypatch.setattr(remote_channel, "CDM_POLL_INTERVAL", 0.01)
    bridge = InputBridge()
    server = _PromptServer(lambda number: AGAIN_REPLY, held=1)
    channel = _post_login_channel(monkeypatch, server, bridge, local_cdm=SimpleNamespace(is_playready=False))

    second = _overlapping_requests(channel, server, lambda: bridge.get_pending_approval() is not None)

    assert bridge.get_pending_approval() == AGAIN
    _end_request(second)
    assert bridge.get_pending_approval() is None


def test_a_predecessors_second_prompt_response_does_not_clear_an_approval_the_next_poller_already_fetched(
    monkeypatch,
):
    from unshackle.core import remote_channel
    from unshackle.core.api.input_bridge import InputBridge

    monkeypatch.setattr(remote_channel, "CDM_POLL_INTERVAL", 0.01)
    bridge = InputBridge()
    server = _PromptServer(lambda number: AGAIN_REPLY, held=2)
    channel = _post_login_channel(monkeypatch, server, bridge, local_cdm=SimpleNamespace(is_playready=False))

    second = _overlapping_requests(channel, server, lambda: server.polls >= 3)

    assert bridge.get_pending_approval() == AGAIN
    _end_request(second)
    assert bridge.get_pending_approval() is None


def test_a_predecessors_cleanup_does_not_clear_the_next_pollers_approval_in_a_download_worker(monkeypatch):
    import os

    from unshackle.core import remote_channel
    from unshackle.core.api import download_worker
    from unshackle.core.console import set_approval_handler, set_authentication_handler, set_prompt_handler

    monkeypatch.setattr(remote_channel, "CDM_POLL_INTERVAL", 0.01)
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: read_fd))
    updates = []
    server = _PromptServer(lambda number: AGAIN_REPLY, held=2)
    channel = _post_login_channel(monkeypatch, server, local_cdm=SimpleNamespace(is_playready=False))
    download_worker.relay_prompts(updates.append)
    try:
        second = _overlapping_requests(channel, server, lambda: server.polls >= 3)

        assert {"approval": None} not in updates
        _end_request(second)
        assert updates == [{"approval": {"message": "Approve this device again"}}, {"approval": None}]
    finally:
        set_prompt_handler(None)
        set_approval_handler(None)
        set_authentication_handler(None)
        os.close(write_fd)


def test_a_session_without_a_local_cdm_leaves_the_prompt_endpoint_alone_while_nothing_is_pending(monkeypatch):
    server = _PromptServer(lambda number: {"status": "authenticated"})
    channel = _post_login_channel(monkeypatch, server)

    request, done = _request(channel)
    time.sleep(0.8)  # a poll every 0.5 s would have made a GET by now
    done.set()
    request.join(5)

    assert server.polls == 0


def test_a_session_with_a_local_cdm_still_polls_for_cdm_calls_every_half_second(monkeypatch):
    server = _PromptServer(lambda number: {"status": "authenticated"})
    channel = _post_login_channel(monkeypatch, server, local_cdm=SimpleNamespace(is_playready=False))

    request, done = _request(channel)
    _wait_for(lambda: server.polls >= 1)
    done.set()
    request.join(5)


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
    while login.bridge.get_pending_prompt() is None:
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
    assert got == ["123456"] and login.bridge.get_pending_prompt() is None
    with pytest.raises(APIError) as e:
        await handlers.remote_login_input_handler(login.id, {"response": "again"}, None)
    assert e.value.error_code == APIErrorCode.CONFLICT
