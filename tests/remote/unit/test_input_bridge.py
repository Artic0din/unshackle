"""Unit tests for unshackle.core.api.input_bridge.InputBridge."""

from __future__ import annotations

import asyncio
import threading
import time
from json import loads
from types import SimpleNamespace

import pytest

from unshackle.core.api.input_bridge import NO_USER_MESSAGE, InputBridge, NoUserBridge
from unshackle.core.approval import ApprovalNotice
from unshackle.core.authentication import AuthenticationObservation, AuthenticationState
from unshackle.core.remote_protocol import AuthStatus

pytestmark = pytest.mark.unit


def test_initial_status_is_authenticating() -> None:
    bridge = InputBridge()
    assert bridge.status is AuthStatus.AUTHENTICATING
    assert bridge.get_pending_prompt() is None


def test_submit_response_returns_false_when_no_prompt_pending() -> None:
    bridge = InputBridge()
    assert bridge.submit_response("foo") is False


def test_request_input_blocks_until_submit() -> None:
    bridge = InputBridge()
    result: list[str] = []

    def worker() -> None:
        result.append(bridge.request_input("OTP?", timeout=5))

    t = threading.Thread(target=worker)
    t.start()
    for _ in range(50):
        if bridge.get_pending_prompt() == "OTP?":
            break
        time.sleep(0.02)
    assert bridge.status is AuthStatus.PENDING_INPUT
    assert bridge.get_pending_prompt() == "OTP?"

    assert bridge.submit_response("123456") is True
    t.join(timeout=2)
    assert result == ["123456"]
    assert bridge.status is AuthStatus.AUTHENTICATING
    assert bridge.get_pending_prompt() is None


def test_request_input_times_out() -> None:
    bridge = InputBridge()
    with pytest.raises(TimeoutError, match="No client response"):
        bridge.request_input("hello", timeout=0.6)
    assert bridge.status is AuthStatus.AUTHENTICATING
    assert bridge.get_authentication_observation() == AuthenticationObservation(AuthenticationState.TIMED_OUT)


def test_a_prompt_after_a_timed_out_one_takes_its_answer() -> None:
    """A login that catches the timeout and asks again gets the answer through the prompt routes."""
    bridge = InputBridge()
    with pytest.raises(TimeoutError):
        bridge.request_input("Code?", timeout=0.01)
    offered = threading.Event()
    bridge.channel = SimpleNamespace(offer=lambda ask: offered.set() or False, attached=False)  # type: ignore[assignment]
    answers: list[str] = []
    worker = threading.Thread(target=lambda: answers.append(bridge.request_input("Code again?", timeout=5)))
    worker.start()
    assert offered.wait(5)
    assert bridge.status is AuthStatus.PENDING_INPUT
    assert bridge.submit_response("1234")
    worker.join(5)
    assert answers == ["1234"]


def test_cancel_before_request_raises_immediately() -> None:
    bridge = InputBridge()
    bridge.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        bridge.request_input("hello", timeout=5)
    assert bridge.status is AuthStatus.AUTHENTICATING  # ending a session leaves its login state as it was


def test_cancel_unblocks_pending_request() -> None:
    bridge = InputBridge()
    exc: list[Exception] = []

    def worker() -> None:
        try:
            bridge.request_input("OTP?", timeout=5)
        except RuntimeError as e:
            exc.append(e)

    t = threading.Thread(target=worker)
    t.start()
    for _ in range(50):
        if bridge.status is AuthStatus.PENDING_INPUT:
            break
        time.sleep(0.02)

    bridge.cancel()
    t.join(timeout=2)
    assert exc and isinstance(exc[0], RuntimeError)
    assert bridge.status is AuthStatus.AUTHENTICATING


def test_get_pending_prompt_returns_none_outside_pending_state() -> None:
    bridge = InputBridge()
    bridge.login_status = AuthStatus.AUTHENTICATED
    assert bridge.get_pending_prompt() is None


def test_login_status_setter() -> None:
    bridge = InputBridge()
    bridge.set_authentication_observation(AuthenticationObservation(AuthenticationState.RENEWING, method="pairing"))
    bridge.login_status = AuthStatus.AUTHENTICATED
    assert bridge.status is AuthStatus.AUTHENTICATED
    assert bridge.get_authentication_observation() == AuthenticationObservation(
        AuthenticationState.AUTHENTICATED,
        method="pairing",
    )


@pytest.mark.parametrize(
    "before, failure",
    [
        ("session_rejected", "authentication_rejected"),
        ("session_expired", "authentication_rejected"),
        ("renewing", "application"),
    ],
)
def test_a_failed_login_ends_its_observation_with_a_classified_failure(before: str, failure: str) -> None:
    bridge = InputBridge()
    bridge.set_authentication_observation(AuthenticationObservation(AuthenticationState(before), method="cookies"))
    bridge.login_status = AuthStatus.FAILED
    observation = bridge.get_authentication_observation()
    assert observation is not None
    assert observation.to_dict() == {"state": "error", "method": "cookies", "failure": failure}


def test_request_input_after_authentication_fails_fast() -> None:
    """The client stops polling for prompts once authenticated, so a later prompt must not wait for an answer."""
    bridge = InputBridge()
    bridge.login_status = AuthStatus.AUTHENTICATED
    with pytest.raises(RuntimeError, match="after authentication"):
        bridge.request_input("Pick a profile", timeout=5)
    assert bridge.status is AuthStatus.AUTHENTICATED


def test_approval_is_structured_and_cleared_on_terminal_state() -> None:
    bridge = InputBridge()
    approval = ApprovalNotice("Open the provider and enter the code")
    bridge.set_approval(approval)
    assert bridge.get_pending_approval() == approval

    bridge.login_status = AuthStatus.AUTHENTICATED
    assert bridge.get_pending_approval() is None


def test_cancel_clears_approval() -> None:
    bridge = InputBridge()
    bridge.set_approval(ApprovalNotice("Approve this device"))
    bridge.cancel()
    assert bridge.get_pending_approval() is None


def test_observation_after_authentication_replaces_the_final_one() -> None:
    """Services report mid-run recovery after login, so an authenticated session must still take it."""
    bridge = InputBridge()
    bridge.login_status = AuthStatus.AUTHENTICATED
    repairing = AuthenticationObservation(AuthenticationState.REPAIRING, method="pairing")

    bridge.set_authentication_observation(repairing)

    assert bridge.get_authentication_observation() == repairing
    assert bridge.status is AuthStatus.AUTHENTICATED


def test_approval_after_authentication_is_shown_and_cleared() -> None:
    bridge = InputBridge()
    bridge.login_status = AuthStatus.AUTHENTICATED
    approval = ApprovalNotice("Approve this device again")

    bridge.set_approval(approval)
    assert bridge.get_pending_approval() == approval

    bridge.set_approval(None)
    assert bridge.get_pending_approval() is None


@pytest.mark.parametrize("end", ["cancelled", "failed"])
def test_observation_and_approval_are_refused_once_the_session_has_ended(end: str) -> None:
    bridge = InputBridge()
    if end == "cancelled":
        bridge.cancel()
    else:
        bridge.login_status = AuthStatus.FAILED

    with pytest.raises(RuntimeError, match="no longer active"):
        bridge.set_authentication_observation(
            AuthenticationObservation(AuthenticationState.REPAIRING, method="pairing")
        )
    with pytest.raises(RuntimeError, match="no longer active"):
        bridge.set_approval(ApprovalNotice("Approve this device"))


def test_authentication_observation_is_owned_and_terminal_cleanup_is_classified() -> None:
    bridge = InputBridge()
    other = InputBridge()
    waiting = AuthenticationObservation(AuthenticationState.WAITING, method="pairing")
    bridge.set_authentication_observation(waiting)

    assert bridge.get_authentication_observation() == waiting
    assert other.get_authentication_observation() is None

    bridge.cancel()
    assert bridge.get_authentication_observation() == AuthenticationObservation(
        AuthenticationState.CANCELLED,
        method="pairing",
    )


def test_bridge_rejects_an_untyped_authentication_observation() -> None:
    with pytest.raises(TypeError, match="AuthenticationObservation"):
        InputBridge().set_authentication_observation({"state": "waiting"})  # type: ignore[arg-type]


def test_an_ended_session_refuses_a_new_approval() -> None:
    bridge = InputBridge()
    bridge.cancel()
    with pytest.raises(RuntimeError, match="no longer active"):
        bridge.set_approval(ApprovalNotice("Approve this device"))
    bridge.set_approval(None)


def test_no_user_bridge_refuses_an_approval() -> None:
    bridge = NoUserBridge()
    with pytest.raises(RuntimeError, match=NO_USER_MESSAGE):
        bridge.set_approval(ApprovalNotice("Approve this device"))
    bridge.set_approval(None)


def test_each_approval_change_goes_to_the_attached_channel() -> None:
    bridge = InputBridge()
    sent: list[ApprovalNotice | None] = []
    bridge.channel = SimpleNamespace(approval=sent.append, authentication=lambda observation: None)  # type: ignore[assignment]
    approval = ApprovalNotice("Approve this device", code="AB")

    bridge.set_approval(approval)
    bridge.set_approval(approval)
    bridge.login_status = AuthStatus.AUTHENTICATED

    assert sent == [approval, None]


def test_each_authentication_change_goes_to_the_attached_channel() -> None:
    bridge = InputBridge()
    sent: list[AuthenticationObservation | None] = []
    bridge.channel = SimpleNamespace(approval=lambda approval: None, authentication=sent.append)  # type: ignore[assignment]
    waiting = AuthenticationObservation(AuthenticationState.WAITING, method="pairing")

    bridge.set_authentication_observation(waiting)
    bridge.set_authentication_observation(waiting)
    bridge.login_status = AuthStatus.AUTHENTICATED

    assert sent == [waiting, AuthenticationObservation(AuthenticationState.AUTHENTICATED, method="pairing")]


async def test_prompt_handler_returns_session_owned_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.api import handlers

    bridge = InputBridge()
    bridge.set_approval(ApprovalNotice("Approve this device"))
    session = SimpleNamespace(input_bridge=bridge, auth_status=AuthStatus.AUTHENTICATING, auth_error=None)

    async def get_session(session_id: str, request=None):
        assert session_id == "session-a"
        return session

    monkeypatch.setattr(handlers, "get_validated_session", get_session)
    response = await handlers.session_prompt_get_handler("session-a")
    assert loads(response.text) == {
        "status": "authenticating",
        "approval": {"message": "Approve this device"},
    }


async def test_prompt_handler_returns_the_approval_of_an_authenticated_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A service can ask for a device approval after login, which the polling client must still see."""
    from unshackle.core.api import handlers

    bridge = InputBridge()
    bridge.login_status = AuthStatus.AUTHENTICATED
    bridge.set_approval(ApprovalNotice("Approve this device again"))
    session = SimpleNamespace(input_bridge=bridge, auth_status=AuthStatus.AUTHENTICATED, auth_error=None)

    async def get_session(session_id: str, request=None):
        return session

    monkeypatch.setattr(handlers, "get_validated_session", get_session)
    response = await handlers.session_prompt_get_handler("session-a")
    assert loads(response.text)["approval"] == {"message": "Approve this device again"}

    bridge.set_approval(None)
    response = await handlers.session_prompt_get_handler("session-a")
    assert "approval" not in loads(response.text)


async def test_prompt_handler_returns_only_the_session_owned_authentication_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unshackle.core.api import handlers

    bridge = InputBridge()
    bridge.set_authentication_observation(
        AuthenticationObservation(AuthenticationState.SESSION_PRESENT, method="cookies")
    )
    session = SimpleNamespace(input_bridge=bridge, auth_status=AuthStatus.AUTHENTICATING, auth_error=None)

    async def get_session(session_id: str, request=None):
        assert session_id == "session-a"
        return session

    monkeypatch.setattr(handlers, "get_validated_session", get_session)
    response = await handlers.session_prompt_get_handler("session-a")
    assert loads(response.text) == {
        "status": "authenticating",
        "authentication": {"state": "session_present", "method": "cookies"},
    }


def test_bridge_rejects_untyped_approval() -> None:
    bridge = InputBridge()
    with pytest.raises(TypeError, match="^Expected an ApprovalNotice$"):
        bridge.set_approval({"message": "Pair"})  # type: ignore[arg-type]
    assert bridge.get_pending_approval() is None


def test_approval_serializer_checks_bridge_payloads() -> None:
    from unshackle.core.api import handlers

    assert handlers.serialize_approval({"message": "Pair", "code": " AB "}) == {"message": "Pair", "code": "AB"}
    with pytest.raises(handlers.APIError, match="Invalid approval payload"):
        handlers.serialize_approval({})


def polled_session(monkeypatch: pytest.MonkeyPatch, bridge: InputBridge) -> None:
    """Serve *bridge* as the remote session that the prompt routes find."""
    from unshackle.core.api import handlers

    session = SimpleNamespace(input_bridge=bridge, auth_status=AuthStatus.AUTHENTICATING, auth_error=None)

    async def get_session(session_id: str, request=None):
        return session

    monkeypatch.setattr(handlers, "get_validated_session", get_session)


async def poll_until(condition) -> dict:
    """The first prompt route reply that *condition* accepts."""
    from unshackle.core.api import handlers

    for _ in range(250):
        reply = loads((await handlers.session_prompt_get_handler("session-a")).text)
        if condition(reply):
            return reply
        await asyncio.sleep(0.02)
    raise AssertionError("the prompt route never gave the reply")


def in_thread(call) -> tuple[threading.Thread, list]:
    out: list = []

    def run() -> None:
        try:
            out.append(call())
        except Exception as e:
            out.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


async def test_a_cdm_answer_with_its_ask_id_wakes_the_cdm_caller_and_not_an_older_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unshackle.core.api import handlers

    bridge = InputBridge()
    polled_session(monkeypatch, bridge)
    prompt_thread, prompt_out = in_thread(lambda: bridge.request_input("Code?", timeout=5))
    prompt = await poll_until(lambda r: r.get("prompt") == "Code?")
    cdm_thread, cdm_out = in_thread(lambda: bridge.request_cdm({"op": "close"}, timeout=5, pickup=5))
    call = await poll_until(lambda r: "cdm_call" in r)
    assert call["ask_id"] != prompt["ask_id"]

    await handlers.session_prompt_post_handler({"response": '{"ok": 1}', "ask_id": call["ask_id"]}, "session-a")
    cdm_thread.join(5)
    assert cdm_out == [{"ok": 1}]
    assert bridge.status is AuthStatus.PENDING_INPUT
    assert (await poll_until(lambda r: True)) == {
        "status": "pending_input",
        "prompt": "Code?",
        "ask_id": prompt["ask_id"],
    }

    await handlers.session_prompt_post_handler({"response": "1234", "ask_id": prompt["ask_id"]}, "session-a")
    prompt_thread.join(5)
    assert prompt_out == ["1234"]


async def test_an_answer_without_an_ask_id_goes_to_the_oldest_served_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """An older client sends no ask id, and answers the prompt a CDM reply showed it."""
    from unshackle.core.api import handlers

    bridge = InputBridge()
    polled_session(monkeypatch, bridge)
    prompt_thread, prompt_out = in_thread(lambda: bridge.request_input("Code?", timeout=5))
    await poll_until(lambda r: r.get("prompt") == "Code?")
    cdm_thread, cdm_out = in_thread(lambda: bridge.request_cdm({"op": "close"}, timeout=0.5, pickup=5))
    assert (await poll_until(lambda r: "cdm_call" in r))["prompt"] == "Code?"

    await handlers.session_prompt_post_handler({"response": "1234"}, "session-a")
    prompt_thread.join(5)
    assert prompt_out == ["1234"]
    cdm_thread.join(5)
    assert isinstance(cdm_out[0], TimeoutError)


@pytest.mark.parametrize("ask_id", ["0" * 32, 7])
async def test_an_answer_for_no_waiting_ask_is_refused(monkeypatch: pytest.MonkeyPatch, ask_id: object) -> None:
    from unshackle.core.api import handlers
    from unshackle.core.api.errors import APIError
    from unshackle.core.remote_protocol import APIErrorCode

    bridge = InputBridge()
    polled_session(monkeypatch, bridge)
    prompt_thread, prompt_out = in_thread(lambda: bridge.request_input("Code?", timeout=5))
    await poll_until(lambda r: r.get("prompt") == "Code?")

    with pytest.raises(APIError) as caught:
        await handlers.session_prompt_post_handler({"response": "1234", "ask_id": ask_id}, "session-a")  # type: ignore[typeddict-item]
    assert caught.value.error_code == APIErrorCode.INVALID_INPUT
    assert bridge.status is AuthStatus.PENDING_INPUT
    bridge.cancel()
    prompt_thread.join(5)
