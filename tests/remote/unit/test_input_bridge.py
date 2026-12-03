"""Unit tests for unshackle.core.api.input_bridge.InputBridge."""

from __future__ import annotations

import threading
import time
from json import loads
from pathlib import Path
from types import SimpleNamespace

import pytest
from filelock import FileLock

from unshackle.core.api.input_bridge import NO_USER_MESSAGE, AuthStatus, InputBridge, NoUserBridge
from unshackle.core.approval import ApprovalNotice
from unshackle.core.authentication import AuthenticationObservation, AuthenticationState

pytestmark = pytest.mark.unit


def test_no_user_request_can_acquire_a_free_session_lock(tmp_path: Path) -> None:
    bridge = NoUserBridge()
    lock = FileLock(tmp_path / "session.lock", timeout=0)

    bridge.ensure_active()
    with lock:
        assert lock.is_locked


def test_interactive_bridge_stops_after_cancellation() -> None:
    bridge = InputBridge()
    bridge.cancel()

    with pytest.raises(RuntimeError, match="Session was cancelled"):
        bridge.ensure_active()


def test_no_user_bridge_refuses_steps_that_require_the_user() -> None:
    bridge = NoUserBridge()

    with pytest.raises(RuntimeError, match=NO_USER_MESSAGE):
        bridge.request_input("OTP?")
    with pytest.raises(RuntimeError, match=NO_USER_MESSAGE):
        bridge.set_approval(ApprovalNotice("Approve this device"))
    bridge.set_approval(None)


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
    assert bridge.status is AuthStatus.FAILED
    assert bridge.get_authentication_observation() == AuthenticationObservation(AuthenticationState.TIMED_OUT)


def test_cancel_before_request_raises_immediately() -> None:
    bridge = InputBridge()
    bridge.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        bridge.request_input("hello", timeout=5)
    assert bridge.status is AuthStatus.FAILED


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
    assert bridge.status is AuthStatus.FAILED


def test_get_pending_prompt_returns_none_outside_pending_state() -> None:
    bridge = InputBridge()
    bridge.status = AuthStatus.AUTHENTICATED
    assert bridge.get_pending_prompt() is None


def test_status_setter() -> None:
    bridge = InputBridge()
    bridge.set_authentication_observation(AuthenticationObservation(AuthenticationState.RENEWING, method="pairing"))
    bridge.status = AuthStatus.AUTHENTICATED
    assert bridge.status is AuthStatus.AUTHENTICATED
    assert bridge.get_authentication_observation() == AuthenticationObservation(
        AuthenticationState.AUTHENTICATED,
        method="pairing",
    )


def test_approval_is_structured_and_cleared_on_terminal_state() -> None:
    bridge = InputBridge()
    approval = ApprovalNotice("Open the provider and enter the code")
    bridge.set_approval(approval)
    assert bridge.get_pending_approval() == approval

    bridge.status = AuthStatus.AUTHENTICATED
    assert bridge.get_pending_approval() is None


def test_cancel_clears_approval() -> None:
    bridge = InputBridge()
    bridge.set_approval(ApprovalNotice("Approve this device"))
    bridge.cancel()
    assert bridge.get_pending_approval() is None


def test_observation_after_authentication_replaces_the_final_one() -> None:
    """Services report mid-run recovery after login, so an authenticated session must still take it."""
    bridge = InputBridge()
    bridge.status = AuthStatus.AUTHENTICATED
    repairing = AuthenticationObservation(AuthenticationState.REPAIRING, method="pairing")

    bridge.set_authentication_observation(repairing)

    assert bridge.get_authentication_observation() == repairing
    assert bridge.status is AuthStatus.AUTHENTICATED


def test_approval_after_authentication_is_shown_and_cleared() -> None:
    bridge = InputBridge()
    bridge.status = AuthStatus.AUTHENTICATED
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
        bridge.status = AuthStatus.FAILED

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


def test_request_input_after_authentication_fails_fast() -> None:
    """The client stops polling for prompts once authenticated, so a later prompt must not wait for an answer."""
    bridge = InputBridge()
    bridge.status = AuthStatus.AUTHENTICATED
    with pytest.raises(RuntimeError, match="after authentication"):
        bridge.request_input("Pick a profile", timeout=5)
    assert bridge.status is AuthStatus.AUTHENTICATED


async def test_prompt_handler_returns_the_approval_of_an_authenticated_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A service can ask for a device approval after login, and the client polls to show it."""
    from unshackle.core.api import handlers

    bridge = InputBridge()
    bridge.status = AuthStatus.AUTHENTICATED
    bridge.set_approval(ApprovalNotice("Approve this device again"))
    session = SimpleNamespace(input_bridge=bridge, auth_status=AuthStatus.AUTHENTICATED, auth_error=None)

    async def get_session(session_id: str, request=None):
        return session

    monkeypatch.setattr(handlers, "get_validated_session", get_session)
    body = loads((await handlers.session_prompt_get_handler("session-a")).text)

    assert body["status"] == "authenticated"
    assert body["approval"] == {"message": "Approve this device again"}

    bridge.set_approval(None)
    assert "approval" not in loads((await handlers.session_prompt_get_handler("session-a")).text)


def test_bridge_rejects_untyped_approval():
    bridge = InputBridge()
    with pytest.raises(TypeError, match="^Expected an ApprovalNotice$"):
        bridge.set_approval({"message": "Pair"})
    assert bridge.get_pending_approval() is None


def test_approval_serializer_checks_bridge_payloads():
    from unshackle.core.api import handlers

    assert handlers.serialize_approval({"message": "Pair", "code": " AB "}) == {"message": "Pair", "code": "AB"}
    with pytest.raises(handlers.APIError, match="Invalid approval payload"):
        handlers.serialize_approval({})
