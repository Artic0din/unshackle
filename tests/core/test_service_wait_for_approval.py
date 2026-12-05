import logging
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from unshackle.core import console
from unshackle.core.api.input_bridge import NO_USER_MESSAGE, InputBridge, NoUserBridge
from unshackle.core.approval import ApprovalNotice
from unshackle.core.remote_protocol import APIErrorCode
from unshackle.core.service import Service


def _service(bridge=None):
    service = SimpleNamespace(log=logging.getLogger("test"), _input_bridge=bridge)
    service.observe_authentication = lambda observation: Service.observe_authentication(service, observation)
    return service


@pytest.fixture(autouse=True)
def _approval_channel(monkeypatch):
    monkeypatch.setattr(console, "_approval_handler", lambda notice: None)


def test_returns_the_first_value_check_gives():
    answers = iter([None, None, "token"])
    assert Service.wait_for_approval(_service(), "enter code", lambda: next(answers), timeout=5, interval=0) == "token"


def test_times_out_when_check_never_gives_a_value():
    bridge = InputBridge()
    with pytest.raises(TimeoutError) as caught:
        Service.wait_for_approval(_service(bridge), "enter code", lambda: None, timeout=0.05, interval=0.01)
    assert caught.value.error_code is APIErrorCode.AUTH_FAILED
    observation = bridge.get_authentication_observation()
    assert observation is not None
    assert observation.to_dict() == {"state": "timed_out", "method": "pairing"}


def test_stops_when_the_remote_session_is_cancelled():
    bridge = InputBridge()
    calls = []

    def check():
        calls.append(1)
        bridge.cancel()

    with pytest.raises(RuntimeError):
        Service.wait_for_approval(_service(bridge), "enter code", check, timeout=5, interval=0)
    assert len(calls) == 1


def _raise_value_error():
    raise ValueError("denied")


def test_remote_session_uses_structured_approval_without_logging_it(caplog):
    bridge = InputBridge()

    def check():
        assert bridge.get_pending_approval() == ApprovalNotice("enter code")
        return "token"

    with caplog.at_level(logging.INFO, logger="test"):
        assert Service.wait_for_approval(_service(bridge), "enter code", check, timeout=5, interval=0) == "token"
    assert "enter code" not in caplog.text
    assert caplog.messages == ["Waiting for device approval"]
    assert bridge.get_pending_approval() is None


@pytest.mark.parametrize("remote", [False, True])
def test_draws_the_qr_code_here_only_without_a_remote_session(monkeypatch, caplog, remote):
    """A remote client gets the QR code with the transient approval; it never rides on a log record."""
    drawn = []
    bridge = InputBridge() if remote else None
    monkeypatch.setattr("unshackle.core.service.show_qr", drawn.append)

    def check():
        if bridge is not None:
            assert bridge.get_pending_approval() == ApprovalNotice("scan", qr="EXAMPLE")
        return "token"

    with caplog.at_level(logging.INFO, logger="test"):
        Service.wait_for_approval(_service(bridge), "scan", check, timeout=5, interval=0, qr="EXAMPLE")
    assert drawn == ([] if remote else ["EXAMPLE"])
    assert [getattr(r, "qr", None) for r in caplog.records] == [None]


def test_a_request_with_no_user_fails_at_once():
    calls = []
    with pytest.raises(RuntimeError, match="needs the user"):
        Service.wait_for_approval(_service(NoUserBridge()), "enter code", lambda: calls.append(1), timeout=5)
    assert not calls
    with pytest.raises(RuntimeError, match="needs the user"):
        Service.request_input(_service(NoUserBridge()), "Enter OTP")


def test_no_user_message_is_an_authentication_error():
    from unshackle.core.api.errors import categorize_exception

    assert categorize_exception(RuntimeError(NO_USER_MESSAGE)).error_code == APIErrorCode.AUTH_FAILED


@pytest.mark.parametrize(
    "check, expectation",
    [
        (lambda: "token", nullcontext()),
        (lambda: None, pytest.raises(TimeoutError)),
        (_raise_value_error, pytest.raises(ValueError)),
    ],
)
def test_shows_structured_approval_and_clears_it(monkeypatch, check, expectation):
    approvals = []
    monkeypatch.setattr(console, "_approval_handler", approvals.append)
    with expectation:
        Service.wait_for_approval(_service(), "enter code", check, timeout=0.05, interval=0.01)
    assert approvals == [ApprovalNotice("enter code"), None]


def test_structured_approval_reaches_bridge_then_clears(caplog):
    bridge = InputBridge()
    result = Service.wait_for_approval(_service(bridge), "Pair", bridge.get_pending_approval, 1, code="AB")
    assert result == ApprovalNotice("Pair", code="AB")
    assert bridge.get_pending_approval() is None
    with caplog.at_level(logging.INFO), pytest.raises(ValueError, match="Invalid approval code"):
        Service.wait_for_approval(_service(bridge), "Pair", lambda: True, 1, code="\t")
    assert caplog.messages == []


@pytest.mark.parametrize("expires_at", ["2030-01-01T00:00:00Z", datetime(2030, 1, 1, tzinfo=UTC)])
@pytest.mark.parametrize("local", [True, False])
def test_full_approval_round_trip(monkeypatch, caplog, expires_at, local):
    bridge = None if local else InputBridge()
    shown = []
    monkeypatch.setattr(console, "_approval_handler", shown.append)
    expected = ApprovalNotice("Pair", "https://tv.example/pair", "ABCD", "2030-01-01T00:00:00Z")
    with caplog.at_level(logging.INFO, logger="test"):
        result = Service.wait_for_approval(
            _service(bridge),
            expected.message,
            (lambda: shown[-1]) if local else bridge.get_pending_approval,
            timeout=1,
            url=expected.url,
            code=expected.code,
            expires_at=expires_at,
        )
    assert result == expected
    if local:
        assert shown == [expected, None]
    else:
        assert bridge.get_pending_approval() is None
    assert caplog.messages == ["Waiting for device approval"]
