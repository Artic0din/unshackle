"""PlaybackScope releases each title once with how it ended, then closes the source, and no cleanup error hides another."""

import logging

import pytest

from unshackle.core.constants import DownloadCancelled
from unshackle.core.playback import PlaybackScope, playback_outcome, with_playback_scope


class Source:
    def __init__(self, release_error=None, close_error=None):
        self.calls = []
        self.release_error = release_error
        self.close_error = close_error

    def release_playback(self, title, outcome):
        self.calls.append((title, outcome))
        if self.release_error:
            raise self.release_error

    def close(self):
        self.calls.append("close")
        if self.close_error:
            raise self.close_error


LOG = logging.getLogger("playback-test")


@pytest.mark.parametrize(
    "error,outcome",
    [
        (None, "completed"),
        (KeyboardInterrupt(), "cancelled"),
        (DownloadCancelled(), "cancelled"),
        (RuntimeError("boom"), "failed"),
        (SystemExit(1), "failed"),
    ],
)
def test_the_outcome_names_how_the_title_ended(error, outcome):
    assert playback_outcome(error) == outcome


def test_each_title_is_released_once_and_the_last_on_exit_before_close():
    source = Source()
    with PlaybackScope(source, LOG) as scope:
        scope.begin("t1")
        scope.begin("t2")
        scope.end("failed")
        scope.end("failed")
        scope.begin("t3")
    assert source.calls == [("t1", "completed"), ("t2", "failed"), ("t3", "completed"), "close"]


@pytest.mark.parametrize("error,outcome", [(KeyboardInterrupt(), "cancelled"), (ValueError("bad mux"), "failed")])
def test_an_error_that_leaves_the_scope_releases_with_its_outcome_and_closes(error, outcome):
    source = Source()
    with pytest.raises(type(error)), PlaybackScope(source, LOG) as scope:
        scope.begin("t1")
        raise error
    assert source.calls == [("t1", outcome), "close"]


def test_a_release_error_is_logged_and_hides_neither_the_error_nor_the_close(caplog):
    source = Source(release_error=RuntimeError("lease gone"), close_error=OSError("socket gone"))
    with pytest.raises(ValueError, match="bad mux"), PlaybackScope(source, LOG) as scope:
        scope.begin("t1")
        scope.begin("t2")
        raise ValueError("bad mux")
    assert source.calls == [("t1", "completed"), ("t2", "failed"), "close"]
    assert caplog.text.count("lease gone") == 2
    assert "socket gone" in caplog.text


def test_a_close_error_of_a_run_without_error_still_raises():
    with pytest.raises(OSError, match="socket gone"), PlaybackScope(Source(close_error=OSError("socket gone")), LOG):
        pass


def test_a_close_error_of_a_run_whose_titles_all_completed_still_raises():
    source = Source(close_error=OSError("socket gone"))
    with pytest.raises(OSError, match="socket gone"), PlaybackScope(source, LOG) as scope:
        scope.begin("t1")
        scope.end("completed")
    assert source.calls == [("t1", "completed"), "close"]


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_a_close_error_after_a_reported_failure_or_cancel_is_logged_not_raised(caplog, outcome):
    source = Source(close_error=OSError("socket gone"))
    with PlaybackScope(source, LOG) as scope:
        scope.begin("t1")
        scope.end(outcome)
        scope.begin("t2")
    assert source.calls == [("t1", outcome), ("t2", "completed"), "close"]
    assert "Could not close Source: socket gone" in caplog.text


def test_a_reported_failure_never_swallows_an_error_that_leaves_the_scope(caplog):
    source = Source(close_error=OSError("socket gone"))
    with pytest.raises(ValueError, match="bad mux"), PlaybackScope(source, LOG) as scope:
        scope.begin("t1")
        scope.end("failed")
        raise ValueError("bad mux")
    assert source.calls == [("t1", "failed"), "close"]
    assert "socket gone" in caplog.text


@pytest.mark.parametrize("by_keyword", [False, True])
def test_the_decorator_scopes_the_service_it_is_given(by_keyword):
    class Command:
        log = LOG

        @with_playback_scope
        def result(self, service, title):
            self.playback.begin(title)
            return "outcome"

    source = Source()
    command = Command()
    reply = command.result(service=source, title="t1") if by_keyword else command.result(source, "t1")
    assert reply == "outcome"
    assert source.calls == [("t1", "completed"), "close"]


def test_the_decorator_returns_a_reported_failure_when_close_raises(caplog):
    class Command:
        log = LOG

        @with_playback_scope
        def result(self, service, title):
            self.playback.begin(title)
            self.playback.end("failed")
            return "failed outcome"

    source = Source(close_error=OSError("socket gone"))
    assert Command().result(source, "t1") == "failed outcome"
    assert source.calls == [("t1", "failed"), "close"]
    assert "Could not close Source: socket gone" in caplog.text


def test_a_service_exit_in_release_or_close_is_logged_and_keeps_the_error(caplog):
    source = Source(release_error=SystemExit(1), close_error=SystemExit(2))
    with pytest.raises(ValueError, match="bad mux"), PlaybackScope(source, LOG) as scope:
        scope.begin("t1")
        scope.begin("t2")
        raise ValueError("bad mux")
    assert source.calls == [("t1", "completed"), ("t2", "failed"), "close"]
    assert caplog.text.count("Could not release") == 2
    assert "Could not close" in caplog.text
