"""Release the playback of each title dl downloads, and close the title source, however the run ends."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable
from types import TracebackType
from typing import ParamSpec, TypeVar

from unshackle.core.constants import DownloadCancelled
from unshackle.core.title_source import PlaybackOutcome, TitleSource
from unshackle.core.titles import Title_T

P = ParamSpec("P")
R = TypeVar("R")


def playback_outcome(error: BaseException | None) -> PlaybackOutcome:
    """``completed`` with no error, ``cancelled`` for Ctrl+C or a cancelled download, else ``failed``."""
    if error is None:
        return "completed"
    return "cancelled" if isinstance(error, (KeyboardInterrupt, DownloadCancelled)) else "failed"


class PlaybackScope:
    """The title dl plays back from ``source``: each one released once, then the source closed on exit.

    An error the release raises is logged, so it never hides the error of the title or stops the next one.
    A close error is logged too once the run failed or was cancelled, so it never replaces that outcome.
    """

    def __init__(self, source: TitleSource, log: logging.Logger) -> None:
        self.source = source
        self.log = log
        self.title: Title_T | None = None
        self.clean = True

    def begin(self, title: Title_T) -> None:
        """Release the title before ``title`` as completed, and hold ``title`` until its end."""
        self.end("completed")
        self.title = title

    def end(self, outcome: PlaybackOutcome) -> None:
        """Release the held title with ``outcome``; no title is held after, so a second end does nothing."""
        self.clean = self.clean and outcome == "completed"
        title, self.title = self.title, None
        if title is None:
            return
        try:
            self.source.release_playback(title, outcome)
        except (Exception, SystemExit) as e:
            self.log.warning(f"Could not release the playback of {title} ({outcome}): {e}")

    def __enter__(self) -> PlaybackScope:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            self.end(playback_outcome(exc))
        finally:
            if self.clean:
                self.source.close()
            else:
                try:
                    self.source.close()
                except (Exception, SystemExit) as e:
                    self.log.warning(f"Could not close {type(self.source).__name__}: {e}")


def with_playback_scope(fn: Callable[P, R]) -> Callable[P, R]:
    """Run dl's ``result`` in a PlaybackScope of its ``service``, which the run reaches as ``self.playback``."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        bound = signature.bind(*args, **kwargs).arguments
        command = bound["self"]
        with PlaybackScope(bound["service"], command.log) as command.playback:
            return fn(*args, **kwargs)

    return wrapper


__all__ = ("PlaybackScope", "playback_outcome", "with_playback_scope")
