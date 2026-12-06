"""Renewal of a VOD track whose signed segment URLs expire part-way through its download.

A CDN can sign segment URLs for a few minutes only. When a segment answers 401, 403 or 410 after the track
already holds a segment, a service that overrides ``Service.renew_tracks`` gets asked for fresh tracks, up to
MAX_RENEWALS times per track. The one renewed track with the same shape gives its URLs and manifest data to the
track, and the track downloads again. Its segment store keeps the segments of the failed attempt, and the
store digest ignores URL queries, so the next attempt fetches only the segments it lacks. A
renewed track list with no track of that shape, or more than one, ends the download instead of mixing renditions.

A service that does not override ``renew_tracks`` keeps the old behaviour: the first failure ends the track.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from unshackle.core.config import config
from unshackle.core.constants import DOWNLOAD_CANCELLED, DOWNLOAD_LICENCE_ONLY
from unshackle.core.events import events
from unshackle.core.session import failure_response

if TYPE_CHECKING:
    from unshackle.core.constants import AnyTrack
    from unshackle.core.title_source import TitleSource
    from unshackle.core.titles import Title_T
    from unshackle.core.tracks import Tracks
    from unshackle.core.tracks.segment_store import SegmentStore

MAX_RENEWALS = 2
"""Renewals one track may use; a CDN that refuses fresh URLs too must not loop the download."""

EXPIRED = frozenset({401, 403, 410})
"""The HTTP statuses a CDN answers for a signed URL past its expiry."""

SHAPE = (
    "descriptor",
    "language",
    "edition",
    "codec",
    "range",
    "width",
    "height",
    "fps",
    "bitrate",
    "channels",
    "joc",
    "descriptive",
    "cc",
    "sdh",
    "forced",
)
"""The attributes a renewed track must share with the track it renews; a track type lacks some of them."""

_SERVICE_SHAPE = "_renewal_shape"
"""The track attribute that holds its shape as its service gave it, before probes and copies changed it."""

log = logging.getLogger("download")


class RenewalRefused(Exception):
    """The renewed tracks hold no track of the downloaded track's shape, or more than one."""


def supports_renewal(source: TitleSource) -> bool:
    """True when the service of `source` overrides ``Service.renew_tracks``."""
    from unshackle.core.service import Service  # a module-level import would be circular

    return getattr(type(source), "renew_tracks", Service.renew_tracks) is not Service.renew_tracks


def expired(exc: BaseException) -> bool:
    """True when `exc`, or an error it was raised from, is an HTTP answer in EXPIRED."""
    seen: set[int] = set()
    error: BaseException | None = exc
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if getattr(failure_response(error), "status_code", None) in EXPIRED:
            return True
        error = error.__cause__ or error.__context__
    return False


def shape(track: AnyTrack) -> tuple[Any, ...]:
    """The type, manifest kind, language and media attributes of `track`."""
    return (type(track), *(getattr(track, name, None) for name in SHAPE))


def remember_shapes(tracks: Tracks) -> None:
    """Record the shape of each track as its service gives it; probes and the stripped SDH copy change it later."""
    for track in tracks:
        setattr(track, _SERVICE_SHAPE, shape(track))


def _path(url: Any) -> str | None:
    """The URL without its query and fragment, where tokens rotate."""
    if not isinstance(url, str):
        return None
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


def match_track(track: AnyTrack, renewed: Tracks) -> AnyTrack:
    """The one track of `renewed` with the shape of `track`.

    Several tracks of that shape narrow to those with the ID of `track`, else to those with its URL path.
    Raises RenewalRefused when no track or more than one remains.
    """
    wanted = getattr(track, _SERVICE_SHAPE, None) or shape(track)
    candidates = [candidate for candidate in renewed if shape(candidate) == wanted]
    if len(candidates) > 1:
        candidates = [c for c in candidates if c.id == track.id] or [
            c for c in candidates if _path(c.url) == _path(track.url)
        ]
    if len(candidates) != 1:
        found = "no" if not candidates else f"{len(candidates)}"
        raise RenewalRefused(f"The renewed tracks hold {found} track of the shape of {track.id}; not renewing it")
    return candidates[0]


def refresh(track: AnyTrack, renewed: AnyTrack) -> None:
    """Give `track` the URL, manifest data and session of `renewed`; its ID, and so its segment directory, stays."""
    track.url = renewed.url
    track.data = renewed.data
    track.session = renewed.session


@dataclass
class _Renewal:
    """The renewal state of the track that downloads on this thread."""

    track: AnyTrack
    renewals: int = 0
    landed: int = 0
    held_cancel: bool = False
    stores: list[SegmentStore] = field(default_factory=list)

    def renews(self, exc: BaseException) -> bool:
        """True when the download renews its URLs after `exc` instead of failing."""
        progressed = self.landed or any(store.cursor or store.clear for store in self.stores)
        return self.renewals < MAX_RENEWALS and bool(progressed) and not DOWNLOAD_CANCELLED.is_set() and expired(exc)


_local = threading.local()


def _scope() -> _Renewal | None:
    return getattr(_local, "scope", None)


def keeps_segments(store: SegmentStore) -> bool:
    """True when `store` belongs to a track that can renew its URLs, so a failed attempt keeps its segments."""
    scope = _scope()
    if scope is None or store.track is not scope.track:
        return False
    if all(kept is not store for kept in scope.stores):
        scope.stores.append(store)
    return True


def holds_cancel(exc: BaseException) -> bool:
    """True when the download renews its URLs after `exc`, so the failed segment must not cancel the other tracks."""
    scope = _scope()
    if scope is None or not scope.renews(exc):
        return False
    scope.held_cancel = True
    return True


def download_renewing(track: AnyTrack, title: Title_T, source: TitleSource, download: Callable[[], None]) -> None:
    """Run `download` for `track`, renewing its URLs through ``renew_tracks`` when they expire part-way.

    A service without ``renew_tracks`` runs `download` once, as before. Otherwise a failed attempt keeps its
    segments in place for the next attempt, and a download that ends without the track removes them again, or
    stashes them for the next run under ``continue_downloads``.
    """
    if DOWNLOAD_LICENCE_ONLY.is_set() or not supports_renewal(source):
        download()
        return

    scope = _Renewal(track)

    def landed(track: AnyTrack, **_: Any) -> None:
        if track is scope.track:
            scope.landed += 1

    events.subscribe(events.Types.SEGMENT_DOWNLOADED, landed)
    _local.scope = scope
    finished = False
    try:
        while True:
            try:
                download()
            except Exception as e:
                if not scope.renews(e):
                    raise
                error = e
            else:
                finished = track.path is not None
                return
            scope.renewals += 1
            log.warning(f"Segment URLs of track {track.id} expired, renewing them ({scope.renewals}/{MAX_RENEWALS})")
            renewed = source.renew_tracks(title)  # type: ignore[attr-defined]
            if renewed is None:
                raise error
            try:
                refresh(track, match_track(track, renewed))
            except RenewalRefused as refused:
                raise refused from error
    finally:
        _local.scope = None
        events.unsubscribe(events.Types.SEGMENT_DOWNLOADED, landed)
        if not finished:
            if scope.held_cancel:
                DOWNLOAD_CANCELLED.set()
            for store in {store.save_dir: store for store in scope.stores}.values():
                if config.continue_downloads:
                    store.abandon()
                else:
                    store.discard()


__all__ = (
    "EXPIRED",
    "MAX_RENEWALS",
    "RenewalRefused",
    "download_renewing",
    "expired",
    "holds_cancel",
    "keeps_segments",
    "match_track",
    "refresh",
    "remember_shapes",
    "supports_renewal",
)
