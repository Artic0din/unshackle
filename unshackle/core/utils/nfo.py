"""Kodi, Jellyfin, Emby and Plex ``.nfo`` and artwork sidecars beside a placed movie or episode file.

Off unless the ``nfo`` config section or ``dl --nfo`` turns it on. Nothing here raises: a sidecar that cannot be
built, fetched or written logs a warning and the finished download stays as it is.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from xml.etree.ElementTree import Element, SubElement, indent, tostring

import requests

from unshackle.core.placement import place_output
from unshackle.core.temp import STAGE_PREFIX, note_staged
from unshackle.core.titles import Episode, Movie

ARTWORK_MAX_BYTES = 12 * 1024 * 1024
ARTWORK_TIMEOUT = 20
ARTWORK_MAX_REDIRECTS = 3
IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
# characters XML 1.0 cannot hold, even escaped
XML_INVALID = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


class ArtworkError(Exception):
    """An artwork URL or response unshackle refuses; the message names no URL, so it is safe to log."""


def add(parent: Element, tag: str, value: Any, **attrs: str) -> None:
    """Add ``<tag>value</tag>`` to ``parent``, or nothing for an empty value."""
    if value is None or value == "":
        return
    SubElement(parent, tag, attrs).text = XML_INVALID.sub("", str(value))


def add_ids(parent: Element, ids: Mapping[str, Any]) -> None:
    """Add a ``<uniqueid>`` per known ID, the TMDB one marked default when there is one."""
    present = [(kind, ids[kind]) for kind in ("tmdb", "imdb", "tvdb") if ids.get(kind)]
    for kind, value in present:
        attrs = {"type": kind}
        if kind == present[0][0]:
            attrs["default"] = "true"
        add(parent, "uniqueid", value, **attrs)


def to_bytes(root: Element) -> bytes:
    indent(root)
    return tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def movie_nfo(title: Movie, ids: Mapping[str, Any]) -> bytes:
    """A ``<movie>`` document for ``title`` with its run's external IDs."""
    root = Element("movie")
    add(root, "title", title.name)
    add(root, "year", title.year)
    add(root, "plot", title.description)
    add_ids(root, ids)
    return to_bytes(root)


def episode_nfo(title: Episode) -> bytes:
    """An ``<episodedetails>`` document for ``title``.

    The run's IDs belong to the show, so they go in ``tvshow.nfo``: an episode ``<uniqueid>`` must be the episode's.
    """
    root = Element("episodedetails")
    add(root, "title", title.name or f"Episode {title.number}")
    add(root, "showtitle", title.title)
    add(root, "season", title.season)
    add(root, "episode", title.number)
    add(root, "aired", title.air_date.isoformat() if isinstance(title.air_date, date) else None)
    add(root, "year", title.year)
    add(root, "plot", title.description)
    return to_bytes(root)


def tvshow_nfo(title: Episode, ids: Mapping[str, Any]) -> bytes:
    """A ``<tvshow>`` document for the show of ``title`` with its run's external IDs."""
    root = Element("tvshow")
    add(root, "title", title.title)
    add(root, "year", title.year)
    add_ids(root, ids)
    return to_bytes(root)


def image_type(data: bytes) -> str | None:
    """The image type the first bytes of ``data`` show, or None for anything else."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def check_artwork_url(url: str) -> None:
    """Refuse a URL that is not HTTPS; plain HTTP only reaches a loopback host."""
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and parts.hostname in LOOPBACK_HOSTS:
        return
    raise ArtworkError(f"refused a {parts.scheme or 'schemeless'} artwork URL, only HTTPS is fetched")


def fetch_artwork(url: str, max_bytes: int = ARTWORK_MAX_BYTES) -> tuple[bytes, str]:
    """Fetch an image with a new session that holds no cookies or credentials, and return it with its extension.

    The service session is never used and the environment is not trusted, so neither service cookies, a
    ``.netrc`` login nor a proxy's credentials reach the artwork host. Every redirect hop is checked like the
    first URL. Raises ``ArtworkError`` for a refused URL, a non-image or an image over ``max_bytes``.
    """
    with requests.Session() as session:
        session.trust_env = False
        session.headers.clear()
        session.headers.update({"User-Agent": "unshackle", "Accept": ", ".join(IMAGE_TYPES)})
        for _ in range(ARTWORK_MAX_REDIRECTS + 1):
            check_artwork_url(url)
            session.cookies.clear()  # a cookie a redirect set goes nowhere
            with session.get(url, timeout=ARTWORK_TIMEOUT, stream=True, allow_redirects=False) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status_code != 200:
                    raise ArtworkError(f"artwork host answered HTTP {response.status_code}")
                content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if content_type not in IMAGE_TYPES:
                    raise ArtworkError(f"artwork is {content_type or 'untyped'}, not an image")
                length = response.headers.get("Content-Length", "")
                if length.isdigit() and int(length) > max_bytes:
                    raise ArtworkError(f"artwork is over the {max_bytes} byte cap")
                data = bytearray()
                for chunk in response.iter_content(64 * 1024):
                    data += chunk
                    if len(data) > max_bytes:
                        raise ArtworkError(f"artwork is over the {max_bytes} byte cap")
                kind = image_type(bytes(data))
                if kind is None:
                    raise ArtworkError("artwork bytes are not a JPEG, PNG or WebP image")
                return bytes(data), IMAGE_TYPES[kind]
        raise ArtworkError(f"artwork took more than {ARTWORK_MAX_REDIRECTS} redirects")


def write_file(data: bytes, target: Path, policy: str) -> Path | None:
    """Write ``data`` to a temp file beside ``target`` and place it there under ``policy``."""
    fd, name = tempfile.mkstemp(prefix=STAGE_PREFIX, suffix=".part", dir=target.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
        note_staged(staged)
        return place_output(staged, target, policy)
    finally:
        staged.unlink(missing_ok=True)


def cover_url(title: Any, key: str) -> str | None:
    """The ``title.data[key]`` artwork URL a service gave, as the REST title listing reads it."""
    data = getattr(title, "data", None)
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, str) and value else None


def write_sidecars(
    video: Path,
    title: Any,
    ids: Mapping[str, Any],
    settings: Mapping[str, bool],
    policy: str,
    log: logging.Logger,
    show_root: Path | None = None,
) -> list[Path]:
    """Write the sidecars ``settings`` asks for beside the placed ``video`` and return the paths written.

    ``<stem>.nfo`` and ``<stem>-poster`` (a movie) or ``<stem>-thumb`` (an episode) follow ``policy``.
    ``show_root`` is the folder the title folders sit in, for an episode in a title folder: the show folder
    under it gets ``tvshow.nfo`` and ``poster`` once, when absent. Every failure logs a warning only.
    """
    written: list[Path] = []
    if not settings.get("enabled") or not isinstance(title, (Movie, Episode)):
        return written

    def attempt(label: str, make: Callable[[], tuple[bytes, Path] | None], file_policy: str) -> None:
        try:
            made = make()
            if made is None:
                return
            placed = write_file(*made, file_policy)
            if placed:
                written.append(placed)
                log.info(f"Saved {label} to {placed.name}")
            else:
                log.info(f"Skipped {made[1].name}: it already exists")
        except ArtworkError as error:
            log.warning(f"Skipped {label} for {video.name}: {error}")
        except Exception as error:  # noqa: BLE001 - a sidecar never fails a finished download
            # the type only: the text of a network error can hold the artwork URL
            log.warning(f"Skipped {label} for {video.name}: {type(error).__name__}")

    def artwork(key: str, stem: Path) -> tuple[bytes, Path] | None:
        url = cover_url(title, key)
        if not url:
            return None
        data, suffix = fetch_artwork(url)
        return data, stem.with_name(stem.name + suffix)

    if isinstance(title, Movie):
        attempt("NFO", lambda: (movie_nfo(title, ids), video.with_suffix(".nfo")), policy)
        if settings.get("artwork"):
            attempt("poster", lambda: artwork("cover_url", video.with_name(f"{video.stem}-poster")), policy)
        return written

    attempt("NFO", lambda: (episode_nfo(title), video.with_suffix(".nfo")), policy)
    if settings.get("artwork"):
        attempt("thumb", lambda: artwork("cover_url", video.with_name(f"{video.stem}-thumb")), policy)
    show = show_folder(video, show_root)
    if show is None:
        return written
    # one show file for every episode: the first episode writes it, whatever the policy
    if settings.get("tvshow_nfo") and not (show / "tvshow.nfo").exists():
        attempt("tvshow.nfo", lambda: (tvshow_nfo(title, ids), show / "tvshow.nfo"), "skip")
    if settings.get("artwork") and not any((show / f"poster{ext}").exists() for ext in IMAGE_TYPES.values()):
        attempt("show poster", lambda: artwork("series_cover_url", show / "poster"), "skip")
    return written


def show_folder(video: Path, show_root: Path | None) -> Path | None:
    """The first folder under ``show_root`` that holds ``video``, or None when ``video`` is not inside one."""
    if show_root is None:
        return None
    try:
        parts = video.parent.relative_to(show_root).parts
    except ValueError:
        return None
    return show_root / parts[0] if parts else None
