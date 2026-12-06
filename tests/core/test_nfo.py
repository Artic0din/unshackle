"""The .nfo and artwork sidecars of a placed movie or episode: off by default, valid XML, and a credential-free fetch."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree import ElementTree

import pytest

from tests.core import test_mux_switches
from tests.core.test_mux_switches import Done, OnDiskService
from tests.lang_selection.test_kind_only_selection import run
from unshackle.core import config as config_module
from unshackle.core.config import Config, config
from unshackle.core.titles import Movie
from unshackle.core.titles.episode import Episode
from unshackle.core.utils import nfo
from unshackle.core.utils.nfo import ArtworkError, fetch_artwork, write_sidecars

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 60
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 60
ON = {"enabled": True, "tvshow_nfo": True, "artwork": True}
LOG = logging.getLogger("test_nfo")
SERVICE = type("EXAMPLE", (), {})
on_disk = test_mux_switches.on_disk  # the fixture, shared with the mux tests


def movie(**data: Any) -> Movie:
    return Movie(
        id_="movie1",
        service=SERVICE,
        name='Tom & Jerry <"The Movie">',
        year=2026,
        description="Cat & mouse\x07 'chase' <again>",
        data=data,
    )


def episode(**data: Any) -> Episode:
    return Episode(
        id_="episode1",
        service=SERVICE,
        title="Show & Co",
        season=0,
        number=3,
        name="A <Special> Night",
        year=2024,
        description="Plot",
        air_date="2024-05-06",
        data=data,
    )


def parse(path: Path) -> ElementTree.Element:
    data = path.read_bytes()
    assert data.startswith(b"<?xml version='1.0' encoding='utf-8'?>")
    return ElementTree.fromstring(data)


class ImageServer:
    """A loopback HTTP server whose responses the test sets per path, recording every request's headers."""

    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, dict[str, str], bytes]] = {}
        self.requests: list[dict[str, str]] = []
        self.unsized: set[str] = set()  # paths answered with no Content-Length, read to the end of the connection
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.requests.append({k.lower(): v for k, v in self.headers.items()})
                status, headers, body = owner.routes.get(self.path, (404, {}, b""))
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                if "Content-Length" not in headers and self.path not in owner.unsized:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def image(self, path: str, body: bytes = JPEG, content_type: str = "image/jpeg") -> str:
        self.routes[path] = (200, {"Content-Type": content_type}, body)
        return f"{self.url}{path}"


@pytest.fixture
def server() -> Iterator[ImageServer]:
    image_server = ImageServer()
    thread = threading.Thread(target=image_server.server.serve_forever, daemon=True)
    thread.start()
    try:
        yield image_server
    finally:
        image_server.server.shutdown()
        image_server.server.server_close()
        thread.join(10)


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "Movie.2026.1080p.mkv"
    path.write_bytes(b"video")
    return path


# configuration


def test_nfo_config_is_off_by_default() -> None:
    assert Config().nfo == {"enabled": False, "tvshow_nfo": False, "artwork": False}
    assert Config(nfo={"artwork": True}).nfo == {"enabled": False, "tvshow_nfo": False, "artwork": True}


@pytest.mark.parametrize("raw", [{"enabled": "yes"}, {"posters": True}, ["enabled"]])
def test_a_bad_nfo_config_exits(raw: Any) -> None:
    with pytest.raises(SystemExit, match="nfo"):
        config_module.nfo_settings(raw)


def test_disabled_settings_write_nothing(video: Path, server: ImageServer) -> None:
    title = movie(cover_url=server.image("/poster.jpg"))
    off = {"enabled": False, "tvshow_nfo": True, "artwork": True}
    assert write_sidecars(video, title, {"tmdb": 1}, off, "replace", LOG) == []
    assert sorted(p.name for p in video.parent.iterdir()) == [video.name]
    assert server.requests == []


# XML


def test_movie_nfo_is_utf8_xml_with_escaped_text_and_ids(video: Path) -> None:
    ids = {"tmdb": 603, "imdb": "tt0133093", "tvdb": None}
    (written,) = write_sidecars(video, movie(), ids, {"enabled": True}, "replace", LOG)
    assert written == video.with_suffix(".nfo")
    root = parse(written)
    assert root.tag == "movie"
    assert root.findtext("title") == 'Tom & Jerry <"The Movie">'
    assert root.findtext("year") == "2026"
    assert root.findtext("plot") == "Cat & mouse 'chase' <again>"  # the control character XML cannot hold is gone
    uniqueids = [(u.get("type"), u.get("default"), u.text) for u in root.iter("uniqueid")]
    assert uniqueids == [("tmdb", "true", "603"), ("imdb", None, "tt0133093")]


def test_episode_and_tvshow_nfo_for_a_special(tmp_path: Path) -> None:
    show = tmp_path / "Show & Co"
    season = show / "Season 00"
    season.mkdir(parents=True)
    video = season / "Show.S00E03.mkv"
    video.write_bytes(b"video")
    settings = {"enabled": True, "tvshow_nfo": True}
    written = write_sidecars(video, episode(), {"tvdb": 42}, settings, "replace", LOG, show_root=tmp_path)
    assert written == [season / "Show.S00E03.nfo", show / "tvshow.nfo"]

    root = parse(written[0])
    assert root.tag == "episodedetails"
    fields = {tag: root.findtext(tag) for tag in ("title", "showtitle", "season", "episode", "aired", "year", "plot")}
    assert fields == {
        "title": "A <Special> Night",
        "showtitle": "Show & Co",
        "season": "0",
        "episode": "3",
        "aired": "2024-05-06",
        "year": "2024",
        "plot": "Plot",
    }
    assert root.find("uniqueid") is None  # the run's IDs are the show's

    show_root = parse(written[1])
    assert show_root.tag == "tvshow"
    assert show_root.findtext("title") == "Show & Co"
    assert [(u.get("type"), u.text) for u in show_root.iter("uniqueid")] == [("tvdb", "42")]


def test_tvshow_nfo_is_written_once_and_never_outside_a_title_folder(tmp_path: Path) -> None:
    show = tmp_path / "Show"
    show.mkdir()
    (show / "tvshow.nfo").write_text("mine")
    video = show / "Show.S00E03.mkv"
    video.write_bytes(b"video")
    settings = {"enabled": True, "tvshow_nfo": True}
    assert write_sidecars(video, episode(), {}, settings, "replace", LOG, show_root=tmp_path) == [
        show / "Show.S00E03.nfo"
    ]
    assert (show / "tvshow.nfo").read_text() == "mine"

    loose = tmp_path / "Loose.S00E03.mkv"
    loose.write_bytes(b"video")
    assert write_sidecars(loose, episode(), {}, settings, "replace", LOG, show_root=tmp_path) == [
        tmp_path / "Loose.S00E03.nfo"
    ]
    assert write_sidecars(loose, episode(), {}, settings, "replace", LOG) == [tmp_path / "Loose.S00E03.nfo"]
    assert not (tmp_path / "tvshow.nfo").exists()


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("replace", "new"), ("skip", "old"), ("keep_both", "both")],
)
def test_the_nfo_follows_the_existing_file_policy(video: Path, policy: str, expected: str) -> None:
    existing = video.with_suffix(".nfo")
    existing.write_text("old")
    written = write_sidecars(video, movie(), {}, {"enabled": True}, policy, LOG)
    if expected == "old":
        assert written == [] and existing.read_text() == "old"
    elif expected == "new":
        assert written == [existing] and parse(existing).tag == "movie"
    else:
        assert written == [video.with_name("Movie.2026.1080p (1).nfo")] and existing.read_text() == "old"


# artwork


def test_artwork_is_saved_beside_the_video_and_the_show(tmp_path: Path, server: ImageServer) -> None:
    show = tmp_path / "Show"
    show.mkdir()
    video = show / "Show.S00E03.mkv"
    video.write_bytes(b"video")
    title = episode(cover_url=server.image("/thumb.jpg"), series_cover_url=server.image("/show.png", PNG, "image/png"))
    written = write_sidecars(video, title, {}, ON, "replace", LOG, show_root=tmp_path)
    assert written == [
        show / "Show.S00E03.nfo",
        show / "Show.S00E03-thumb.jpg",
        show / "tvshow.nfo",
        show / "poster.png",
    ]
    assert (show / "Show.S00E03-thumb.jpg").read_bytes() == JPEG
    assert (show / "poster.png").read_bytes() == PNG

    server.requests.clear()
    again = write_sidecars(video, title, {}, ON, "replace", LOG, show_root=tmp_path)
    assert again == [show / "Show.S00E03.nfo", show / "Show.S00E03-thumb.jpg"]
    assert len(server.requests) == 1  # the show poster is there, so it is not fetched again


def test_a_movie_poster(video: Path, server: ImageServer) -> None:
    title = movie(cover_url=server.image("/p", content_type="image/jpeg; charset=binary"))
    assert write_sidecars(video, title, {}, ON, "replace", LOG) == [
        video.with_suffix(".nfo"),
        video.with_name("Movie.2026.1080p-poster.jpg"),
    ]


def test_artwork_fetch_sends_no_cookies_or_credentials(
    tmp_path: Path, server: ImageServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh session that trusts no environment: no .netrc login, no proxy, no service cookie or header."""
    netrc = tmp_path / "netrc"
    netrc.write_text("machine 127.0.0.1 login user password hunter2\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("HTTP_PROXY", "http://user:pass@127.0.0.1:9")
    monkeypatch.setattr(config, "headers", {"Authorization": "Bearer service-token", "Cookie": "session=1"})
    redirect = f"{server.url}/moved"
    server.routes["/moved"] = (302, {"Location": "/final.jpg", "Set-Cookie": "tracker=1"}, b"")
    server.image("/final.jpg")

    assert fetch_artwork(redirect) == (JPEG, ".jpg")
    assert len(server.requests) == 2
    for headers in server.requests:
        assert not {"cookie", "authorization", "proxy-authorization"} & headers.keys()
        assert set(headers) <= {"host", "user-agent", "accept", "accept-encoding", "connection"}


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/poster.jpg",
        "ftp://127.0.0.1/poster.jpg",
        "file:///etc/passwd",
        "https:///nohost.jpg",
        "poster.jpg",
    ],
)
def test_artwork_refuses_a_url_that_is_not_https(url: str) -> None:
    with pytest.raises(ArtworkError, match="refused"):
        fetch_artwork(url)


def test_artwork_refuses_a_redirect_off_https(server: ImageServer) -> None:
    server.routes["/away"] = (302, {"Location": "http://example.com/x.jpg"}, b"")
    with pytest.raises(ArtworkError, match="refused"):
        fetch_artwork(f"{server.url}/away")


def test_artwork_refuses_an_oversized_image(server: ImageServer) -> None:
    server.routes["/declared"] = (
        200,
        {"Content-Type": "image/jpeg", "Content-Length": str(nfo.ARTWORK_MAX_BYTES + 1)},
        JPEG,
    )
    with pytest.raises(ArtworkError, match="byte cap"):
        fetch_artwork(f"{server.url}/declared")

    server.unsized.add("/undeclared")
    undeclared = server.image("/undeclared", JPEG + b"\x00" * (nfo.ARTWORK_MAX_BYTES + 1 - len(JPEG)))
    with pytest.raises(ArtworkError, match="byte cap"):
        fetch_artwork(undeclared)

    at_cap = server.image("/at-cap", JPEG + b"\x00" * (nfo.ARTWORK_MAX_BYTES - len(JPEG)))
    assert len(fetch_artwork(at_cap)[0]) == nfo.ARTWORK_MAX_BYTES


@pytest.mark.parametrize(
    ("body", "content_type", "message"),
    [
        (b"<html>login</html>", "text/html", "not an image"),
        (b"<svg/>", "image/svg+xml", "not an image"),
        (b"<html>login</html>", "image/jpeg", "not a JPEG"),
    ],
)
def test_artwork_refuses_a_non_image(server: ImageServer, body: bytes, content_type: str, message: str) -> None:
    with pytest.raises(ArtworkError, match=message):
        fetch_artwork(server.image("/x", body, content_type))


def test_a_refused_poster_logs_a_redacted_warning_and_keeps_the_nfo(
    video: Path, server: ImageServer, caplog: pytest.LogCaptureFixture
) -> None:
    url = server.image("/x?token=secret123", b"<html/>", "text/html")
    caplog.set_level(logging.WARNING, logger="test_nfo")
    assert write_sidecars(video, movie(cover_url=url), {}, ON, "replace", LOG) == [video.with_suffix(".nfo")]
    assert "Skipped poster for Movie.2026.1080p.mkv: artwork is text/html, not an image" in caplog.text
    assert "secret123" not in caplog.text and "127.0.0.1" not in caplog.text


# failures never fail the download


def test_a_write_or_network_failure_only_warns(
    video: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken_get(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("https://cdn.example/poster.jpg?token=secret123 refused")

    def broken_write(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("read-only folder")

    monkeypatch.setattr(nfo.requests.Session, "get", broken_get)
    monkeypatch.setattr(nfo, "write_file", broken_write)
    caplog.set_level(logging.WARNING, logger="test_nfo")
    title = movie(cover_url="https://cdn.example/poster.jpg?token=secret123")
    assert write_sidecars(video, title, {}, ON, "replace", LOG) == []
    assert "Skipped NFO for Movie.2026.1080p.mkv: PermissionError" in caplog.text
    assert "Skipped poster for Movie.2026.1080p.mkv: ConnectionError" in caplog.text
    assert "secret123" not in caplog.text


def dl_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    on_disk: OnDiskService,
    **flags: Any,
) -> list[Path]:
    """Run dl to the end on one episode, muxed to ``Show.mkv`` in the output folder, and return its output files."""

    def mux_title(title: Episode, **kwargs: Any) -> list[tuple[Path, None]]:
        muxed = config.directories.temp / "muxed.mkv"
        muxed.write_bytes(b"mux")
        return [(muxed, None)]

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr("unshackle.commands.dl.mux_title", mux_title)
    monkeypatch.setattr("unshackle.commands.dl.MediaInfo.parse", lambda *a, **k: SimpleNamespace(general_tracks=[]))
    monkeypatch.setattr("unshackle.commands.dl.tags.tag_file", lambda *a, **k: None)
    monkeypatch.setattr(Episode, "get_filename", lambda self, *a, **k: "Show")
    with pytest.raises(Done) as done:
        run(monkeypatch, caplog, {1: {}}, service=on_disk, to_end=True, no_folder=True, **flags)
    return done.value.files


def test_dl_writes_no_nfo_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, on_disk: OnDiskService
) -> None:
    files = dl_run(tmp_path, monkeypatch, caplog, on_disk)
    assert tmp_path / "out" / "Show.mkv" in files
    assert not list((tmp_path / "out").rglob("*.nfo"))


@pytest.mark.parametrize(("configured", "flag"), [(True, None), (False, True)])
def test_dl_writes_an_episode_nfo_from_config_or_the_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    on_disk: OnDiskService,
    configured: bool,
    flag: bool | None,
) -> None:
    monkeypatch.setattr(config, "nfo", {"enabled": configured, "tvshow_nfo": False, "artwork": False})
    dl_run(tmp_path, monkeypatch, caplog, on_disk, nfo=flag)
    assert parse(tmp_path / "out" / "Show.nfo").tag == "episodedetails"


def test_no_nfo_flag_overrides_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, on_disk: OnDiskService
) -> None:
    monkeypatch.setattr(config, "nfo", {"enabled": True, "tvshow_nfo": False, "artwork": False})
    dl_run(tmp_path, monkeypatch, caplog, on_disk, nfo=False)
    assert not (tmp_path / "out" / "Show.nfo").exists()


def test_dl_finishes_when_the_nfo_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, on_disk: OnDiskService
) -> None:
    broken: Callable[..., Any] = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))  # noqa: E731
    monkeypatch.setattr(nfo, "write_file", broken)
    monkeypatch.setattr(config, "nfo", {"enabled": True, "tvshow_nfo": True, "artwork": True})
    files = dl_run(tmp_path, monkeypatch, caplog, on_disk)
    assert files[0] == tmp_path / "out" / "Show.mkv" and files[0].read_bytes() == b"mux"
    assert "Skipped NFO for Show.mkv: OSError" in caplog.text
