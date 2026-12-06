"""Renewal of expired signed segment URLs part-way through a VOD download, against a local HTTP server.

The server signs every URL with a token. Token t1 expires after segment 1: segment 2 and later answer 403
for it. A renewal gives token t2, which serves every segment.
"""

from __future__ import annotations

import importlib
import threading
import time
from concurrent.futures import ALL_COMPLETED, wait
from copy import deepcopy
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from requests import HTTPError, Session

from unshackle.core.config import config
from unshackle.core.constants import DOWNLOAD_CANCELLED
from unshackle.core.downloaders import vod_renewal
from unshackle.core.downloaders.vod_renewal import (
    MAX_RENEWALS,
    RenewalRefused,
    download_renewing,
    expired,
    holds_cancel,
    match_track,
    refresh,
    remember_shapes,
    supports_renewal,
)
from unshackle.core.manifests import HLS
from unshackle.core.service import Service
from unshackle.core.tracks import Subtitle, Tracks, Video
from unshackle.core.tracks.segment_store import SegmentStore

SEGMENTS = [bytes([0x10 + i]) * (200 + i) for i in range(4)]
INIT = b"\x00" * 64
"""The init section: with one init for every segment, merge_segments makes the merge roll as segments land."""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server: Any = self.server
        parts = urlsplit(self.path)
        token = parse_qs(parts.query).get("token", [""])[0]
        with server.lock:
            server.requests.append((parts.path, token))
        body = server.answer(parts.path, token)
        if isinstance(body, int):
            time.sleep(0.2)  # the segments before an expired one land first, also with a busy runner
            self.send_response(body)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


def master(token: str) -> str:
    return f"""#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=1000000,RESOLUTION=1920x1080,CODECS="avc1.640028"
media.m3u8?token={token}
"""


def media(token: str) -> bytes:
    lines = ["#EXTM3U", "#EXT-X-VERSION:6", "#EXT-X-TARGETDURATION:4", f'#EXT-X-MAP:URI="init.bin?token={token}"']
    for i in range(len(SEGMENTS)):
        lines += ["#EXTINF:4.0,", f"seg{i}.bin?token={token}"]
    return "\n".join([*lines, "#EXT-X-ENDLIST", ""]).encode()


class CDN:
    """Answers for the server: `expired[token]` is the first segment index that token no longer signs."""

    def __init__(self) -> None:
        self.expired = {"t1": 2}

    def __call__(self, path: str, token: str) -> bytes | int:
        if path == "/media.m3u8":
            return media(token)
        if path == "/init.bin":
            return INIT
        if path.startswith("/seg"):
            index = int(path.removeprefix("/seg").removesuffix(".bin"))
            if token not in self.expired and token not in ("t2", "t3", "t4"):
                return 403
            if index >= self.expired.get(token, len(SEGMENTS)):
                return 403
            return SEGMENTS[index]
        return 404


@pytest.fixture
def server():
    srv: Any = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.lock = threading.Lock()
    srv.requests = []
    srv.answer = CDN()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    thread.join(timeout=5)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(config.directories, "temp", tmp_path / "task_renewal")
    monkeypatch.setattr(config, "continue_downloads", False)
    monkeypatch.setattr(importlib.import_module("unshackle.core.downloaders.requests"), "MAX_ATTEMPTS", 1)
    DOWNLOAD_CANCELLED.clear()
    yield
    DOWNLOAD_CANCELLED.clear()


def tracks_for(srv: Any, token: str) -> Tracks:
    url = f"http://127.0.0.1:{srv.server_address[1]}/master.m3u8?token={token}"
    return HLS.from_text(master(token), url=url).to_tracks(language="en")


class Base(Service):
    """A Service with no constructor work; `tokens` are the tokens its renewals hand out, in order."""

    def __init__(self, srv: Any, tokens: list[str] | None = None) -> None:
        self.srv = srv
        self.tokens = list(tokens or [])
        self.get_tracks_calls = 0
        self.renew_calls = 0

    def get_titles(self) -> Any:
        raise NotImplementedError

    def get_tracks(self, title: Any) -> Tracks:
        self.get_tracks_calls += 1
        return tracks_for(self.srv, self.tokens.pop(0))

    def get_chapters(self, title: Any) -> Any:
        raise NotImplementedError


class Renewing(Base):
    def renew_tracks(self, title: Any) -> Tracks | None:
        self.renew_calls += 1
        return self.get_tracks(title)


def download(track: Video, service: Service) -> None:
    def run() -> None:
        track.download(
            session=Session(),
            prepare_drm=partial(lambda *a, **k: None),
            max_workers=1,
            progress=partial(lambda **k: None),
        )

    download_renewing(track, object(), service, run)


def segment_fetches(srv: Any) -> dict[str, list[str]]:
    fetches: dict[str, list[str]] = {}
    for path, token in srv.requests:
        if path.startswith("/seg"):
            fetches.setdefault(path, []).append(token)
    return fetches


def leftovers() -> list[Path]:
    return [path for path in config.directories.temp.parent.rglob("*") if path.is_file()]


@pytest.mark.parametrize("continuing", [False, True], ids=["fresh", "continue-downloads"])
@pytest.mark.parametrize("rolling", [False, True], ids=["merge-after", "rolling-merge"])
def test_expired_urls_renew_and_resume_without_refetching_kept_segments(
    server: Any, monkeypatch: pytest.MonkeyPatch, rolling: bool, continuing: bool
) -> None:
    monkeypatch.setattr(config, "merge_segments", rolling)
    monkeypatch.setattr(config, "continue_downloads", continuing)
    service = Renewing(server, ["t2"])
    track = tracks_for(server, "t1").videos[0]
    track_id = track.id

    download(track, service)

    assert service.renew_calls == 1
    assert track.path is not None and track.path.read_bytes() == INIT + b"".join(SEGMENTS)
    fetches = segment_fetches(server)
    assert fetches["/seg0.bin"] == ["t1"] and fetches["/seg1.bin"] == ["t1"]
    # a worker can still have segment 3 in flight with t1 when segment 2 expires; t1 got 403 for both
    assert fetches["/seg2.bin"] == ["t1", "t2"] and fetches["/seg3.bin"][-1:] == ["t2"]
    assert fetches["/seg3.bin"].count("t2") == 1
    assert "token=t2" in str(track.url) and track.id == track_id
    assert not DOWNLOAD_CANCELLED.is_set()
    assert leftovers() == [track.path]


def test_service_without_renew_tracks_fails_as_before(server: Any) -> None:
    service = Base(server, ["t2"])
    track = tracks_for(server, "t1").videos[0]

    with pytest.raises(HTTPError) as caught:
        download(track, service)

    assert caught.value.response.status_code == 403
    assert not supports_renewal(service)
    assert service.get_tracks_calls == 0
    assert {token for path, token in server.requests} == {"t1"}
    assert DOWNLOAD_CANCELLED.is_set()
    assert leftovers() == []


@pytest.mark.parametrize(
    "renewed",
    [
        pytest.param(lambda srv: Tracks(), id="no-match"),
        pytest.param(
            lambda srv: Tracks([*tracks_for(srv, "t2").videos, *tracks_for(srv, "t3").videos]), id="ambiguous"
        ),
    ],
)
def test_unmatched_renewal_aborts_without_mixing_renditions(server: Any, renewed: Any) -> None:
    class Refusing(Renewing):
        def renew_tracks(self, title: Any) -> Tracks | None:
            self.renew_calls += 1
            return renewed(self.srv)

    service = Refusing(server)
    track = tracks_for(server, "t1").videos[0]

    with pytest.raises(RenewalRefused) as caught:
        download(track, service)

    assert isinstance(caught.value.__cause__, HTTPError)
    assert service.renew_calls == 1
    assert {token for path, token in server.requests if path.startswith("/seg")} == {"t1"}
    assert "token=t1" in str(track.url)
    assert DOWNLOAD_CANCELLED.is_set()
    assert leftovers() == []


def test_renewal_budget_stops_an_endless_403(server: Any) -> None:
    server.answer.expired.update({"t2": 2, "t3": 2, "t4": 2})
    service = Renewing(server, ["t2", "t3", "t4"])
    track = tracks_for(server, "t1").videos[0]

    with pytest.raises(HTTPError) as caught:
        download(track, service)

    assert caught.value.response.status_code == 403
    assert service.renew_calls == MAX_RENEWALS
    assert segment_fetches(server)["/seg2.bin"] == ["t1", "t2", "t3"]
    assert segment_fetches(server)["/seg0.bin"] == ["t1"]
    assert DOWNLOAD_CANCELLED.is_set()
    assert leftovers() == []


def test_expiry_before_any_segment_does_not_renew(server: Any) -> None:
    server.answer.expired["t1"] = 0
    service = Renewing(server, ["t2"])
    track = tracks_for(server, "t1").videos[0]

    with pytest.raises(HTTPError):
        download(track, service)

    assert service.renew_calls == 0
    assert DOWNLOAD_CANCELLED.is_set()


def test_kept_segments_stay_for_the_next_run_with_continue_downloads(
    server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "continue_downloads", True)

    track = tracks_for(server, "t1").videos[0]
    with pytest.raises(HTTPError):
        download(track, Declining(server))

    kept = sorted(path.name for path in leftovers() if path.suffix == ".bin")
    assert kept == ["0.bin", "1.bin"]


class Declining(Renewing):
    def renew_tracks(self, title: Any) -> Tracks | None:
        self.renew_calls += 1
        return None


def fail_keeping_segments_for_the_next_run(server: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """Fail a download on segment 2 under continue_downloads, move to the task dir of the next run and return
    the ID its kept segments carry."""
    monkeypatch.setattr(config, "continue_downloads", True)
    track = tracks_for(server, "t1").videos[0]
    with pytest.raises(HTTPError):
        download(track, Declining(server))
    DOWNLOAD_CANCELLED.clear()
    server.requests.clear()
    monkeypatch.setattr(config.directories, "temp", config.directories.temp.with_name("task_next_run"))
    return track.id


def test_resumed_download_renews_when_its_first_missing_segment_expired(
    server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept_id = fail_keeping_segments_for_the_next_run(server, monkeypatch)
    server.answer.expired["t5"] = 2
    track = tracks_for(server, "t5").videos[0]
    track.id = kept_id  # a service whose track IDs ignore the URL token
    service = Renewing(server, ["t2"])

    download(track, service)

    assert service.renew_calls == 1
    assert track.path is not None and track.path.read_bytes() == INIT + b"".join(SEGMENTS)
    fetches = segment_fetches(server)
    assert "/seg0.bin" not in fetches and "/seg1.bin" not in fetches
    assert fetches["/seg2.bin"] == ["t5", "t2"]


def test_a_resumed_checkpoint_counts_as_progress_under_continue_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "continue_downloads", True)
    track = video()
    store = SegmentStore(track, tmp_path / "track_segments")
    store.cursor = 2  # a rolling-merge checkpoint of a prior run, whose segments the download skips
    scope = vod_renewal._Renewal(track)
    monkeypatch.setattr(vod_renewal._local, "scope", scope, raising=False)

    assert store.keeps
    assert scope.renews(HTTPError(response=_Response(403)))  # type: ignore[arg-type]


def test_a_run_without_continue_downloads_leaves_the_kept_segments_of_a_prior_run(
    server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept_id = fail_keeping_segments_for_the_next_run(server, monkeypatch)
    kept = sorted(path for path in leftovers() if path.suffix == ".bin")
    monkeypatch.setattr(config, "continue_downloads", False)
    track = tracks_for(server, "t1").videos[0]
    track.id = kept_id
    service = Renewing(server, ["t2"])

    download(track, service)

    assert service.renew_calls == 1
    assert segment_fetches(server)["/seg0.bin"] == ["t1"]
    assert sorted(path for path in leftovers() if path.suffix == ".bin") == kept


def test_a_segment_that_landed_before_the_expiry_counts_although_its_event_waits_in_the_queue(
    server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.answer.expired["t1"] = 1
    downloader = importlib.import_module("unshackle.core.downloaders.requests")
    # the consumer wakes only once every pending segment ended, so the failure meets the queued segment 0 event
    monkeypatch.setattr(downloader, "wait", lambda futures, **_: wait(futures, return_when=ALL_COMPLETED))
    service = Renewing(server, ["t2"])
    track = tracks_for(server, "t1").videos[0]

    download(track, service)

    assert service.renew_calls == 1
    assert segment_fetches(server)["/seg0.bin"] == ["t1"]
    assert not DOWNLOAD_CANCELLED.is_set()


def test_discard_keeps_cleaning_after_an_os_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_dir = tmp_path / "track_segments"
    save_dir.mkdir()
    output = tmp_path / "track"
    output.write_bytes(b"merged")
    store = SegmentStore(video(), save_dir)

    def busy(keep: bool) -> None:
        raise PermissionError("a worker still holds a segment")

    monkeypatch.setattr(store, "_sweep", busy)
    monkeypatch.setattr("unshackle.core.tracks.segment_store._output", lambda directory: output)

    store.discard()

    assert not output.exists()


def test_refresh_takes_the_session_of_the_renewed_track_also_when_it_has_none() -> None:
    track = video()
    track.session = Session()

    refresh(track, video(url="https://cdn.example/v/1080.m3u8?token=b"))

    assert track.session is None


def video(**overrides: Any) -> Video:
    shape: dict[str, Any] = dict(
        url="https://cdn.example/v/1080.m3u8?token=a",
        language="en",
        descriptor=Video.Descriptor.HLS,
        codec=Video.Codec.AVC,
        width=1920,
        height=1080,
        fps=25,
        bitrate=5_000_000,
    )
    shape.update(overrides)
    return Video(**shape)


def test_match_takes_the_one_track_of_the_same_shape() -> None:
    track = video(id_="v1")
    same = video(url="https://cdn.example/v/1080.m3u8?token=b", id_="other")
    renewed = Tracks([video(height=720, width=1280, id_="v720"), same, video(bitrate=3_000_000, id_="v3m")])

    assert match_track(track, renewed) is same


@pytest.mark.parametrize(
    "change",
    [
        {"height": 720},
        {"codec": Video.Codec.HEVC},
        {"range_": Video.Range.HDR10},
        {"fps": 50},
        {"bitrate": 5_000_001},
        {"language": "de"},
        {"descriptor": Video.Descriptor.DASH},
    ],
)
def test_match_refuses_a_different_rendition(change: dict[str, Any]) -> None:
    with pytest.raises(RenewalRefused):
        match_track(video(id_="v1"), Tracks([video(id_="v2", **change)]))


def test_match_reads_the_shape_the_service_gave_before_probes_and_copies_changed_it() -> None:
    track = video(id_="v1", range_=Video.Range.HDR10)
    sdh = Subtitle(url="https://cdn.example/s/en.vtt?token=a", language="en", sdh=True, id_="s1")
    remember_shapes(Tracks([track, sdh]))
    track.bitrate = 4_600_000  # --real-video-bitrate
    track.range = Video.Range.HDR10P  # the HDR10+ probe
    stripped = deepcopy(sdh)
    stripped.id += "_stripped"
    stripped.sdh = False
    same = video(url="https://cdn.example/v/1080.m3u8?token=b", id_="v1", range_=Video.Range.HDR10)
    renewed_sdh = Subtitle(url="https://cdn.example/s/en.vtt?token=b", language="en", sdh=True, id_="s1")
    renewed = Tracks([same, renewed_sdh])

    assert match_track(track, renewed) is same
    assert match_track(stripped, renewed) is renewed_sdh


def test_match_narrows_ambiguity_by_id_then_url_path_and_refuses_the_rest() -> None:
    track = video(id_="v1")
    by_id = video(url="https://cdn.example/x.m3u8?token=b", id_="v1")
    assert match_track(track, Tracks([by_id, video(id_="v2")])) is by_id

    by_path = video(url="https://cdn.example/v/1080.m3u8?token=c", id_="v3")
    assert match_track(track, Tracks([by_path, video(url="https://cdn.example/w.m3u8", id_="v4")])) is by_path

    with pytest.raises(RenewalRefused):
        match_track(track, Tracks([video(url="https://a.example/1.m3u8", id_="a"), video(url="https://b/2", id_="b")]))


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


@pytest.mark.parametrize(("status", "renews"), [(401, True), (403, True), (410, True), (404, False), (500, False)])
def test_expired_reads_the_status_through_the_cause_chain(status: int, renews: bool) -> None:
    error = HTTPError(response=_Response(status))  # type: ignore[arg-type]
    try:
        try:
            raise error
        except HTTPError as e:
            raise RuntimeError("wrapped") from e
    except RuntimeError as wrapped:
        assert expired(wrapped) is renews


def test_downloader_cancels_as_before_outside_a_renewal() -> None:
    assert vod_renewal._scope() is None
    assert holds_cancel(HTTPError(response=_Response(403))) is False  # type: ignore[arg-type]
