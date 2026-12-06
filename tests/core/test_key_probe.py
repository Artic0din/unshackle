"""The pre-download key probe judges a vault key on one encrypted fragment, with a real FFmpeg, before the bulk download.

The fixture is a 12 s H.264 clip that Shaka Packager splits into six 2 s DASH segments and
encrypts with CENC after a 4 s clear lead, so segments 1 and 2 are clear and 3 to 6 are
encrypted. A local HTTP server serves them and records every request.
"""

from __future__ import annotations

import subprocess
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pywidevine.pssh import PSSH

from tests.core.key_resolver import MemoryVault, resolver
from unshackle.core import binaries
from unshackle.core.config import config
from unshackle.core.constants import DOWNLOAD_CANCELLED, DownloadCancelled
from unshackle.core.drm import Widevine, key_probe
from unshackle.core.drm.key_probe import BUDGET, INCONCLUSIVE, Probe, Verdict, probe_key, settle
from unshackle.core.manifests import DASH, HLS
from unshackle.core.manifests import hls as hls_module
from unshackle.core.tracks import Video
from unshackle.core.tracks.track import DownloadContext
from unshackle.core.utils.subprocess import ffmpeg_decodes
from unshackle.core.vaults import Vaults
from unshackle.vaults.SQLite import SQLite

pytestmark = pytest.mark.skipif(
    not (binaries.FFMPEG and binaries.ShakaPackager and binaries.Mp4decrypt),
    reason="requires ffmpeg, shaka packager and mp4decrypt",
)

KID = UUID("00000000098ac6820000000000000000")
KEY = "13c795e9383efc0387c0bad6a10df73f"
BAD = "aa" * 16
IV = "0123456789abcdef"  # the packager's random IV would change the wrong-key noise on each run
SEGMENTS = 6
CLEAR_LEAD = 2  # segments


class Remote(SQLite):
    """A SQLite file standing in for a remote vault."""

    local = False


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory with the init segment and the six media segments of the encrypted clip."""
    tmp = tmp_path_factory.mktemp("key_probe")
    src = tmp / "src.mp4"
    subprocess.run(
        [str(binaries.FFMPEG), "-nostdin", "-v", "error", "-y", "-f", "lavfi"]
        + ["-i", "testsrc2=size=320x180:rate=24:duration=12", "-c:v", "libx264", "-preset", "veryfast"]
        + ["-pix_fmt", "yuv420p", "-x264-params", "keyint=48:min-keyint=48:scenecut=0", str(src)],
        check=True,
    )
    out = tmp / "dash"
    subprocess.run(
        [
            str(binaries.ShakaPackager),
            f"in={src},stream=video,init_segment={out / 'init.mp4'},segment_template={out / 'seg_$Number$.m4s'}",
            "--enable_raw_key_encryption",
            "--keys",
            f"label=:key_id={KID.hex}:key={KEY}",
            "--iv",
            IV,
            "--clear_lead",
            "4",
            "--segment_duration",
            "2",
            "--fragment_duration",
            "2",
        ],
        check=True,
        capture_output=True,
    )
    assert sorted(p.name for p in out.iterdir()) == ["init.mp4", *(f"seg_{i}.m4s" for i in range(1, SEGMENTS + 1))]
    return out


def segment(media: Path, i: int) -> bytes:
    return (media / f"seg_{i + 1}.m4s").read_bytes()


def widevine(key: str) -> Widevine:
    drm = Widevine(pssh=PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=[KID]))
    drm.content_keys[KID] = key
    return drm


def real_ffmpeg_errors(path: Path) -> str:
    """What ``ffmpeg -v error -i <path> -f null -`` prints: empty for a clean decode."""
    run = subprocess.run(
        [str(binaries.FFMPEG), "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    return run.stderr if run.returncode == 0 else f"exit {run.returncode}: {run.stderr}"


@pytest.fixture(autouse=True)
def probe_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    temp = tmp_path / "temp"
    monkeypatch.setattr(config, "decryption", "mp4decrypt")
    monkeypatch.setattr(config, "verify_keys_before_download", True)
    monkeypatch.setattr(config.directories, "temp", temp)
    return temp


def test_right_key_passes(media: Path) -> None:
    init = (media / "init.mp4").read_bytes()
    assert probe_key(widevine(KEY), init, partial(segment, media), 4) == Probe(Verdict.PASSED, frozenset({KID}))


def test_wrong_key_fails_on_the_first_encrypted_fragment(media: Path) -> None:
    fetched: list[int] = []

    def fragment(i: int) -> bytes:
        fetched.append(i)
        return segment(media, i)

    init = (media / "init.mp4").read_bytes()
    assert probe_key(widevine(BAD), init, fragment, 4) == Probe(Verdict.FAILED, frozenset({KID}))
    assert fetched == [0, 1, 2]  # the two clear-lead fragments, then the first encrypted one


def test_clear_lead_never_passes_a_wrong_key(media: Path, tmp_path: Path) -> None:
    init = (media / "init.mp4").read_bytes()
    # A clear-lead fragment decrypted with the wrong key decodes clean, so a pass on it would be false.
    lead = tmp_path / "lead.mp4"
    lead.write_bytes(init + segment(media, 0))
    widevine(BAD).decrypt(lead)
    assert real_ffmpeg_errors(lead) == ""
    assert ffmpeg_decodes(lead, video=True)

    assert probe_key(widevine(BAD), init, partial(segment, media), CLEAR_LEAD) == INCONCLUSIVE


def test_no_ffmpeg_or_a_failed_fetch_is_inconclusive(media: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    init = (media / "init.mp4").read_bytes()

    def broken(i: int) -> bytes:
        raise OSError("connection reset")

    assert probe_key(widevine(BAD), init, broken, 4) == INCONCLUSIVE
    monkeypatch.setattr(binaries, "FFMPEG", None)
    assert probe_key(widevine(BAD), init, partial(segment, media), 4) == INCONCLUSIVE


def test_cancel_stops_the_probe_and_removes_its_files(media: Path, probe_config: Path) -> None:
    init = (media / "init.mp4").read_bytes()

    def fragment(i: int) -> bytes:
        DOWNLOAD_CANCELLED.set()
        return segment(media, i)

    try:
        with pytest.raises(DownloadCancelled):
            probe_key(widevine(BAD), init, fragment, 4)
    finally:
        DOWNLOAD_CANCELLED.clear()
    assert list(probe_config.iterdir()) == []


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server: Any = self.server
        with server.lock:
            server.requests.append(self.path)
        file = server.root / self.path.lstrip("/")
        if self.path in server.routes:
            body = server.routes[self.path]
        elif file.is_file():
            body = file.read_bytes()
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def server(media: Path) -> Any:
    srv: Any = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.lock = threading.Lock()
    srv.requests = []
    srv.root = media
    srv.routes = {}
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    thread.join(timeout=5)


def mpd(srv: Any) -> str:
    return f"""<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT12S">
  <BaseURL>http://127.0.0.1:{srv.server_address[1]}/</BaseURL>
  <Period id="0">
    <AdaptationSet contentType="video" mimeType="video/mp4" lang="en">
      <Representation id="v0" codecs="avc1.64000c" bandwidth="266268" width="320" height="180">
        <SegmentTemplate timescale="12288" initialization="init.mp4" media="seg_$Number$.m4s" startNumber="1">
          <SegmentTimeline><S t="0" d="24576" r="{SEGMENTS - 1}"/></SegmentTimeline>
        </SegmentTemplate>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>"""


ALL = ["/init.mp4", *(f"/seg_{i}.m4s" for i in range(1, SEGMENTS + 1))]
PROBED = ["/init.mp4", "/seg_1.m4s", "/seg_2.m4s", "/seg_3.m4s"]  # the clear lead and the first encrypted fragment


WV_TAG = (
    '#EXT-X-KEY:METHOD=SAMPLE-AES-CTR,URI="data:text/plain;base64,'
    f'{PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=[KID]).dumps()}",'
    'KEYFORMAT="urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed",KEYFORMATVERSIONS="1"'
)


def hls_playlist(clear: list[str], none_tag: bool = False) -> bytes:
    """One EXT-X-MAP over the `clear` segments, then a Widevine EXT-X-KEY over the encrypted segments 3 to 6."""
    lines = ["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-TARGETDURATION:2", '#EXT-X-MAP:URI="init.mp4"']
    lines += ["#EXT-X-KEY:METHOD=NONE"] if none_tag else []
    for name in clear:
        lines += ["#EXTINF:2.0,", name]
    lines.append(WV_TAG)
    for i in range(CLEAR_LEAD + 1, SEGMENTS + 1):
        lines += ["#EXTINF:2.0,", f"seg_{i}.m4s"]
    lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines).encode()


def download(
    srv: Any, tmp_path: Path, vaults: Vaults, monkeypatch: pytest.MonkeyPatch, hls: bytes | None = None
) -> tuple[Path, list[list[str]]]:
    """Download the track, from the MPD or else from the `hls` playlist, with a vault-first licence, the CDM
    answering with the right key; return the output and the server requests made before each licence call."""
    monkeypatch.setattr(key_probe, "PROBE_HOOK", partial(settle, resolver(vaults, tag="SVC")))
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    if hls is None:
        track = DASH.from_text(mpd(srv), url=f"{base}m.mpd").to_tracks("en").videos[0]
        track.drm = [Widevine(pssh=PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=[KID]))]
    else:
        srv.routes["/v.m3u8"] = hls
        track = Video(url=f"{base}v.m3u8", language="en", descriptor=Video.Descriptor.HLS, codec=Video.Codec.AVC)
    seen: list[list[str]] = []

    def licence(drm: Widevine, track_kid: UUID | None = None) -> None:
        with srv.lock:
            seen.append(list(srv.requests))
        key, _ = vaults.get_key(KID)
        drm.content_keys[KID] = key or KEY

    ctx = DownloadContext(
        save_path=tmp_path / "out.mp4",
        save_dir=tmp_path / "v0_segments",
        progress=partial(lambda **kw: None),
        license_widevine=licence,
    )
    (DASH if hls is None else HLS).download_track(track, ctx)
    return ctx.save_path, seen


@pytest.mark.parametrize("decrypt_segments", [False, True], ids=["whole-file", "decrypt_segments"])
def test_bad_vault_key_is_replaced_before_the_bulk_download(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decrypt_segments: bool
) -> None:
    monkeypatch.setattr(config, "decrypt_segments", decrypt_segments)
    local = SQLite("local", tmp_path / "local.db")
    poisoned = Remote("poisoned", tmp_path / "poisoned.db")
    poisoned.add_key("SVC", KID, BAD)
    vaults = Vaults("SVC")
    vaults.vaults = [local, poisoned]

    out, seen = download(server, tmp_path, vaults, monkeypatch)
    vaults.wait_writes()

    # the licence step, then the fallback after the probe failed, with nothing past the probed fragment fetched
    assert seen == [["/init.mp4"], PROBED]
    assert local.is_bad_key(KID, BAD)
    assert local.get_key(KID, "SVC") == KEY  # the CDM key went to the local vault
    assert sorted(set(server.requests)) == sorted(ALL)
    assert real_ffmpeg_errors(out) == ""
    assert ffmpeg_decodes(out, video=True)


def test_bad_remote_key_with_no_local_vault_is_replaced_before_the_bulk_download(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poisoned = Remote("poisoned", tmp_path / "poisoned.db")
    poisoned.add_key("SVC", KID, BAD)
    vaults = Vaults("SVC")
    vaults.vaults = [poisoned]  # no local vault keeps the flag, so the run's own flag skips the pair

    out, seen = download(server, tmp_path, vaults, monkeypatch)
    vaults.wait_writes()

    assert seen == [["/init.mp4"], PROBED]
    assert vaults.proved_wrong(KID, BAD)
    assert sorted(set(server.requests)) == sorted(ALL)
    assert real_ffmpeg_errors(out) == ""


def test_valid_vault_key_passes_and_the_download_proceeds(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = SQLite("local", tmp_path / "local.db")
    good = Remote("good", tmp_path / "good.db")
    good.add_key("SVC", KID, KEY)
    vaults = Vaults("SVC")
    vaults.vaults = [local, good]

    out, seen = download(server, tmp_path, vaults, monkeypatch)

    assert len(seen) == 1  # no licence after the probe
    assert not local.is_bad_key(KID, KEY)
    assert sorted(set(server.requests)) == sorted(ALL)
    assert server.requests[: len(PROBED)] == PROBED  # the probe ran before the bulk download
    assert server.requests.count("/seg_3.m4s") == 2  # once by the probe, once by the bulk download
    assert real_ffmpeg_errors(out) == ""


def test_off_by_default_runs_no_probe(server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "verify_keys_before_download", False)
    poisoned = Remote("poisoned", tmp_path / "poisoned.db")
    poisoned.add_key("SVC", KID, BAD)
    vaults = Vaults("SVC")
    vaults.vaults = [poisoned]

    out, seen = download(server, tmp_path, vaults, monkeypatch)

    assert len(seen) == 1
    assert server.requests.count("/seg_3.m4s") == 1  # fetched only by the bulk download
    assert real_ffmpeg_errors(out) != ""  # the post-download check, not run here, is what catches it


def test_settle_ignores_licence_keys_and_inconclusive_probes() -> None:
    keys = resolver(tag="SVC")
    calls: list[str] = []

    def probe() -> Probe:
        calls.append("probe")
        return Probe(Verdict.FAILED, frozenset({KID}))

    settle(keys, widevine(BAD), None, KID, probe)  # a key from no vault: the licence is trusted
    assert calls == []

    poisoned = MemoryVault(local=False, name="poisoned")
    vaults = keys.vaults
    vaults.supplied(KID, BAD, poisoned)
    probed: list[str] = []

    def inconclusive() -> Probe:
        probed.append("probe")
        return INCONCLUSIVE

    settle(keys, widevine(BAD), None, KID, inconclusive)
    assert probed == ["probe"]
    assert vaults.source_of(KID, BAD) is poisoned  # an inconclusive probe flags nothing


def test_settle_replaces_a_key_a_sibling_track_already_proved_wrong() -> None:
    poisoned = MemoryVault({KID: BAD}, local=False, name="poisoned")
    vaults = Vaults("SVC")
    vaults.vaults = [poisoned]
    keys = resolver(vaults, tag="SVC")
    vaults.supplied(KID, BAD, poisoned)
    vaults.flag_bad_key(KID, BAD)  # the other track's probe failed the pair it shares with this one
    drm = widevine(BAD)
    licensed: list[UUID | None] = []

    def licence(drm: Widevine, track_kid: UUID | None = None) -> None:
        licensed.append(track_kid)
        drm.content_keys[KID] = KEY

    settle(keys, drm, licence, KID, lambda: pytest.fail("a pair already proved wrong needs no probe"))

    assert licensed == [KID]
    assert drm.content_keys == {KID: KEY}


@pytest.mark.parametrize("first", [1, CLEAR_LEAD], ids=["one-segment-period", "clear-lead-period"])
def test_dash_probes_only_the_segments_of_the_first_period(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: int
) -> None:
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    template = '<SegmentTemplate timescale="12288" initialization="init.mp4" media="seg_$Number$.m4s" startNumber="{n}" presentationTimeOffset="{t}"><SegmentTimeline><S t="{t}" d="24576" r="{r}"/></SegmentTimeline></SegmentTemplate>'
    periods = [
        ("0", "PT0S", f"PT{2 * first}S", 1, 0, first - 1),
        ("1", f"PT{2 * first}S", f"PT{2 * (SEGMENTS - first)}S", first + 1, 24576 * first, SEGMENTS - first - 1),
    ]
    manifest = f"""<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT12S">
  <BaseURL>{base}</BaseURL>
  {
        "".join(
            f'<Period id="{pid}" start="{start}" duration="{dur}"><AdaptationSet contentType="video" mimeType="video/mp4" lang="en">'
            f'<Representation id="v0" codecs="avc1.64000c" bandwidth="266268" width="320" height="180">'
            f"{template.format(n=n, t=t, r=r)}</Representation></AdaptationSet></Period>"
            for pid, start, dur, n, t, r in periods
        )
    }
</MPD>"""

    class Probed(Exception):
        pass

    def hook(drm: Any, licence: Any, track_kid: Any, probe: Any) -> None:
        raise Probed(probe())

    monkeypatch.setattr(key_probe, "PROBE_HOOK", hook)
    track = DASH.from_text(manifest, url=f"{base}m.mpd").to_tracks("en").videos[0]
    track.drm = [Widevine(pssh=PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=[KID]))]
    ctx = DownloadContext(
        save_path=tmp_path / "out.mp4",
        save_dir=tmp_path / "seg",
        progress=partial(lambda **kw: None),
        license_widevine=lambda drm, track_kid=None: drm.content_keys.__setitem__(KID, KEY),
    )

    # a one-segment first period still gets its probe, since the track has more segments
    with pytest.raises(Probed):
        DASH.download_track(track, ctx)
    # a later period can have its own init segment, which the first period's init must not decrypt
    assert [p for p in server.requests if p.startswith("/seg_")] == [f"/seg_{i}.m4s" for i in range(1, first + 1)]


def test_a_failed_init_fetch_skips_the_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(key_probe, "PROBE_HOOK", lambda *a: pytest.fail("no init, no probe"))

    def init() -> bytes:
        raise OSError("connection reset")

    key_probe.preflight(widevine(BAD), None, KID, init, [{"url": "a"}, {"url": "b"}], None)


def test_hls_probes_its_init_and_segment_requests_before_the_download(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    playlist = ["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-TARGETDURATION:2", '#EXT-X-MAP:URI="init.mp4"']
    for i in range(1, SEGMENTS + 1):
        playlist += ["#EXTINF:2.0,", f"seg_{i}.m4s"]
    playlist.append("#EXT-X-ENDLIST")
    server.routes = {"/v.m3u8": "\n".join(playlist).encode()}

    class Probed(Exception):
        pass

    def preflight(drm: Any, licence: Any, track_kid: Any, init: Any, urls: Any, session: Any) -> None:
        assert init() == (server.root / "init.mp4").read_bytes()
        assert [u["url"] for u in urls] == [f"{base}seg_{i}.m4s" for i in range(1, SEGMENTS + 1)]
        raise Probed

    monkeypatch.setattr(key_probe, "preflight", preflight)
    track = Video(url=f"{base}v.m3u8", language="en", descriptor=Video.Descriptor.HLS, codec=Video.Codec.AVC)
    ctx = DownloadContext(
        save_path=tmp_path / "out.mp4", save_dir=tmp_path / "seg", progress=partial(lambda **kw: None)
    )

    with pytest.raises(Probed):
        HLS.download_track(track, ctx)
    assert not any(path.startswith("/seg_") for path in server.requests)


@pytest.mark.parametrize("none_tag", [False, True], ids=["untagged-lead", "method-none-lead"])
def test_hls_clear_lead_bad_vault_key_is_replaced_before_the_bulk_download(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, none_tag: bool
) -> None:
    monkeypatch.setattr(config, "decrypt_segments", True)
    monkeypatch.setattr(config, "merge_segments", True)
    # two spans under one EXT-X-MAP: the probe runs, but neither per-segment decryption nor the rolling merge
    monkeypatch.setattr(hls_module, "make_decrypter", lambda *a, **kw: pytest.fail("no per-segment decryption"))
    local = SQLite("local", tmp_path / "local.db")
    poisoned = Remote("poisoned", tmp_path / "poisoned.db")
    poisoned.add_key("SVC", KID, BAD)
    vaults = Vaults("SVC")
    vaults.vaults = [local, poisoned]

    out, seen = download(server, tmp_path, vaults, monkeypatch, hls_playlist(["seg_1.m4s", "seg_2.m4s"], none_tag))
    vaults.wait_writes()

    # the licence step, then the fallback after the probe failed on segment 3, with no later segment fetched
    assert len(seen) == 2
    assert [path for path in seen[1] if path.startswith("/seg_")] == PROBED[1:]
    assert local.is_bad_key(KID, BAD)
    assert local.get_key(KID, "SVC") == KEY
    assert sorted(set(server.requests)) == sorted(["/v.m3u8", *ALL])
    assert ffmpeg_decodes(out, video=True)


def test_hls_clear_lead_past_the_budget_is_inconclusive(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear = [f"c{i}.m4s" for i in range(1, 6)]  # five clear segments: the first encrypted one is past the budget
    server.routes = {
        "/v.m3u8": hls_playlist(clear),
        **{f"/{name}": segment(server.root, i % CLEAR_LEAD) for i, name in enumerate(clear)},
    }
    verdicts: list[Probe] = []

    class Probed(Exception):
        pass

    def hook(drm: Any, licence: Any, track_kid: Any, probe: Any) -> None:
        verdicts.append(probe())
        raise Probed

    monkeypatch.setattr(key_probe, "PROBE_HOOK", hook)
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    track = Video(url=f"{base}v.m3u8", language="en", descriptor=Video.Descriptor.HLS, codec=Video.Codec.AVC)
    ctx = DownloadContext(
        save_path=tmp_path / "out.mp4",
        save_dir=tmp_path / "seg",
        progress=partial(lambda **kw: None),
        license_widevine=lambda drm, track_kid=None: drm.content_keys.__setitem__(KID, BAD),
    )

    with pytest.raises(Probed):
        HLS.download_track(track, ctx)
    assert verdicts == [INCONCLUSIVE]
    assert [path for path in server.requests if path.endswith(".m4s")] == [f"/{name}" for name in clear[:BUDGET]]


def test_remote_only_probe_skips_bad_service_and_generic_keys_to_reach_cdm(tmp_path: Path) -> None:
    bad_generic = "bb" * 16
    remote = Remote("remote", tmp_path / "remote.db")
    remote.add_key("SVC", KID, BAD)
    remote.add_key("generic", KID, bad_generic)
    vaults = Vaults("SVC")
    vaults.vaults = [remote]
    res = resolver(vaults, tag="SVC")

    drm = Widevine(pssh=PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=[KID]))
    cdm_calls = 0

    def licence(target: Widevine, track_kid: UUID | None = None) -> None:
        nonlocal cdm_calls
        key, _ = vaults.get_key(KID)
        if key:
            target.content_keys[KID] = key
            return
        cdm_calls += 1
        target.content_keys[KID] = KEY

    licence(drm, track_kid=KID)
    assert drm.content_keys[KID] == BAD

    def probe() -> Probe:
        verdict = Verdict.PASSED if drm.content_keys.get(KID) == KEY else Verdict.FAILED
        return Probe(verdict, frozenset({KID}))

    settle(res, drm, licence, KID, probe)
    assert drm.content_keys[KID] == KEY
    assert cdm_calls == 1
