"""The key tags and the init segment that apply to each wanted segment, at ``key_spans`` and in ``HLS.download_track``.

python-m3u8 puts an EXT-X-KEY on the next segment only. A ``--sample`` or an OnSegmentFilter that skipped that segment
made a track with a Widevine or PlayReady CDM write AES-128 ciphertext with no error. The downloads here run on real
AES-128 segments from a localhost server and compare the output with the plaintext.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import m3u8
import pytest
import requests
from pywidevine.pssh import PSSH

from tests.core.key_resolver import MemoryVault, resolver, vaults_of
from tests.core.test_all_drm import playready
from tests.core.test_clearkey import encrypt as aes_cbc
from tests.core.test_hls_licence_only_key_rotation import key_tag
from tests.core.test_resume_hls_integration import _Handler
from tests.core.test_resume_hls_integration import server as server  # noqa: F401
from unshackle.core import binaries
from unshackle.core.cdm.detect import cdm_type_stub
from unshackle.core.config import config
from unshackle.core.constants import DOWNLOAD_ALL_DRM, DOWNLOAD_CANCELLED, DOWNLOAD_LICENCE_ONLY
from unshackle.core.drm import ClearKey, Widevine
from unshackle.core.manifests import hls as hls_module
from unshackle.core.manifests.hls import HLS
from unshackle.core.manifests.hls_keys import key_spans
from unshackle.core.tracks import Audio
from unshackle.core.tracks.track import DownloadContext, Track

PLAIN = [bytes([0x41 + i]) * 752 for i in range(6)]
INIT = b"INIT" * 20
SEQUENCE = 7
KEYS = {"k1": bytes(range(16)), "k2": bytes(range(16, 32))}
K1, K2 = (f'#EXT-X-KEY:METHOD=AES-128,URI="{name}"' for name in KEYS)
NONE = "#EXT-X-KEY:METHOD=NONE"
MAP = '#EXT-X-MAP:URI="init.mp4"'
DISCONTINUITY_SEQUENCE = "#EXT-X-DISCONTINUITY-SEQUENCE:0"
SKD = '#EXT-X-KEY:METHOD=SAMPLE-AES,URI="skd://keys.example/a",KEYFORMAT="com.apple.streamingkeydelivery"'
SKD_B = SKD.replace("/a", "/b")
ID_A = '#EXT-X-KEY:METHOD=SAMPLE-AES,URI="id-a"'
ID_B = '#EXT-X-KEY:METHOD=SAMPLE-AES,URI="id-b",KEYFORMAT="Identity"'
KID_A, KID_B = UUID(int=0xA1), UUID(int=0xB2)
WV_A, WV_B = key_tag(KID_A), key_tag(KID_B)


def playlist(tags: dict[int, list[str]]) -> str:
    """A media playlist of 6 second segments, with `tags` before the segment of each index."""
    lines = ["#EXTM3U", "#EXT-X-VERSION:6", "#EXT-X-TARGETDURATION:6", f"#EXT-X-MEDIA-SEQUENCE:{SEQUENCE}"]
    for i in range(len(PLAIN)):
        lines += [*tags.get(i, []), "#EXTINF:6.0,", f"s{i}.ts"]
    return "\n".join([*lines, "#EXT-X-ENDLIST", ""])


@pytest.mark.parametrize(
    "tags, wanted, expected",
    [
        pytest.param({}, range(6), [(0, [], None)], id="no-tag"),
        pytest.param({0: [K1]}, range(6), [(0, ["k1"], None)], id="one-key"),
        pytest.param({0: [K1]}, [2, 3], [(0, ["k1"], None)], id="tag-before-the-window"),
        pytest.param({2: [K1]}, range(6), [(0, [], None), (2, ["k1"], None)], id="clear-lead"),
        pytest.param({2: [K1]}, [0, 1], [(0, [], None)], id="tag-after-the-window"),
        pytest.param(
            {0: [K1], 3: [K2]}, [0, 1, 4, 5], [(0, ["k1"], None), (2, ["k2"], None)], id="second-tag-on-a-skipped"
        ),
        pytest.param({0: [K1], 3: [K2]}, [0, 1, 2], [(0, ["k1"], None)], id="second-key-covers-none"),
        pytest.param({0: [K1], 3: [K2]}, [4], [(0, ["k2"], None)], id="first-key-covers-none"),
        pytest.param({0: [K1], 2: [NONE], 4: [K1]}, [0, 1, 4, 5], [(0, ["k1"], None)], id="clear-ad-tagged-again"),
        pytest.param({0: [K1], 2: [K2], 4: [K1]}, [0, 1, 4, 5], [(0, ["k1"], None)], id="keyed-ad-tagged-again"),
        pytest.param({0: [K1], 2: [NONE]}, [0, 1, 4], [(0, ["k1"], None), (2, [None], None)], id="clear-ad-not-tagged"),
        pytest.param({0: [K1], 2: [K1]}, range(6), [(0, ["k1"], None)], id="same-tag-again"),
        pytest.param({0: [SKD, WV_A]}, [3], [(0, ["skd", "data"], None)], id="two-systems"),
        pytest.param(
            {0: [WV_A, SKD], 3: [SKD_B]},
            range(6),
            [(0, ["data", "skd"], None), (3, ["data", "skd"], None)],
            id="other-system-stays-in-force",
        ),
        pytest.param(
            {0: [ID_A, SKD], 3: [ID_B]},
            range(6),
            [(0, ["id-a", "skd"], None), (3, ["id-b", "skd"], None)],
            id="identity-renewed",
        ),
        pytest.param({0: [WV_A, SKD], 3: [WV_A]}, range(6), [(0, ["data", "skd"], None)], id="first-tag-again"),
        pytest.param(
            {0: [ID_A], 1: [SKD]}, range(6), [(0, ["id-a"], None), (1, ["id-a", "skd"], None)], id="tag-on-each"
        ),
        pytest.param(
            {0: [SKD, DISCONTINUITY_SEQUENCE, ID_A], 1: [SKD_B]},
            range(6),
            [(0, ["skd", "id-a"], None), (1, ["skd", "id-a"], None)],
            id="lost-tag-beside-a-tag",
        ),
        pytest.param(
            {0: [SKD], 2: [K1], 4: [SKD_B]},
            range(6),
            [(0, ["skd"], None), (2, ["k1"], None), (4, ["skd"], None)],
            id="other-method",
        ),
        pytest.param(
            {0: [WV_A, SKD], 2: [NONE], 4: [SKD]},
            range(6),
            [(0, ["data", "skd"], None), (2, [None], None), (4, ["skd"], None)],
            id="none-ends-every-system",
        ),
        pytest.param(
            {0: [MAP, K1], 3: [MAP.replace("init", "next")]},
            [1, 4],
            [(0, ["k1"], "init.mp4"), (1, ["k1"], "next.mp4")],
            id="second-init",
        ),
        pytest.param({0: [K1, DISCONTINUITY_SEQUENCE]}, range(6), [(0, ["k1"], None)], id="lost-tag"),
        pytest.param({0: [SKD, K1, DISCONTINUITY_SEQUENCE]}, range(6), [(0, ["skd", "k1"], None)], id="lost-tags"),
        pytest.param({0: [K1, DISCONTINUITY_SEQUENCE]}, [2], [(0, ["k1"], None)], id="lost-tag-before-the-window"),
        pytest.param(
            {0: [K1, DISCONTINUITY_SEQUENCE], 3: [K2]},
            range(6),
            [(0, ["k1"], None), (3, ["k2"], None)],
            id="lost-tag-then-a-key",
        ),
        pytest.param({0: [K1, DISCONTINUITY_SEQUENCE, K2]}, range(6), [(0, ["k2"], None)], id="lost-tag-replaced"),
        pytest.param({0: [K1]}, [], [], id="nothing-wanted"),
    ],
)
def test_key_spans(tags: dict[int, list[str]], wanted: Any, expected: list[Any]) -> None:
    manifest = m3u8.loads(playlist(tags), uri="https://example.test/media.m3u8")

    spans = key_spans(manifest, [manifest.segments[i] for i in wanted])

    found = [
        (s.start, [k.uri and k.uri.split(":")[0] for k in s.keys], s.init_section and s.init_section.uri) for s in spans
    ]
    assert found == expected


def keys_requested(server: Any) -> list[str]:
    return [path[1:] for path in server.requests if path[1:] in KEYS]


@pytest.fixture(autouse=True)
def clean_run(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No state of an earlier download, and no check of CENC output: those segments are plaintext."""
    monkeypatch.setattr(hls_module, "check_decrypted", lambda *args: None)
    DOWNLOAD_CANCELLED.clear()
    yield
    DOWNLOAD_CANCELLED.clear()
    DOWNLOAD_LICENCE_ONLY.clear()


def encrypt(i: int, key: str | None) -> bytes:
    """Segment `i` under `key`, with the media sequence number as its IV."""
    if key is None:
        return PLAIN[i]
    return aes_cbc(PLAIN[i], KEYS[key], (SEQUENCE + i).to_bytes(16, "big"))


def download(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tags: dict[int, list[str]],
    keys: Sequence[str | None] = (None,) * len(PLAIN),
    *,
    cdm: Any,
    sample: tuple[int, int] | None = None,
    drop: tuple[int, ...] = (),
    licence: Any = None,
    drm: list[Any] | None = None,
    routes: dict[str, bytes] | None = None,
) -> bytes:
    """Run HLS.download_track on segments encrypted with `keys`, for a track with DRM `drm`; return the output.

    `routes` replaces what the server sends for those paths, such as real media in place of a segment.
    """
    server.routes |= {"/init.mp4": INIT, **{f"/{name}": key for name, key in KEYS.items()}}
    server.routes["/media.m3u8"] = playlist(tags).encode()
    for i, key in enumerate(keys):
        server.routes[f"/s{i}.ts"] = encrypt(i, key)
    server.routes |= routes or {}
    track = Audio(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
        codec=Audio.Codec.AAC,
        drm=drm,
    )
    track.OnSegmentFilter = lambda segment: segment.uri in {f"s{i}.ts" for i in drop}
    monkeypatch.setattr(config, "sample", sample)
    ctx = DownloadContext(
        save_path=tmp_path / "audio.ts",
        save_dir=tmp_path / "audio_segments",
        progress=lambda **_: None,
        session=requests.Session(),
        license_widevine=licence or (lambda drm, track_kid=None: pytest.fail("a licence was requested")),
        cdm=cdm,
        max_workers=2,
        fairplay_bridge=True,
    )
    HLS.download_track(track, ctx)
    return ctx.save_path.read_bytes() if ctx.save_path.exists() else b""


ONE_KEY: list[str | None] = ["k1"] * 6
TWO_KEYS: list[str | None] = ["k1"] * 3 + ["k2"] * 3


@pytest.mark.parametrize("cdm", ["widevine", "playready", None])
@pytest.mark.parametrize(
    "tags, keys, sample, drop, wanted, requested",
    [
        pytest.param({0: [K1]}, ONE_KEY, None, (), range(6), ["k1"], id="whole-track"),
        pytest.param({2: [K1]}, [None, None, "k1", "k1", "k1", "k1"], None, (), range(6), ["k1"], id="clear-lead"),
        pytest.param(
            {0: [K1], 2: [NONE], 4: [K2]},
            ["k1", "k1", None, None, "k2", "k2"],
            None,
            (),
            range(6),
            ["k1", "k2"],
            id="clear-ad-then-a-new-key",
        ),
        pytest.param({0: [K1]}, ONE_KEY, (12, 24), (), [2, 3], ["k1"], id="sample-past-the-tag"),
        pytest.param({0: [K1]}, ONE_KEY, None, (0,), range(1, 6), ["k1"], id="filter-drops-the-tagged-segment"),
        pytest.param({0: [K1]}, ONE_KEY, (6, 12), (0,), [2], ["k1"], id="filter-and-sample"),
        pytest.param({0: [K1], 3: [K2]}, TWO_KEYS, (24, 30), (), [4], ["k2"], id="sample-in-the-second-key"),
        pytest.param({0: [K1], 3: [K2]}, TWO_KEYS, (0, 18), (), [0, 1, 2], ["k1"], id="sample-in-the-first-key"),
        pytest.param(
            {0: [K1], 3: [K2]}, TWO_KEYS, None, (3,), [0, 1, 2, 4, 5], ["k1", "k2"], id="filter-drops-the-second-tag"
        ),
        pytest.param({0: [K1], 3: [K2]}, TWO_KEYS, None, (0, 1, 2), [3, 4, 5], ["k2"], id="filter-drops-the-first-key"),
        pytest.param(
            {0: [K1], 2: [NONE], 4: [K1]},
            ["k1", "k1", None, None, "k1", "k1"],
            None,
            (2, 3),
            [0, 1, 4, 5],
            ["k1"],
            id="clear-ad-dropped",
        ),
        pytest.param(
            {0: [K1], 2: [K2], 4: [K1]},
            ["k1", "k1", "k2", "k2", "k1", "k1"],
            None,
            (2, 3),
            [0, 1, 4, 5],
            ["k1"],
            id="keyed-ad-dropped",
        ),
        pytest.param(
            {0: [K1], 3: [NONE]},
            ["k1", "k1", "k1", None, None, None],
            None,
            (3,),
            [0, 1, 2, 4, 5],
            ["k1"],
            id="filter-drops-the-none-tag",
        ),
        pytest.param(
            {0: [K1, DISCONTINUITY_SEQUENCE]},
            ONE_KEY,
            None,
            (),
            range(6),
            ["k1"],
            id="tag-before-discontinuity-sequence",
        ),
    ],
)
def test_aes_128_output_is_the_plaintext(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cdm: str | None,
    tags: dict[int, list[str]],
    keys: list[str | None],
    sample: tuple[int, int] | None,
    drop: tuple[int, ...],
    wanted: Any,
    requested: list[str],
) -> None:
    stub = cdm_type_stub(cdm) if cdm else None

    output = download(server, tmp_path, monkeypatch, tags, keys, cdm=stub, sample=sample, drop=drop)

    assert output == b"".join(PLAIN[i] for i in wanted)
    assert keys_requested(server) == requested


@pytest.mark.parametrize(
    "iv_attribute, ivs",
    [
        pytest.param("", [(SEQUENCE + i).to_bytes(16, "big") for i in range(6)], id="missing-is-the-media-sequence"),
        pytest.param(",IV=0x01", [(1).to_bytes(16, "big")] * 6, id="short"),
        pytest.param(",IV=0x1", [(1).to_bytes(16, "big")] * 6, id="odd-digit-count"),
        pytest.param(",IV=0X01", [(1).to_bytes(16, "big")] * 6, id="uppercase-prefix"),
    ],
)
def test_aes_128_explicit_iv_is_a_128_bit_integer(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iv_attribute: str, ivs: list[bytes]
) -> None:
    """RFC 8216 §4.3.2.4: an explicit IV is a 128-bit integer for every segment; without one each IV is §5.2's."""
    segments = {f"/s{i}.ts": aes_cbc(PLAIN[i], KEYS["k1"], iv) for i, iv in enumerate(ivs)}

    output = download(server, tmp_path, monkeypatch, {0: [K1 + iv_attribute]}, cdm=None, routes=segments)

    assert output == b"".join(PLAIN)


def test_aes_128_fmp4_is_decrypted_past_the_tag(server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One init segment and no tag in the window is also the shape that a rolling merge takes."""
    monkeypatch.setattr(config, "merge_segments", True)

    output = download(
        server,
        tmp_path,
        monkeypatch,
        {0: [MAP, K1]},
        ONE_KEY,
        cdm=cdm_type_stub("widevine"),
        sample=(12, 24),
    )

    assert output == INIT + PLAIN[2] + PLAIN[3]


class ServiceCookieKeys(_Handler):
    """Refuses a key request with no service cookie, as a cookie-protected key URI does."""

    def do_GET(self) -> None:
        if self.path[1:] in KEYS and self.headers.get("Cookie") != "auth=ok":
            with self.server.lock:  # type: ignore[attr-defined]
                self.server.requests.append(f"{self.path} refused")  # type: ignore[attr-defined]
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        super().do_GET()


def test_a_master_aes_128_session_key_is_fetched_by_the_download_with_the_service_cookies(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #176: track discovery requests no key, and the download fetches it with the session that holds the cookie."""
    server.RequestHandlerClass = ServiceCookieKeys
    server.routes |= {"/k1": KEYS["k1"], "/media.m3u8": playlist({0: [K1]}).encode()}
    server.routes |= {f"/s{i}.ts": encrypt(i, "k1") for i in range(len(PLAIN))}
    master = (
        '#EXTM3U\n#EXT-X-SESSION-KEY:METHOD=AES-128,URI="k1"\n#EXT-X-STREAM-INF:BANDWIDTH=1000,CODECS="mp4a.40.2"\n'
    )
    url = f"http://127.0.0.1:{server.server_address[1]}/master.m3u8"

    track = HLS.from_text(master + "media.m3u8\n", url).to_tracks("en").audio[0]

    assert server.requests == []
    session = requests.Session()
    session.cookies.set("auth", "ok")
    monkeypatch.setattr(config, "sample", None)
    ctx = DownloadContext(
        save_path=tmp_path / "audio.ts",
        save_dir=tmp_path / "audio_segments",
        progress=lambda **_: None,
        session=session,
        license_widevine=lambda drm, track_kid=None: pytest.fail("a licence was requested"),
        cdm=None,
        max_workers=2,
    )
    HLS.download_track(track, ctx)

    assert ctx.save_path.read_bytes() == b"".join(PLAIN)
    assert [path for path in server.requests if "k1" in path] == ["/k1"]


TWO_WV = {0: [WV_A], 3: [WV_B]}


@pytest.mark.parametrize(
    "sample, drop, kids",
    [
        pytest.param(None, (), [KID_A, KID_B], id="whole-track"),
        pytest.param(None, (3,), [KID_A, KID_B], id="filter-drops-the-second-tag"),
        pytest.param((24, 30), (), [KID_B], id="sample-in-the-second-key"),
        pytest.param((0, 18), (), [KID_A], id="sample-in-the-first-key"),
        pytest.param(None, (0, 1, 2), [KID_B], id="filter-drops-the-first-key"),
        pytest.param(None, (3, 4, 5), [KID_A], id="filter-drops-the-second-key"),
    ],
)
@pytest.mark.parametrize("licence_only", [True, False], ids=["licence-only", "download"])
def test_only_the_keys_of_the_wanted_segments_are_licensed_and_applied(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    licence_only: bool,
    sample: tuple[int, int] | None,
    drop: tuple[int, ...],
    kids: list[UUID],
) -> None:
    licensed: list[UUID | None] = []
    decrypted: list[UUID] = []

    def licence(drm: Widevine, track_kid: UUID | None = None) -> None:
        licensed.append(track_kid)
        drm.content_keys.update({kid: "01" * 16 for kid in drm.kids})

    monkeypatch.setattr(
        hls_module, "decrypt_track", lambda drm, path, *args, **kwargs: decrypted.append(next(iter(drm.content_keys)))
    )
    if licence_only:
        DOWNLOAD_LICENCE_ONLY.set()

    download(
        server,
        tmp_path,
        monkeypatch,
        TWO_WV,
        cdm=cdm_type_stub("widevine"),
        sample=sample,
        drop=drop,
        licence=licence,
    )

    assert licensed == kids
    assert decrypted == ([] if licence_only else kids)


@pytest.mark.parametrize(
    "discontinuity, drop",
    [
        pytest.param(["#EXT-X-DISCONTINUITY"], (), id="no-filter"),
        pytest.param(["#EXT-X-DISCONTINUITY"], (3,), id="filter-drops-the-second-tag"),
        pytest.param([], (), id="no-discontinuity"),
    ],
)
def test_each_key_decrypts_behind_its_own_init_segment(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, discontinuity: list[str], drop: tuple[int, ...]
) -> None:
    """A dropped EXT-X-DISCONTINUITY starts no new block, so the key change alone separates the two init segments."""
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: None)
    server.routes |= {"/first.mp4": b"first", "/later.mp4": b"later"}
    first, later = (MAP.replace("init", name) for name in ("first", "later"))
    heads: list[bytes] = []
    monkeypatch.setattr(
        hls_module, "decrypt_track", lambda drm, path, *args, **kwargs: heads.append(path.read_bytes()[:5])
    )
    monkeypatch.setattr(HLS, "merge_segments", lambda segments, save_path, progress, durations: save_path.touch())

    download(
        server,
        tmp_path,
        monkeypatch,
        {0: [first, WV_A], 3: [*discontinuity, later, WV_B]},
        cdm=cdm_type_stub("widevine"),
        drop=drop,
        licence=lambda drm, track_kid=None: None,
    )

    assert heads == [b"first", b"later"]


def test_a_clear_lead_keeps_its_init_and_skips_the_decrypt_pass(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: None)
    passes: list[bytes] = []
    monkeypatch.setattr(
        hls_module, "decrypt_track", lambda drm, path, *args, **kwargs: passes.append(path.read_bytes())
    )

    output = download(
        server,
        tmp_path,
        monkeypatch,
        {0: [MAP], 2: [WV_A]},
        cdm=cdm_type_stub("widevine"),
        licence=lambda drm, track_kid=None: None,
    )

    assert passes == [INIT + b"".join(PLAIN[2:])]
    assert output == INIT + PLAIN[0] + PLAIN[1] + INIT + b"".join(PLAIN[2:])


FIRST, LATER = (MAP.replace("init", name) for name in ("first", "later"))
INITS = {"I": INIT, "F": b"first", "L": b"later"}


def layout(text: str) -> bytes:
    """The bytes `text` spells: a digit is that plaintext segment, and I, F and L are the init segments."""
    return b"".join(PLAIN[int(c)] if c.isdigit() else INITS[c] for c in text.replace(" ", ""))


@pytest.mark.parametrize(
    "tags, passes, output",
    [
        pytest.param({0: [MAP, WV_A], 4: [NONE]}, ["I0123"], "I0123 45", id="clear-tail"),
        pytest.param({0: [MAP], 2: [WV_A], 4: [NONE]}, ["I23"], "I01 I23 45", id="clear-lead-and-tail"),
        pytest.param({0: [MAP, WV_A], 2: [NONE], 4: [WV_B]}, ["I01", "I45"], "I01 23 I45", id="clear-ad"),
        pytest.param({0: [FIRST], 1: [LATER], 2: [WV_A]}, ["L2345"], "F0 L1 L2345", id="init-change-in-the-clear-lead"),
        pytest.param({0: [FIRST, WV_A], 2: [NONE, LATER]}, ["F01"], "F01 L2345", id="clear-tail-with-another-init"),
        pytest.param(
            {0: [MAP, WV_A], 2: [NONE], 4: ["#EXT-X-DISCONTINUITY", WV_B]},
            ["I01", "I45"],
            "I01 23 I45",
            id="discontinuity-after-a-clear-span",
        ),
    ],
)
def test_a_clear_span_has_its_own_init_segment_unless_the_span_before_ends_on_the_same_one(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tags: dict[int, list[str]],
    passes: list[str],
    output: str,
) -> None:
    """A decrypted span starts with the init segment the decrypter wrote, which the clear fragments after it can use."""
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: None)
    server.routes |= {"/first.mp4": b"first", "/later.mp4": b"later"}
    decrypted: list[bytes] = []
    monkeypatch.setattr(
        hls_module, "decrypt_track", lambda drm, path, *args, **kwargs: decrypted.append(path.read_bytes())
    )
    monkeypatch.setattr(
        HLS,
        "merge_segments",
        lambda segments, save_path, progress, durations: save_path.write_bytes(
            b"".join(s.read_bytes() for s in segments)
        ),
    )

    result = download(
        server, tmp_path, monkeypatch, tags, cdm=cdm_type_stub("widevine"), licence=lambda drm, track_kid=None: None
    )

    assert decrypted == [layout(text) for text in passes]
    assert result == layout(output)


@pytest.mark.parametrize(
    "sample, drop", [pytest.param((0, 12), (), id="sample"), pytest.param(None, (2, 3, 4, 5), id="filter")]
)
@pytest.mark.parametrize(
    "tags, system, output",
    [
        pytest.param({0: [MAP], 2: [WV_A]}, "widevine", "I01", id="widevine"),
        pytest.param({2: [K1]}, "aes-128", "01", id="aes-128"),
    ],
)
def test_a_window_of_the_clear_lead_skips_the_drm_of_the_track(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tags: dict[int, list[str]],
    system: str,
    output: str,
    sample: tuple[int, int] | None,
    drop: tuple[int, ...],
) -> None:
    """The segments before the first EXT-X-KEY are clear, as they are when the whole track downloads."""
    drm = (
        Widevine(pssh=PSSH.new(key_ids=[KID_A], system_id=PSSH.SystemId.Widevine))
        if system == "widevine"
        else ClearKey(KEYS["k1"])
    )
    monkeypatch.setattr(
        hls_module, "decrypt_track", lambda drm, path, *args, **kwargs: pytest.fail("a clear segment was decrypted")
    )
    handed_on: list[Any] = []
    complete = hls_module.complete_track
    monkeypatch.setattr(
        hls_module,
        "complete_track",
        lambda track, *args, **kwargs: handed_on.append(track.drm) or complete(track, *args, **kwargs),
    )

    result = download(
        server, tmp_path, monkeypatch, tags, cdm=cdm_type_stub("widevine"), sample=sample, drop=drop, drm=[drm]
    )

    assert result == layout(output)
    assert handed_on == [None]


def widevine_a() -> Widevine:
    return Widevine(pssh=PSSH.new(key_ids=[KID_A], system_id=PSSH.SystemId.Widevine))


@pytest.mark.parametrize(
    "tags, drop, drm, output",
    [
        pytest.param({0: [FIRST], 1: [LATER]}, (), False, "F0 L12345", id="whole-track"),
        pytest.param({0: [FIRST], 1: [LATER]}, (2, 3, 4, 5), False, "F0 L1", id="filter"),
        pytest.param({0: [FIRST], 1: [LATER], 2: [WV_A]}, (2, 3, 4, 5), True, "F0 L1", id="window-of-the-clear-lead"),
    ],
)
def test_a_clear_track_keeps_each_init_segment_with_its_own_segments(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tags: dict[int, list[str]],
    drop: tuple[int, ...],
    drm: bool,
    output: str,
) -> None:
    """A new EXT-X-MAP with no EXT-X-DISCONTINUITY ends the clear span before it, as a new key tag does."""
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: None)
    server.routes |= {"/first.mp4": b"first", "/later.mp4": b"later"}
    monkeypatch.setattr(
        hls_module, "decrypt_track", lambda *args, **kwargs: pytest.fail("a clear segment was decrypted")
    )

    result = download(
        server,
        tmp_path,
        monkeypatch,
        tags,
        cdm=cdm_type_stub("widevine"),
        drop=drop,
        drm=[widevine_a()] if drm else None,
    )

    assert result == layout(output)


def test_the_drm_of_a_track_with_no_key_tag_stays_in_force_at_a_new_init_segment(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A DRM from the service, with no EXT-X-KEY tag, decrypts each init segment with its own segments."""
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: None)
    server.routes |= {"/first.mp4": b"first", "/later.mp4": b"later"}
    passes: list[bytes] = []
    monkeypatch.setattr(
        hls_module, "decrypt_track", lambda drm, path, *args, **kwargs: passes.append(path.read_bytes())
    )
    licensed: list[UUID | None] = []

    result = download(
        server,
        tmp_path,
        monkeypatch,
        {0: [FIRST], 1: [LATER]},
        cdm=cdm_type_stub("widevine"),
        drm=[widevine_a()],
        licence=lambda drm, track_kid=None: licensed.append(track_kid),
    )

    assert licensed == [KID_A]
    assert passes == [layout("F0"), layout("L12345")]
    assert result == layout("F0 L12345")


def hls_fragments(out: Path, *x264: str) -> list[bytes]:
    """The init segment and the six 1 s fragments FFmpeg's HLS muxer writes for 6 s of 10 fps H.264."""
    out.mkdir()
    subprocess.run(
        [
            *(str(binaries.FFMPEG), "-nostdin", "-v", "error", "-f", "lavfi"),
            *("-i", "testsrc2=size=160x90:rate=10:duration=6"),
            *("-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", *x264),
            *("-f", "hls", "-hls_segment_type", "fmp4", "-hls_time", "1"),
            *("-hls_segment_filename", str(out / "%d.m4s"), str(out / "media.m3u8")),
        ],
        check=True,
    )
    return [(out / "init.mp4").read_bytes(), *((out / f"{i}.m4s").read_bytes() for i in range(len(PLAIN)))]


@pytest.mark.skipif(binaries.FFMPEG is None or binaries.FFProbe is None, reason="requires ffmpeg and ffprobe")
def test_a_clear_track_across_an_init_change_decodes_with_ffmpeg(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real H.264 fragments across an EXT-X-MAP change with no EXT-X-DISCONTINUITY decode with no error.

    Two encodes of one source give the init segments: High profile for the first fragment, then Baseline, whose
    fragments carry their own SPS and PPS. FFmpeg reads the first moov only (#107), so the first fragment decodes only
    behind its own init segment.
    """
    gop = "keyint=10:min-keyint=10:scenecut=0"
    init_f, first, *_ = hls_fragments(tmp_path / "f", "-profile:v", "high", "-x264-params", f"{gop}:bframes=0")
    init_l, _, *later = hls_fragments(
        tmp_path / "l", "-profile:v", "baseline", "-x264-params", f"{gop}:repeat-headers=1"
    )
    routes = {"/first.mp4": init_f, "/later.mp4": init_l} | {f"/s{i}.ts": f for i, f in enumerate([first, *later])}
    output = tmp_path / "track.mp4"

    output.write_bytes(download(server, tmp_path, monkeypatch, {0: [FIRST], 1: [LATER]}, cdm=None, routes=routes))

    errors = subprocess.run(
        [str(binaries.FFMPEG), "-nostdin", "-v", "error", "-i", str(output), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    probe = json.loads(
        subprocess.run(
            [str(binaries.FFProbe), "-v", "error", "-count_frames", "-select_streams", "v:0"]
            + ["-show_entries", "stream=nb_read_frames", "-of", "json", str(output)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert errors == ""
    assert int(probe["streams"][0]["nb_read_frames"]) == 60


@pytest.mark.parametrize("discontinuity", [[], ["#EXT-X-DISCONTINUITY"]], ids=["no-discontinuity", "discontinuity"])
@pytest.mark.parametrize(
    "later_kid, licensed_kids, later_keys",
    [
        pytest.param(KID_B, [KID_A, KID_B], {KID_A, KID_B}, id="another-key-id"),
        pytest.param(KID_A, [KID_A], {KID_A}, id="the-same-key-id"),
    ],
)
def test_each_init_segment_under_one_key_tag_decrypts_with_the_key_of_its_own_key_id(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    discontinuity: list[str],
    later_kid: UUID,
    licensed_kids: list[UUID],
    later_keys: set[UUID],
) -> None:
    """A tag and an init Key ID make one licence: a new init segment under the same tag can name another Key ID."""
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: {b"first": KID_A, b"later": later_kid}[data])
    server.routes |= {"/first.mp4": b"first", "/later.mp4": b"later"}
    first, later = (MAP.replace("init", name) for name in ("first", "later"))
    licensed: list[UUID | None] = []
    decrypted: list[tuple[bytes, set[UUID]]] = []

    def licence(drm: Widevine, track_kid: UUID | None = None) -> None:
        licensed.append(track_kid)
        assert track_kid is not None
        drm.content_keys[track_kid] = track_kid.hex

    monkeypatch.setattr(
        hls_module,
        "decrypt_track",
        lambda drm, path, *args, **kwargs: decrypted.append((path.read_bytes()[:5], set(drm.content_keys))),
    )
    monkeypatch.setattr(HLS, "merge_segments", lambda segments, save_path, progress, durations: save_path.touch())

    download(
        server,
        tmp_path,
        monkeypatch,
        {0: [first, WV_A], 3: [*discontinuity, later]},
        cdm=cdm_type_stub("widevine"),
        licence=licence,
    )

    assert licensed == licensed_kids
    assert decrypted == [(b"first", {KID_A}), (b"later", later_keys)]


@pytest.mark.parametrize("mapped", [True, False], ids=["two-keys-one-init", "one-key-no-init"])
def test_a_rotation_or_a_missing_init_segment_keeps_the_post_merge(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapped: bool
) -> None:
    """A rolling merge decrypts the whole file with the content keys of the first licence only."""
    monkeypatch.setattr(config, "merge_segments", True)
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: None)
    rolling: list[bool] = []
    fetch = hls_module.fetch_segments
    monkeypatch.setattr(
        hls_module,
        "fetch_segments",
        lambda *args, **kwargs: rolling.append(kwargs["rolling"]) or fetch(*args, **kwargs),
    )
    monkeypatch.setattr(hls_module, "decrypt_track", lambda *args, **kwargs: None)

    download(
        server,
        tmp_path,
        monkeypatch,
        {0: [MAP, WV_A], 3: [WV_B]} if mapped else {0: [WV_A]},
        cdm=cdm_type_stub("widevine"),
        licence=lambda drm, track_kid=None: None,
    )

    assert rolling == [False]


def test_the_first_key_of_the_wanted_segments_is_licensed_before_a_segment_request(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits: list[list[str]] = []
    monkeypatch.setattr(hls_module, "decrypt_track", lambda *args, **kwargs: None)

    download(
        server,
        tmp_path,
        monkeypatch,
        {0: [WV_A]},
        cdm=cdm_type_stub("widevine"),
        sample=(12, 24),
        licence=lambda drm, track_kid=None: hits.append(list(server.requests)),
    )

    assert hits == [["/media.m3u8"]]


@pytest.mark.parametrize(
    "lead, sample, drop",
    [
        pytest.param(WV_A, (24, 30), (), id="sample-in-the-second-key"),
        pytest.param("", None, (), id="clear-lead"),
        pytest.param("", None, (0,), id="filter-in-the-clear-lead"),
    ],
)
def test_the_first_licence_reads_the_init_segment_of_its_own_key(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lead: str,
    sample: tuple[int, int] | None,
    drop: tuple[int, ...],
) -> None:
    """The Key ID comes from the init segment of the licensed key, not from the first one of the playlist."""
    DOWNLOAD_LICENCE_ONLY.set()
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: {b"first": KID_A, b"later": KID_B}[data])
    server.routes |= {"/first.mp4": b"first", "/later.mp4": b"later"}
    first, later = (MAP.replace("init", name) for name in ("first", "later"))
    licensed: list[UUID | None] = []

    download(
        server,
        tmp_path,
        monkeypatch,
        {0: [first, lead], 3: [later, WV_B]},
        cdm=cdm_type_stub("widevine"),
        sample=sample,
        drop=drop,
        licence=lambda drm, track_kid=None: licensed.append(track_kid),
    )

    assert licensed == [KID_B]
    assert "/first.mp4" not in server.requests


@pytest.mark.parametrize(
    "tags",
    [
        pytest.param({0: [MAP, SKD]}, id="first-segment"),
        pytest.param({0: [MAP, SKD, DISCONTINUITY_SEQUENCE]}, id="lost"),
        pytest.param({0: [MAP, WV_A], 2: [NONE], 3: [SKD]}, id="second-key"),
    ],
)
@pytest.mark.parametrize("cdm", ["widevine", None])
def test_a_tag_unshackle_cannot_license_is_refused_before_a_segment(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cdm: str | None, tags: dict[int, list[str]]
) -> None:
    with pytest.raises(NotImplementedError, match="None of the key systems are supported"):
        download(
            server,
            tmp_path,
            monkeypatch,
            tags,
            cdm=cdm_type_stub(cdm) if cdm else None,
        )

    assert not [path for path in server.requests if path.endswith(".ts")]


def test_a_tag_of_another_keyformat_keeps_the_licensed_tag_in_force(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    DOWNLOAD_LICENCE_ONLY.set()
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: KID_A)
    licensed: list[UUID | None] = []

    download(
        server,
        tmp_path,
        monkeypatch,
        {0: [MAP, WV_A, SKD], 3: [SKD_B]},
        cdm=cdm_type_stub("widevine"),
        licence=lambda drm, track_kid=None: licensed.append(track_kid),
    )

    assert licensed == [KID_A]


def test_a_lost_tag_is_bridged_with_the_first_init_segment(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Audio, "get_key_id", lambda self, data: {INIT: KID_A, b"later": KID_B}[data])
    server.routes["/later.mp4"] = b"later"
    DOWNLOAD_LICENCE_ONLY.set()
    licensed: list[UUID | None] = []

    download(
        server,
        tmp_path,
        monkeypatch,
        {0: [MAP, SKD, DISCONTINUITY_SEQUENCE], 3: ["#EXT-X-DISCONTINUITY", MAP.replace("init", "later")]},
        cdm=cdm_type_stub("widevine"),
        licence=lambda drm, track_kid=None: licensed.append(track_kid),
    )

    assert licensed == [KID_A, KID_B]


GONE_AES = '#EXT-X-KEY:METHOD=AES-128,URI="gone"'
GONE_ID = '#EXT-X-KEY:METHOD=SAMPLE-AES,URI="gone",KEYFORMAT="identity"'


@pytest.mark.parametrize("tag", [GONE_AES, GONE_ID], ids=["aes-128", "identity-sample-aes"])
@pytest.mark.parametrize("licence_only", [True, False], ids=["licence-only", "download"])
def test_only_a_download_fetches_the_first_uri_key(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, licence_only: bool, tag: str
) -> None:
    """A licence-only run needs no AES-128 or identity SAMPLE-AES key, so a key URI that answers 404 cannot fail it."""
    if licence_only:
        DOWNLOAD_LICENCE_ONLY.set()
        download(server, tmp_path, monkeypatch, {0: [tag]}, cdm=cdm_type_stub("widevine"))
    else:
        with pytest.raises(requests.HTTPError, match="404"):
            download(server, tmp_path, monkeypatch, {0: [tag]}, cdm=cdm_type_stub("widevine"))

    assert ("/gone" in server.requests) is not licence_only
    assert not [path for path in server.requests if path.endswith(".ts")]


@pytest.mark.parametrize(
    "tags, keys, kids, requested",
    [
        pytest.param({0: [K1], 3: [WV_B]}, ["k1"] * 3 + [None] * 3, [KID_B], ["k1"], id="aes-128-then-drm"),
        pytest.param({0: [WV_A], 3: [K1]}, [None] * 3 + ["k1"] * 3, [KID_A], ["k1"], id="drm-then-aes-128"),
    ],
)
@pytest.mark.parametrize("licence_only", [True, False], ids=["licence-only", "download"])
def test_a_drm_span_beside_an_aes_128_span_is_licensed(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    licence_only: bool,
    tags: dict[int, list[str]],
    keys: list[str | None],
    kids: list[UUID],
    requested: list[str],
) -> None:
    licensed: list[UUID | None] = []

    def licence(drm: Widevine, track_kid: UUID | None = None) -> None:
        licensed.append(track_kid)
        drm.content_keys.update({kid: "01" * 16 for kid in drm.kids})

    monkeypatch.setattr(hls_module, "decrypt_track", lambda *args, **kwargs: None)
    if licence_only:
        DOWNLOAD_LICENCE_ONLY.set()

    download(server, tmp_path, monkeypatch, tags, keys, cdm=cdm_type_stub("widevine"), licence=licence)

    assert licensed == kids
    assert keys_requested(server) == ([] if licence_only else requested)


@pytest.mark.parametrize(
    "tags, kids",
    [
        pytest.param({0: [GONE_ID], 3: [WV_B]}, [KID_B], id="identity-then-drm"),
        pytest.param({0: [WV_A], 3: [GONE_ID]}, [KID_A], id="drm-then-identity"),
    ],
)
def test_a_licence_only_run_licenses_a_drm_span_beside_an_identity_span(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tags: dict[int, list[str]], kids: list[UUID]
) -> None:
    DOWNLOAD_LICENCE_ONLY.set()
    licensed: list[UUID | None] = []

    download(
        server,
        tmp_path,
        monkeypatch,
        tags,
        cdm=cdm_type_stub("widevine"),
        licence=lambda drm, track_kid=None: licensed.append(track_kid),
    )

    assert licensed == kids
    assert "/gone" not in server.requests


def test_a_licence_only_uri_lead_clears_inherited_session_drm(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    DOWNLOAD_LICENCE_ONLY.set()
    stale = playready(KID_A)
    server.routes |= {"/init.mp4": INIT, "/media.m3u8": playlist({0: [GONE_AES], 3: [WV_B]}).encode()}
    track = Audio(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
        drm=[stale],
    )
    seen_track_drm: list[list[Any]] = []
    licensed: list[UUID | None] = []

    def licence(drm: Widevine, track_kid: UUID | None = None) -> None:
        seen_track_drm.append(list(track.drm or []))
        licensed.append(track_kid)

    ctx = DownloadContext(
        save_path=tmp_path / "out.bin",
        save_dir=tmp_path / "seg",
        progress=lambda **kw: None,
        session=requests.Session(),
        cdm=cdm_type_stub("widevine"),
        license_widevine=licence,
    )
    HLS.download_track(track, ctx)

    assert licensed == [KID_B]
    assert seen_track_drm == [[]]
    assert track.drm == []
    assert "/gone" not in server.requests


def test_a_licence_only_uri_lead_under_all_drm_licenses_matching_session_alternate_only(
    server: Any, tmp_path: Path
) -> None:
    unrelated = playready(KID_A)
    matching = playready(KID_B)
    server.routes |= {"/init.mp4": INIT, "/media.m3u8": playlist({0: [GONE_AES], 3: [WV_B]}).encode()}
    track = Audio(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
        drm=[unrelated, matching],
    )
    licensed_systems: list[tuple[str, list[UUID]]] = []
    keys = resolver(vaults_of(MemoryVault({}, no_push=True)), tag="EXAMPLE", cdm_only=True)

    def fake_prepare(drm: Any, track_kid: UUID | None = None, **kwargs: Any) -> None:
        licensed_systems.append((type(drm).__name__, list(drm.kids)))
        drm.content_keys.update({kid: "01" * 16 for kid in drm.kids})

    licence = keys._licence_all_drm

    ctx = DownloadContext(
        save_path=tmp_path / "out.bin",
        save_dir=tmp_path / "seg",
        progress=lambda **kw: None,
        session=requests.Session(),
        cdm=cdm_type_stub("widevine"),
        license_widevine=lambda drm, track_kid=None: licence(
            fake_prepare, track, False, drm, track_kid=track_kid, force=True
        ),
    )

    DOWNLOAD_LICENCE_ONLY.set()
    DOWNLOAD_ALL_DRM.set()
    try:
        HLS.download_track(track, ctx)
    finally:
        DOWNLOAD_ALL_DRM.clear()
        DOWNLOAD_LICENCE_ONLY.clear()

    assert licensed_systems == [("Widevine", [KID_B]), ("PlayReady", [KID_B])]
    assert track.drm == []
    assert "/gone" not in server.requests


def _serve_with_403(server: Any, monkeypatch: pytest.MonkeyPatch, forbidden: set[str]) -> None:
    """Make the localhost test server answer HTTP 403 for paths in `forbidden`."""
    original_do_get = _Handler.do_GET

    def do_get(handler: _Handler) -> None:
        if handler.path in forbidden:
            with handler.server.lock:
                handler.server.requests.append(handler.path)
            handler.send_response(403)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        original_do_get(handler)

    monkeypatch.setattr(_Handler, "do_GET", do_get)


@pytest.mark.parametrize(
    ("tags", "first_path", "refused_path"),
    [
        pytest.param({0: [K1], 3: [K2]}, "/k1", "/k2", id="aes-128-later-span"),
        pytest.param({0: [ID_A], 3: [ID_B]}, "/id-a", "/id-b", id="identity-sample-aes-later-span"),
        pytest.param({0: [WV_A], 3: [K2]}, None, "/k2", id="drm-then-aes-128"),
        pytest.param({0: [WV_A], 2: [NONE], 3: [ID_B]}, None, "/id-b", id="drm-then-identity-sample-aes"),
    ],
)
def test_license_first_refuses_later_uri_key_403_before_any_segment(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tags: dict[int, list[str]],
    first_path: str | None,
    refused_path: str,
) -> None:
    """With --license-first, a 403 on a later span's URI key fails in the prepass before any media segment downloads."""
    from unshackle.commands.dl import license_before_download

    _serve_with_403(server, monkeypatch, {refused_path})
    server.routes |= {
        "/media.m3u8": playlist(tags).encode(),
        "/k1": KEYS["k1"],
        "/id-a": KEYS["k1"],
        **{f"/s{i}.ts": PLAIN[i] for i in range(len(PLAIN))},
    }
    track = Audio(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
    )

    def run_one(t: Any, _: int) -> None:
        ctx = DownloadContext(
            save_path=tmp_path / "out.bin",
            save_dir=tmp_path / "seg",
            progress=lambda **kw: None,
            session=requests.Session(),
            cdm=cdm_type_stub("widevine"),
            license_widevine=lambda drm, track_kid=None: drm.content_keys.update({kid: "01" * 16 for kid in drm.kids}),
        )
        HLS.download_track(t, ctx)

    from unshackle.core.events import events

    def noop(*_: Any, **__: Any) -> None:
        pass

    try:
        with pytest.raises(requests.HTTPError, match="403"):
            license_before_download([track], 1, run_one, noop, skip_subtitle_errors=False)
    finally:
        events.unsubscribe(events.Types.TRACK_DOWNLOADED, noop)

    if first_path is not None:
        assert first_path in server.requests
    assert refused_path in server.requests
    assert not [path for path in server.requests if path.endswith(".ts")]


@pytest.mark.parametrize(
    ("tags", "key_paths", "keys"),
    [
        pytest.param({0: [K1], 3: [K2]}, ["/k1", "/k2"], ["k1"] * 3 + ["k2"] * 3, id="aes-128-rotation"),
        pytest.param({0: [ID_A], 3: [ID_B]}, ["/id-a", "/id-b"], None, id="identity-sample-aes-rotation"),
    ],
)
def test_license_first_validates_and_reuses_uri_keys_in_download_pass(
    server: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tags: dict[int, list[str]],
    key_paths: list[str],
    keys: list[str] | None,
) -> None:
    """--license-first fetches each selected span's URI key once in the prepass and reuses it during download."""
    from unshackle.commands.dl import license_before_download
    from unshackle.core.drm import SampleAES

    monkeypatch.setattr(binaries, "FFmpeg", None)
    if keys is None:
        monkeypatch.setattr(SampleAES, "decrypt", lambda self, path: None)
    server.routes |= {
        "/media.m3u8": playlist(tags).encode(),
        "/k1": KEYS["k1"],
        "/k2": KEYS["k2"],
        "/id-a": KEYS["k1"],
        "/id-b": KEYS["k2"],
        **{f"/s{i}.ts": encrypt(i, keys[i] if keys else None) for i in range(len(PLAIN))},
    }
    track = Audio(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
    )

    def run_one(t: Any, _: int) -> None:
        ctx = DownloadContext(
            save_path=tmp_path / "out.bin",
            save_dir=tmp_path / "seg",
            progress=lambda **kw: None,
            session=requests.Session(),
            cdm=cdm_type_stub("widevine"),
            license_widevine=lambda drm, track_kid=None: None,
        )
        HLS.download_track(t, ctx)

    from unshackle.core.events import events

    def noop(*_: Any, **__: Any) -> None:
        pass

    try:
        license_before_download([track], 1, run_one, noop, skip_subtitle_errors=False)
    finally:
        events.unsubscribe(events.Types.TRACK_DOWNLOADED, noop)
    prepass_key_requests = [path for path in server.requests if path in key_paths]
    assert prepass_key_requests == key_paths
    assert not [path for path in server.requests if path.endswith(".ts")]

    run_one(track, 0)
    all_key_requests = [path for path in server.requests if path in key_paths]
    assert all_key_requests == key_paths
    if keys is not None:
        assert (tmp_path / "out.bin").read_bytes() == b"".join(PLAIN)


def test_skip_dl_still_skips_uri_keys_even_when_later_span_is_403(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plain --skip-dl (DOWNLOAD_LICENCE_ONLY without --license-first) still skips all URI key fetches."""
    _serve_with_403(server, monkeypatch, {"/k1", "/k2"})
    DOWNLOAD_LICENCE_ONLY.set()
    download(server, tmp_path, monkeypatch, {0: [K1], 3: [K2]}, cdm=cdm_type_stub("widevine"))

    assert "/k1" not in server.requests
    assert "/k2" not in server.requests
    assert not [path for path in server.requests if path.endswith(".ts")]


def test_license_first_ignores_refused_uri_key_on_filtered_span(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 403 key URL on a span dropped by OnSegmentFilter must not fail --license-first."""
    from unshackle.commands.dl import license_before_download

    _serve_with_403(server, monkeypatch, {"/k2"})
    server.routes |= {
        "/media.m3u8": playlist({0: [K1], 3: [K2]}).encode(),
        "/k1": KEYS["k1"],
        **{f"/s{i}.ts": encrypt(i, "k1") for i in range(3)},
    }
    track = Audio(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
    )
    track.OnSegmentFilter = lambda seg: seg.uri in {"s3.ts", "s4.ts", "s5.ts"}

    def run_one(t: Any, _: int) -> None:
        ctx = DownloadContext(
            save_path=tmp_path / "out.bin",
            save_dir=tmp_path / "seg",
            progress=lambda **kw: None,
            session=requests.Session(),
            cdm=cdm_type_stub("widevine"),
            license_widevine=lambda drm, track_kid=None: None,
        )
        HLS.download_track(t, ctx)

    from unshackle.core.events import events

    def noop(*_: Any, **__: Any) -> None:
        pass

    try:
        license_before_download([track], 1, run_one, noop, skip_subtitle_errors=False)
    finally:
        events.unsubscribe(events.Types.TRACK_DOWNLOADED, noop)

    assert "/k1" in server.requests
    assert "/k2" not in server.requests
    assert not [path for path in server.requests if path.endswith(".ts")]
