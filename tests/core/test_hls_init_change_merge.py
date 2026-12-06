"""Spans of one discontinuity whose init segments differ, merged by ``HLS.download_track`` (#107).

A playlist can change its EXT-X-MAP with no EXT-X-DISCONTINUITY. Each span decrypts behind its own init segment, and
one file of every span holds one moov per span, of which FFmpeg reads only the first. FFmpeg encodes real H.264 here,
a localhost server serves it, ``HLS.download_track`` downloads it with no step stubbed, and FFmpeg decodes the output.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
import requests

from tests.core.test_clearkey import encrypt as aes_cbc
from tests.core.test_hls_licence_only_key_rotation import key_tag
from tests.core.test_resume_hls_integration import server as server  # noqa: F401
from unshackle.core import binaries
from unshackle.core.cdm.detect import cdm_type_stub
from unshackle.core.config import config
from unshackle.core.constants import DOWNLOAD_CANCELLED
from unshackle.core.drm.verify import children, walk
from unshackle.core.manifests.hls import HLS
from unshackle.core.tracks import Video
from unshackle.core.tracks.track import DownloadContext, Track

pytestmark = pytest.mark.skipif(
    binaries.FFMPEG is None or binaries.FFProbe is None, reason="requires ffmpeg and ffprobe"
)

SEQUENCE = 7
KEYS = {"k1": bytes(range(16)), "k2": bytes(range(16, 32))}
KID_A, KID_B = UUID(int=0xA1), UUID(int=0xB2)
CONTENT_KEYS = {KID_A: KEYS["k1"].hex(), KID_B: KEYS["k2"].hex()}
BENTO4 = shutil.which("mp4encrypt") and binaries.Mp4decrypt


def encode(out: Path, profile: str) -> tuple[bytes, list[bytes]]:
    """The init segment and two 1 s fragments of 2 s of 10 fps H.264 in `profile`, from FFmpeg's HLS muxer."""
    out.mkdir()
    subprocess.run(
        [
            *(str(binaries.FFMPEG), "-nostdin", "-v", "error", "-f", "lavfi"),
            *("-i", "testsrc2=size=160x90:rate=10:duration=2"),
            *("-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-profile:v", profile),
            *("-x264-params", "keyint=10:min-keyint=10:scenecut=0"),
            *("-f", "hls", "-hls_segment_type", "fmp4", "-hls_time", "1"),
            *("-hls_segment_filename", str(out / "%d.m4s"), str(out / "media.m3u8")),
        ],
        check=True,
    )
    return (out / "init.mp4").read_bytes(), [(out / f"{i}.m4s").read_bytes() for i in range(2)]


def muxed(out: Path) -> tuple[bytes, list[bytes]]:
    """The init segment and two 1 s fragments of AAC audio on track 1 and 10 fps H.264 on track 2."""
    out.mkdir()
    subprocess.run(
        [
            *(str(binaries.FFMPEG), "-nostdin", "-v", "error"),
            *("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2"),
            *("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=10:duration=2"),
            *("-map", "0:a", "-map", "1:v", "-c:a", "aac", "-c:v", "libx264", "-preset", "veryfast"),
            *("-pix_fmt", "yuv420p", "-x264-params", "keyint=10:min-keyint=10:scenecut=0"),
            *("-f", "hls", "-hls_segment_type", "fmp4", "-hls_time", "1"),
            *("-hls_segment_filename", str(out / "%d.m4s"), str(out / "media.m3u8")),
        ],
        check=True,
    )
    return (out / "init.mp4").read_bytes(), [(out / f"{i}.m4s").read_bytes() for i in range(2)]


def patched(data: bytes, kind: bytes, at: int, value: int, nth: int = 0) -> bytes:
    """`data` with the 32-bit field `at` bytes into the body of its `nth` `kind` box set to `value`."""
    field = [body for found, body, _ in walk(data) if found == kind][nth] + at
    return data[:field] + value.to_bytes(4, "big") + data[field + 4 :]


def two_spans(
    first: tuple[bytes, bytes], second: tuple[bytes, bytes]
) -> tuple[list[tuple[str, str]], dict[str, bytes]]:
    """The spans and routes for `download` of two (init segment, fragment) pairs, each under its own AES-128 key."""
    k1, k2 = (f'#EXT-X-KEY:METHOD=AES-128,URI="{name}"' for name in KEYS)
    routes = {
        "/a.mp4": first[0],
        "/b.mp4": second[0],
        **{f"/{name}": key for name, key in KEYS.items()},
        "/s0.m4s": aes_cbc(first[1], KEYS["k1"], SEQUENCE.to_bytes(16, "big")),
        "/s1.m4s": aes_cbc(second[1], KEYS["k2"], (SEQUENCE + 1).to_bytes(16, "big")),
    }
    return [("a.mp4", k1), ("b.mp4", k2)], routes


def merged_files(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """How many files each HLS.merge_segments call merges; a discontinuity kept as one file makes no call."""
    calls: list[int] = []
    merge_segments = HLS.merge_segments

    def record(**kwargs: Any) -> int:
        calls.append(len(kwargs["segments"]))
        return merge_segments(**kwargs)

    monkeypatch.setattr(HLS, "merge_segments", staticmethod(record))
    return calls


def cenc(out: Path, init: bytes, fragment: bytes, kid: UUID) -> tuple[bytes, bytes]:
    """`fragment` behind `init`, encrypted with mp4encrypt for `kid`, split into its init segment and its fragment."""
    clear, encrypted = out.with_suffix(".clear.mp4"), out.with_suffix(".cenc.mp4")
    clear.write_bytes(init + fragment)
    subprocess.run(
        [
            *("mp4encrypt", "--method", "MPEG-CENC"),
            *("--key", f"1:{CONTENT_KEYS[kid]}:random", "--property", f"1:KID:{kid.hex}"),
            *(str(clear), str(encrypted)),
        ],
        check=True,
    )
    data = encrypted.read_bytes()
    cut = next(end for kind, _, end in children(data) if kind == b"moov")
    return data[:cut], data[cut:]


def download(server: Any, tmp_path: Path, spans: list[tuple[str, str]], routes: dict[str, bytes], **ctx: Any) -> Path:
    """Run HLS.download_track on 1 s segments, each behind its (EXT-X-MAP URI, EXT-X-KEY) pair; return the output."""
    DOWNLOAD_CANCELLED.clear()
    lines = ["#EXTM3U", "#EXT-X-VERSION:6", "#EXT-X-TARGETDURATION:1", f"#EXT-X-MEDIA-SEQUENCE:{SEQUENCE}"]
    for i, (init, key) in enumerate(spans):
        lines += [f'#EXT-X-MAP:URI="{init}"', key, "#EXTINF:1.0,", f"s{i}.m4s"]
    server.routes |= {"/media.m3u8": "\n".join([*lines, "#EXT-X-ENDLIST", ""]).encode(), **routes}
    track = Video(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
        codec=Video.Codec.AVC,
    )
    context = DownloadContext(
        save_path=tmp_path / "video.mp4",
        save_dir=tmp_path / "video_segments",
        progress=lambda **_: None,
        session=requests.Session(),
        max_workers=2,
        **{"license_widevine": lambda drm, track_kid=None: pytest.fail("a licence was requested"), **ctx},
    )
    HLS.download_track(track, context)
    return context.save_path


def decoded(path: Path) -> tuple[str, list[float]]:
    """The errors FFmpeg prints decoding `path`, and the presentation times of the frames ffprobe reads, from 0."""
    errors = subprocess.run(
        [str(binaries.FFMPEG), "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    times = subprocess.run(
        [str(binaries.FFProbe), "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time"]
        + ["-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    starts = sorted(float(t.rstrip(",")) for t in times)
    return errors, [round(t - starts[0], 3) for t in starts]


EVERY_FRAME = [k / 10 for k in range(20)]


def test_a_codec_change_with_no_discontinuity_decodes_every_frame(server: Any, tmp_path: Path) -> None:
    """A High profile init segment, then a Baseline one, with no EXT-X-DISCONTINUITY: all 20 frames decode in time.

    The key change ends the first span: an init change alone starts no span on a track with no key tag (#116).
    """
    high, (first, _) = encode(tmp_path / "high", "high")
    baseline, (_, second) = encode(tmp_path / "baseline", "baseline")
    routes = {
        "/high.mp4": high,
        "/baseline.mp4": baseline,
        **{f"/{name}": key for name, key in KEYS.items()},
        "/s0.m4s": aes_cbc(first, KEYS["k1"], SEQUENCE.to_bytes(16, "big")),
        "/s1.m4s": aes_cbc(second, KEYS["k2"], (SEQUENCE + 1).to_bytes(16, "big")),
    }
    k1, k2 = (f'#EXT-X-KEY:METHOD=AES-128,URI="{name}"' for name in KEYS)

    output = download(server, tmp_path, [("high.mp4", k1), ("baseline.mp4", k2)], routes)

    assert decoded(output) == ("", EVERY_FRAME)


def test_a_discontinuity_after_a_codec_change_starts_where_the_playlist_puts_it(server: Any, tmp_path: Path) -> None:
    """The last span of a codec-split discontinuity passes its playlist duration, so the next discontinuity follows on."""
    high, (first, _) = encode(tmp_path / "high", "high")
    baseline, (_, second) = encode(tmp_path / "baseline", "baseline")
    routes = {
        "/high.mp4": high,
        "/baseline.mp4": baseline,
        **{f"/{name}": key for name, key in KEYS.items()},
        "/s0.m4s": aes_cbc(first, KEYS["k1"], SEQUENCE.to_bytes(16, "big")),
        "/s1.m4s": aes_cbc(second, KEYS["k2"], (SEQUENCE + 1).to_bytes(16, "big")),
        "/s2.m4s": aes_cbc(first, KEYS["k1"], (SEQUENCE + 2).to_bytes(16, "big")),
    }
    k1, k2 = (f'#EXT-X-KEY:METHOD=AES-128,URI="{name}"' for name in KEYS)

    output = download(
        server,
        tmp_path,
        [("high.mp4", k1), ("baseline.mp4", k2), ("high.mp4", f"#EXT-X-DISCONTINUITY\n{k1}")],
        routes,
    )

    assert decoded(output) == ("", [k / 10 for k in range(30)])


@pytest.mark.skipif(not BENTO4, reason="requires mp4encrypt and mp4decrypt")
def test_a_key_id_rotation_with_one_codec_configuration_stays_one_file(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two init segments that differ only in their Key ID decrypt to one codec configuration and merge byte for byte."""
    monkeypatch.setattr(config, "decryption", "mp4decrypt")
    monkeypatch.setattr(
        HLS, "merge_segments", staticmethod(lambda **kwargs: pytest.fail("the spans went to the FFmpeg concat"))
    )
    init, fragments = encode(tmp_path / "high", "high")
    (init_a, first), (init_b, second) = (
        cenc(tmp_path / kid.hex, init, fragment, kid) for kid, fragment in zip((KID_A, KID_B), fragments, strict=True)
    )
    assert init_a != init_b
    routes = {"/a.mp4": init_a, "/b.mp4": init_b, "/s0.m4s": first, "/s1.m4s": second}

    output = download(
        server,
        tmp_path,
        [("a.mp4", key_tag(KID_A)), ("b.mp4", key_tag(KID_B))],
        routes,
        cdm=cdm_type_stub("widevine"),
        license_widevine=lambda drm, track_kid=None: drm.content_keys.update({track_kid: CONTENT_KEYS[track_kid]}),
    )

    assert decoded(output) == ("", EVERY_FRAME)


def test_init_segments_that_differ_only_in_trex_defaults_merge_as_two_files(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fragment that leans on the trex defaults would read the first span's in one file, so each span keeps its own."""
    init, (first, second) = encode(tmp_path / "high", "high")
    other = patched(init, b"trex", 12, 1000)  # default_sample_duration
    calls = merged_files(monkeypatch)

    output = download(server, tmp_path, *two_spans((init, first), (other, second)))

    assert calls == [2]
    assert decoded(output) == ("", EVERY_FRAME)


def test_init_segments_that_differ_only_in_track_id_merge_as_two_files(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second span's fragments name track 2, which the first span's moov lacks, so its frames need their own moov."""
    init, (first, second) = encode(tmp_path / "high", "high")
    other = patched(patched(init, b"tkhd", 12, 2), b"trex", 4, 2)
    calls = merged_files(monkeypatch)

    output = download(server, tmp_path, *two_spans((init, first), (other, patched(second, b"tfhd", 4, 2))))

    assert calls == [2]
    assert decoded(output) == ("", EVERY_FRAME)


def test_muxed_init_segments_whose_second_track_changes_timescale_merge_as_two_files(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audio, then video on a new timescale: one file would time the second span's video in the first span's units."""
    init, (first, second) = muxed(tmp_path / "muxed")
    other = patched(init, b"mdhd", 12, 90_000, nth=1)
    calls = merged_files(monkeypatch)

    download(server, tmp_path, *two_spans((init, first), (other, second)))

    assert calls == [2]


def test_reordered_identical_traks_in_same_discontinuity_stay_one_file(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reordering unchanged trak boxes must stay in one file so FFmpeg concat cannot swap streams by index."""
    from unshackle.core.drm.verify import children

    init, (first, second) = muxed(tmp_path / "muxed")
    # Rebuild the moov with its two trak boxes swapped while keeping track IDs and all settings identical.
    rebuilt = bytearray()
    pos = 0
    for kind, body, end in children(init):
        if kind != b"moov":
            rebuilt.extend(init[pos:end])
        else:
            inner_boxes: list[tuple[bytes, bytes]] = []
            cpos = body
            for ckind, _, cend in children(init, body, end):
                inner_boxes.append((ckind, init[cpos:cend]))
                cpos = cend
            trak_indices = [idx for idx, (k, _) in enumerate(inner_boxes) if k == b"trak"]
            assert len(trak_indices) == 2
            i0, i1 = trak_indices
            inner_boxes[i0], inner_boxes[i1] = inner_boxes[i1], inner_boxes[i0]
            payload = b"".join(raw for _, raw in inner_boxes)
            rebuilt.extend(len(payload).to_bytes(4, "big") if False else (8 + len(payload)).to_bytes(4, "big"))
            rebuilt.extend(b"moov")
            rebuilt.extend(payload)
        pos = end
    reordered = bytes(rebuilt)
    assert reordered != init

    calls = merged_files(monkeypatch)
    download(server, tmp_path, *two_spans((init, first), (reordered, second)))
    assert calls == []
