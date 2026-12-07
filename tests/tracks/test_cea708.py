"""CEA-708 closed captions from the A/53 ``GA94`` SEI user data of AVC and HEVC video."""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest

from unshackle.core import binaries
from unshackle.core.config import config
from unshackle.core.tracks import Video, cea708
from unshackle.core.tracks.cea708 import Cue

Triplet = tuple[int, int, int]
FPS = 25


def escape(rbsp: bytes) -> bytes:
    """Insert an emulation prevention byte wherever two zero bytes come before a byte of 3 or less."""
    out = bytearray()
    zeros = 0
    for byte in rbsp:
        if zeros >= 2 and byte <= 3:
            out.append(3)
            zeros = 0
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def dtvcc(blocks: list[tuple[int, bytes]], seq: int = 0) -> list[Triplet]:
    """One DTVCC packet of ``(service, block data)`` service blocks, as cc_data triplets."""
    body = b"".join(
        (bytes([service << 5 | len(data)]) if service < 7 else bytes([7 << 5 | len(data), service])) + data
        for service, data in blocks
    )
    if len(body) % 2 == 0:
        body += b"\x00"  # a null service block pads the packet to whole byte pairs
    raw = bytes([seq << 6 | (len(body) + 1) // 2 & 0x3F]) + body
    return [(3 if i == 0 else 2, raw[i], raw[i + 1]) for i in range(0, len(raw), 2)]


# user_data_unregistered whose UUID starts 00 00 01, so the SEI NAL unit needs an emulation prevention byte
UUID = b"\x00\x00\x01cea708-testid"
UNREGISTERED = bytes([5, len(UUID) + 4]) + UUID + b"data"


def sei(triplets: list[Triplet], hevc: bool) -> bytes:
    """An SEI NAL unit holding the triplets in an ATSC A/53 user_data_registered_itu_t_t35 message."""
    cc_data = bytes([0x40 | len(triplets), 0xFF]) + b"".join(bytes([0xFC | t, a, b]) for t, a, b in triplets) + b"\xff"
    payload = b"\xb5\x00\x31GA94\x03" + cc_data
    rbsp = UNREGISTERED + bytes([4, len(payload)]) + payload + b"\x80"
    return (b"\x4e\x01" if hevc else b"\x06") + escape(rbsp)


def annexb(*nals: bytes) -> bytes:
    return b"".join(b"\x00\x00\x00\x01" + nal for nal in nals)


def define(window: int, rows: int = 2, anchor: int = 0) -> bytes:
    """DFx for a hidden window of 32 columns."""
    return bytes([0x98 + window, 0x18, anchor, 0x00, rows - 1, 31, 0x09])


def show(text: str, window: int = 0) -> list[bytes]:
    """Pop-on: define the window hidden, clear it, write the text at its top left, then display it."""
    return [
        define(window) + bytes([0x88, 1 << window, 0x92, 0x00, 0x00]),
        text.replace("\n", "\r").encode("latin-1"),
        bytes([0x89, 1 << window]),
    ]


def hide(window: int = 0) -> list[bytes]:
    return [bytes([0x8A, 1 << window])]


def decode_order(frames: int) -> list[int]:
    """Presentation indexes in decode order for an I P B B GOP, as an encoder with two B-frames sends them."""
    order = [0]
    for anchor in range(3, frames, 3):
        order += [anchor, anchor - 2, anchor - 1]
    return order + [n for n in range(frames) if n not in order]


def stream(frames: int, cc: dict[int, list[Triplet]], hevc: bool, b_frames: bool) -> list[tuple[float, bytes]]:
    """Access units in decode order, each a slice plus the SEI of its presentation frame's triplets."""
    slice_ = b"\x26\x01\xaf" if hevc else b"\x65\x88\x84"
    units = []
    for n in decode_order(frames) if b_frames else range(frames):
        nals = [sei(cc[n], hevc)] if n in cc else []
        units.append((n / FPS, annexb(*nals, slice_)))
    return units


def two_services() -> dict[int, list[Triplet]]:
    """SERVICE1 in English and SERVICE2 in Spanish, overlapping in time, with SERVICE1 changing caption once."""
    return {
        5: dtvcc([(1, b) for b in show("HELLO WORLD")]),
        10: dtvcc([(2, b) for b in show("HOLA MUNDO")]),
        25: dtvcc([(1, b) for b in hide()]),
        30: dtvcc([(1, b) for b in show("SECOND\nLINE")]),
        40: dtvcc([(2, b) for b in hide()]),
        45: dtvcc([(1, b) for b in hide()]),
    }


EXPECTED = {
    1: [Cue(0.2, 1.0, "HELLO WORLD"), Cue(1.2, 1.8, "SECOND\nLINE")],
    2: [Cue(0.4, 1.6, "HOLA MUNDO")],
}


@pytest.mark.parametrize(
    ("instream_id", "number"),
    [
        ("SERVICE1", 1),
        ("SERVICE63", 63),
        ("service2", 2),
        ('"SERVICE12"', 12),
        ("SERVICE0", None),
        ("SERVICE64", None),
        ("SERVICE01", None),
        ("CC1", None),
        ("", None),
        (None, None),
    ],
)
def test_service_number_reads_service1_to_service63(instream_id: str | None, number: int | None) -> None:
    assert cea708.service_number(instream_id) == number


def test_unescape_rbsp_removes_only_emulation_prevention_bytes() -> None:
    assert cea708.unescape_rbsp(b"\x00\x00\x03\x01\x00\x00\x03\x00\x00\x03\x03") == b"\x00\x00\x01\x00\x00\x00\x00\x03"
    assert cea708.unescape_rbsp(b"\x00\x03\x00\x01\x03") == b"\x00\x03\x00\x01\x03"


@pytest.mark.parametrize("hevc", [False, True], ids=["avc", "hevc"])
def test_cc_triplets_strip_emulation_prevention(hevc: bool) -> None:
    triplets = dtvcc([(1, b) for b in show("HI")])
    nal = sei(triplets, hevc)
    assert b"\x00\x00\x03\x01" in nal
    assert cea708.cc_triplets(nal, hevc) == triplets
    assert cea708.cc_triplets(sei(triplets, not hevc), hevc) == []  # the other codec's NAL header is not an SEI


def test_cc_triplets_skip_other_sei_and_invalid_triplets() -> None:
    unregistered = bytes([5, 17]) + b"x264 0123456789ab"
    triplets = [(3, 0x02, 0x21), (2, 0x41, 0x42)]
    cc_data = bytes([0x42, 0xFF, 0xFF, 0x02, 0x21, 0xFA, 0x41, 0x42]) + b"\xff"  # the second has cc_valid unset
    payload = b"\xb5\x00\x31GA94\x03" + cc_data
    nal = b"\x06" + escape(unregistered + bytes([4, len(payload)]) + payload + b"\x80")
    assert cea708.cc_triplets(nal, hevc=False) == triplets[:1]


def test_nal_units_split_annexb_and_length_prefixed_access_units() -> None:
    nals = [b"\x09\xf0", b"\x06\x04\x01\x80", b"\x65\x88"]
    assert list(cea708.nal_units(annexb(*nals))) == nals
    assert list(cea708.nal_units(b"".join(len(n).to_bytes(4, "big") + n for n in nals))) == nals
    assert list(cea708.nal_units(b"".join(len(n).to_bytes(2, "big") + n for n in nals))) == nals


@pytest.mark.parametrize("b_frames", [False, True], ids=["in-order", "b-frames"])
@pytest.mark.parametrize("hevc", [False, True], ids=["avc", "hevc"])
def test_decode_separates_concurrent_services(hevc: bool, b_frames: bool) -> None:
    units = stream(50, two_services(), hevc, b_frames)
    if b_frames:
        assert [t for t, _ in units] != sorted(t for t, _ in units)
    assert cea708.decode(units, hevc, {1, 2}) == EXPECTED
    assert cea708.decode(units, hevc) == EXPECTED  # every service present when none are named
    assert cea708.decode(units, hevc, {2}) == {2: EXPECTED[2]}
    assert cea708.decode(units, hevc, {3}) == {3: []}


@pytest.mark.parametrize("hevc", [False, True], ids=["avc", "hevc"])
def test_decode_orders_paint_on_text_by_presentation_time(hevc: bool) -> None:
    """Each frame paints one letter; decode order would spell them out of order."""
    cc = {1: dtvcc([(1, define(0) + bytes([0x89, 0x01]))])}
    for n, letter in enumerate("CAPTION", start=2):
        cc[n] = dtvcc([(1, letter.encode())])
    cc[20] = dtvcc([(1, bytes([0x88, 0x01]))])
    assert cea708.decode(stream(24, cc, hevc, b_frames=True), hevc, {1}) == {1: [Cue(0.08, 0.8, "CAPTION")]}


def test_decode_joins_a_packet_spread_over_frames_and_reads_extended_services() -> None:
    triplets = dtvcc([(10, b) for b in show("SPLIT ACROSS FRAMES")])
    cc = {2: triplets[:3], 3: triplets[3:7], 4: triplets[7:]}
    cc[8] = dtvcc([(10, b) for b in hide()])
    assert cea708.decode(stream(10, cc, False, False), False, {10}) == {10: [Cue(0.16, 0.32, "SPLIT ACROSS FRAMES")]}


def test_decode_without_access_units_or_captions_gives_empty_services() -> None:
    assert cea708.decode([], False, {1}) == {1: []}
    assert cea708.decode(stream(5, {}, False, False), False) == {}


def test_decode_ends_a_caption_left_on_screen_at_the_last_frame() -> None:
    cc = {1: dtvcc([(1, b) for b in show("STILLé \x7f")])}
    assert cea708.decode(stream(10, cc, False, False), False, {1}) == {1: [Cue(0.04, 0.4, "STILLé ♪")]}


def test_decode_keeps_a_pop_on_caption_its_replacement_starts_with() -> None:
    """Hiding NO and showing NOT NOW in one frame replaces the caption; it does not extend NO."""
    cc = {
        5: dtvcc([(1, b) for b in show("NO")]),
        25: dtvcc([(1, b) for b in [*show("NOT NOW", window=1), *hide(0)]]),
        45: dtvcc([(1, b) for b in hide(1)]),
    }
    assert cea708.decode(stream(50, cc, False, False), False, {1}) == {
        1: [Cue(0.2, 1.0, "NO"), Cue(1.0, 1.8, "NOT NOW")]
    }


def test_decode_extends_paint_on_text_while_an_empty_window_clears() -> None:
    """Clearing a visible window that shows nothing replaces no caption."""
    cc = {
        5: dtvcc([(1, define(1) + bytes([0x89, 0x02])), (1, define(0) + bytes([0x89, 0x01]) + b"CAP")]),
        25: dtvcc([(1, bytes([0x88, 0x02, 0x80]) + b"TION")]),
        45: dtvcc([(1, b) for b in hide(0)]),
    }
    assert cea708.decode(stream(50, cc, False, False), False, {1}) == {1: [Cue(0.2, 1.8, "CAPTION")]}


def test_decode_skips_a_p16_surrogate_that_srt_cannot_encode() -> None:
    """P16 D8 A1 (EUC-KR in a Korean service) is no Unicode character; 4E 2D is U+4E2D."""
    cc = {1: dtvcc([(1, define(0) + bytes([0x89, 0x01, 0x18, 0xD8, 0xA1, 0x18, 0x4E, 0x2D]) + b"OK")])}
    cues = cea708.decode(stream(5, cc, False, False), False, {1})[1]
    assert cues == [Cue(0.04, 0.2, "\u4e2dOK")]
    cea708.to_srt(cues).encode("utf8")


def test_to_srt() -> None:
    assert cea708.to_srt([Cue(0.04, 3661.5, "A\nB"), Cue(3661.5, 3662.0, "C")]) == (
        "1\n00:00:00,040 --> 01:01:01,500\nA\nB\n\n2\n01:01:01,500 --> 01:01:02,000\nC\n\n"
    )


def video(tmp_path: Path, closed_captions: list[dict[str, Any]]) -> Video:
    track = Video(id_="v1", url="https://example.test/v.m3u8", language="en", codec=Video.Codec.AVC)
    track.closed_captions = closed_captions
    track.path = tmp_path / "v.mp4"
    track.path.write_bytes(b"")
    return track


MANIFEST_CC = [
    {"language": "en", "name": "English", "instream_id": "SERVICE1", "characteristics": None},
    {"language": "es", "name": "Español", "instream_id": "SERVICE2", "characteristics": None},
    {"language": "en", "name": "English", "instream_id": "CC1", "characteristics": None},
    {"language": "fr", "name": "Français", "instream_id": "SERVICE3", "characteristics": None},
]


def test_extract_cea708_makes_a_cc_track_per_declared_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked: list[set[int]] = []

    def extract(path: Path, services: Any) -> dict[int, list[Cue]]:
        asked.append(set(services))
        return {1: EXPECTED[1], 2: EXPECTED[2], 3: []}

    monkeypatch.setattr(config.directories, "temp", tmp_path)
    monkeypatch.setattr(cea708, "extract", extract)
    with caplog.at_level(logging.WARNING):
        tracks = video(tmp_path, MANIFEST_CC).extract_cea708()
    assert asked == [{1, 2, 3}]
    assert [(t.id, str(t.language), t.name, t.cc, t.codec) for t in tracks] == [
        ("cea708-v1-1", "en", "English", True, tracks[0].Codec.SubRip),
        ("cea708-v1-2", "es", "Español", True, tracks[0].Codec.SubRip),
    ]
    assert tracks[0].path and tracks[0].path.read_text(encoding="utf8") == cea708.to_srt(EXPECTED[1])
    assert "SERVICE3 has no captions" in caplog.text


def test_extract_cea708_tracks_share_the_video_sample_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cues count from the first sampled frame, so a --sample mux must shift them as it shifts the video."""
    monkeypatch.setattr(config.directories, "temp", tmp_path)
    monkeypatch.setattr(cea708, "extract", lambda *_: {1: EXPECTED[1], 2: EXPECTED[2]})
    track = video(tmp_path, MANIFEST_CC[:2])
    track.sample_start = 12.5
    assert [t.sample_start for t in track.extract_cea708()] == [12.5, 12.5]


@pytest.mark.parametrize(
    "error",
    [
        OSError("ffmpeg missing"),
        subprocess.CalledProcessError(1, ["ffmpeg"]),
        subprocess.TimeoutExpired(["ffmpeg"], 120),
    ],
)
def test_extract_cea708_warns_and_goes_on_when_extraction_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    def extract(*_: Any) -> dict[int, list[Cue]]:
        raise error

    monkeypatch.setattr(cea708, "extract", extract)
    with caplog.at_level(logging.WARNING):
        assert video(tmp_path, MANIFEST_CC).extract_cea708() == []
    assert "Could not extract CEA-708" in caplog.text


def test_read_access_units_passes_bounded_timeouts_to_all_media_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, Any]] = []

    def fake_run_tool(
        tool: str, args: Any, label: str, *, timeout: float | None = None, **_: Any
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append((tool, label, timeout))
        if label == "ffprobe cea708 codec":
            return subprocess.CompletedProcess(args, 0, b'{"streams":[{"codec_name":"h264"}]}', b"")
        if label == "ffprobe cea708 sei":
            return subprocess.CompletedProcess(args, 0, b'{"packets":[]}', b"")
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(binaries, "FFMPEG", Path("/usr/bin/ffmpeg"))
    monkeypatch.setattr(binaries, "FFProbe", Path("/usr/bin/ffprobe"))
    monkeypatch.setattr(cea708, "run_tool", fake_run_tool)

    hevc, units = cea708.read_access_units(tmp_path / "v.mp4")
    assert hevc is False
    assert units == []
    assert [tool for tool, _, _ in calls] == ["ffprobe", "ffmpeg", "ffprobe"]
    assert all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for _, _, t in calls)


def test_extract_cea708_cleans_up_temp_files_when_media_tool_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sys_tmp = tmp_path / "sys_tmp"
    app_tmp = tmp_path / "app_tmp"
    sys_tmp.mkdir()
    app_tmp.mkdir()

    def fake_run_tool(
        tool: str, args: list[Any], label: str, *, timeout: float | None = None, **_: Any
    ) -> subprocess.CompletedProcess[bytes]:
        if label == "ffprobe cea708 codec":
            return subprocess.CompletedProcess(args, 0, b'{"streams":[{"codec_name":"h264"}]}', b"")
        Path(args[-1]).write_bytes(b"partial")
        raise subprocess.TimeoutExpired(args, timeout or 1)

    monkeypatch.setattr(binaries, "FFMPEG", Path("/usr/bin/ffmpeg"))
    monkeypatch.setattr(binaries, "FFProbe", Path("/usr/bin/ffprobe"))
    monkeypatch.setattr(cea708, "run_tool", fake_run_tool)
    monkeypatch.setattr(tempfile, "tempdir", str(sys_tmp))
    monkeypatch.setattr(config.directories, "temp", app_tmp)

    with caplog.at_level(logging.WARNING):
        assert video(tmp_path, MANIFEST_CC).extract_cea708() == []
    assert "Could not extract CEA-708" in caplog.text
    assert list(sys_tmp.iterdir()) == []
    assert list(app_tmp.iterdir()) == []


def test_extract_cea708_does_nothing_without_declared_services(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cea708, "extract", lambda *_: pytest.fail("extracted without SERVICE<n> captions"))
    assert video(tmp_path, [{"language": "en", "instream_id": "CC1"}]).extract_cea708() == []


# --- real FFmpeg: an encoder's bitstream with GA94 SEI injected, muxed to MP4, then extracted end to end ---

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(not FFMPEG or not shutil.which("ffprobe"), reason="needs ffmpeg and ffprobe")


def has_encoder(name: str) -> bool:
    if not FFMPEG:
        return False
    encoders = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return f" {name} " in encoders


def ffmpeg(*args: str | Path) -> None:
    subprocess.run([FFMPEG, "-v", "error", "-y", "-nostdin", *args], check=True, capture_output=True)


def captioned_mp4(tmp_path: Path, hevc: bool, b_frames: bool) -> Path:
    """Encode 50 frames without B-frames, put each frame's caption SEI before its slice, and mux it to MP4.

    With ``b_frames`` the MP4 is decoded and encoded again with B-frames: the encoder carries each frame's A/53
    captions into its own SEI, so the SEI then arrive in decode order, out of presentation order.
    """
    encoder, raw_format = ("libx265", "hevc") if hevc else ("libx264", "h264")
    params = ["-x265-params", "bframes=0:log-level=error"] if hevc else ["-bf", "0"]
    raw = tmp_path / f"plain.{raw_format}"
    source = ["-f", "lavfi", "-i", f"testsrc2=size=160x90:rate={FPS}", "-frames:v", "50", "-pix_fmt", "yuv420p"]
    ffmpeg(*source, "-c:v", encoder, *params, "-f", raw_format, raw)
    cc = two_services()
    out = bytearray()
    frame = 0
    for nal in cea708.nal_units(raw.read_bytes()):
        vcl = (nal[0] >> 1) & 0x3F < 32 if hevc else nal[0] & 0x1F in (1, 5)
        if vcl:
            if frame in cc:
                out += annexb(sei(cc[frame], hevc))
            frame += 1
        out += annexb(nal)
    assert frame == 50
    injected = tmp_path / f"captioned.{raw_format}"
    injected.write_bytes(bytes(out))
    mp4 = tmp_path / "captioned.mp4"
    ffmpeg("-f", raw_format, "-framerate", str(FPS), "-i", injected, "-c", "copy", mp4)
    if not b_frames:
        return mp4
    reordered = tmp_path / "reordered.mp4"
    bframes = ["-x265-params", "bframes=3:log-level=error"] if hevc else ["-bf", "3"]
    ffmpeg("-i", mp4, "-c:v", encoder, *bframes, "-a53cc", "1", reordered)
    return reordered


@needs_ffmpeg
@pytest.mark.parametrize("b_frames", [False, True], ids=["in-order", "b-frames"])
@pytest.mark.parametrize(
    "hevc",
    [
        pytest.param(False, id="avc", marks=pytest.mark.skipif(not has_encoder("libx264"), reason="needs libx264")),
        pytest.param(True, id="hevc", marks=pytest.mark.skipif(not has_encoder("libx265"), reason="needs libx265")),
    ],
)
def test_real_mp4_extracts_each_service_with_exact_cues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hevc: bool, b_frames: bool
) -> None:
    mp4 = captioned_mp4(tmp_path, hevc, b_frames)
    found_hevc, units = cea708.read_access_units(mp4)
    assert found_hevc is hevc
    assert len(units) == 50
    if b_frames:
        assert [t for t, _ in units] != sorted(t for t, _ in units)
    assert cea708.extract(mp4, {1, 2}) == EXPECTED

    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    track = Video(
        id_="v1",
        url="https://example.test/v.m3u8",
        language="en",
        codec=Video.Codec.HEVC if hevc else Video.Codec.AVC,
        closed_captions=MANIFEST_CC[:2],
    )
    track.path = mp4
    subs = track.extract_cea708()
    assert [(str(s.language), s.name) for s in subs] == [("en", "English"), ("es", "Español")]
    assert [s.path.read_text(encoding="utf8") for s in subs if s.path] == [
        "1\n00:00:00,200 --> 00:00:01,000\nHELLO WORLD\n\n2\n00:00:01,200 --> 00:00:01,800\nSECOND\nLINE\n\n",
        "1\n00:00:00,400 --> 00:00:01,600\nHOLA MUNDO\n\n",
    ]
