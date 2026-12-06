"""HLS.merge_segments must keep the ffmpeg child off the terminal.

merge_segments runs while the download progress tree is live. A child that inherits the
terminal moves the cursor out from under rich, which leaves an orphaned copy of the tree
on screen. Real trigger: ffmpeg refuses DTS-UHD audio with "Cannot map stream #0:0".
"""

import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest

from unshackle.core import binaries
from unshackle.core.manifests.hls import HLS

FFMPEG_ERROR = "[out#0/mp4 @ 0x0] Cannot map stream #0:0 - unsupported type."


@pytest.fixture
def segments(tmp_path: Path) -> list[Path]:
    save_dir = tmp_path / "Audio_segments"
    save_dir.mkdir()
    paths = []
    for i in range(3):
        path = save_dir / f"{i:05}.mp4"
        path.write_bytes(f"segment-{i}".encode())
        paths.append(path)
    return paths


def _capture_fd(fd: int):
    """Redirect a raw file descriptor to a temp file, returning (restore, read)."""
    sink = tempfile.TemporaryFile()
    saved = os.dup(fd)
    os.dup2(sink.fileno(), fd)

    def restore() -> bytes:
        os.dup2(saved, fd)
        os.close(saved)
        sink.seek(0)
        data = sink.read()
        sink.close()
        return data

    return restore


def test_failed_ffmpeg_concat_writes_nothing_to_the_terminal(
    tmp_path: Path, segments: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(args, **kwargs):
        # emulate the child: with no capture it writes straight to the inherited terminal
        if not kwargs.get("capture_output") and kwargs.get("stderr") is None:
            os.write(2, (FFMPEG_ERROR + "\n").encode())
            raise subprocess.CalledProcessError(1, args)
        raise subprocess.CalledProcessError(1, args, output="", stderr=FFMPEG_ERROR)

    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", Path("ffmpeg"))
    monkeypatch.setattr("unshackle.core.manifests.hls.subprocess.run", fake_run)

    save_path = tmp_path / "Audio.mp4"
    read_stderr = _capture_fd(2)
    try:
        HLS.merge_segments(segments=segments, save_path=save_path)
    finally:
        leaked = read_stderr()

    assert leaked == b"", f"ffmpeg output reached the terminal: {leaked!r}"
    assert save_path.read_bytes() == b"segment-0segment-1segment-2"


def test_failed_ffmpeg_concat_logs_the_reason(
    tmp_path: Path, segments: list[Path], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fake_run(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, output="", stderr=FFMPEG_ERROR)

    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", Path("ffmpeg"))
    monkeypatch.setattr("unshackle.core.manifests.hls.subprocess.run", fake_run)

    with caplog.at_level("DEBUG", logger="HLS"):
        HLS.merge_segments(segments=segments, save_path=tmp_path / "Audio.mp4")

    assert FFMPEG_ERROR in caplog.text


def test_binary_concat_advances_progress_per_segment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FFmpeg concat reports nothing, so the fallback is the only place a count can come from."""
    segments = []
    for i in range(4):
        seg = tmp_path / f"seg{i}.mp4"
        seg.write_bytes(b"\x00" * 16)
        segments.append(seg)

    calls: list[dict] = []
    # no ffmpeg binary means merge_segments takes the binary fallback
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    HLS.merge_segments(
        segments=segments,
        save_path=tmp_path / "out.mp4",
        progress=lambda **kwargs: calls.append(kwargs),
    )

    assert calls.count({"advance": 1}) == len(segments), f"expected one advance per segment, got {calls}"
    assert (tmp_path / "out.mp4").stat().st_size == 4 * 16


def test_merge_segments_without_progress_still_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """progress stays optional; other callers pass nothing."""
    seg = tmp_path / "seg0.mp4"
    seg.write_bytes(b"\x01" * 8)
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    size = HLS.merge_segments(segments=[seg], save_path=tmp_path / "out.mp4")
    assert size == 8


def test_cleanup_never_climbs_past_the_segment_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A download directory may itself say "_segments". Only the track's own segment store
    may be removed, never a parent that merely contains the word.
    """
    library = tmp_path / "media_segments"
    store = library / "temp" / "task_x" / "Audio_1.mp4_segments" / "segments"
    store.mkdir(parents=True)
    keep = library / "Some Other Movie.mkv"
    keep.write_bytes(b"do not delete me")

    segments = []
    for i in range(2):
        seg = store / f"{i:05}.mp4"
        seg.write_bytes(b"\x00" * 8)
        segments.append(seg)

    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    HLS.merge_segments(segments=segments, save_path=library / "out.mp4")

    assert keep.exists(), "cleanup deleted an unrelated file in the download directory"
    assert library.exists()
    assert not (library / "temp" / "task_x" / "Audio_1.mp4_segments").exists(), "the segment store was left behind"


@pytest.fixture
def ffmpeg_ok(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Patch in an ffmpeg that writes b"merged" and succeeds; gives the kwargs of each call."""
    calls: list[dict] = []

    def fake_run(args, **kwargs):
        calls.append(kwargs)
        Path(args[-1]).write_bytes(b"merged")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", Path("ffmpeg"))
    monkeypatch.setattr("unshackle.core.manifests.hls.subprocess.run", fake_run)
    return calls


def test_segment_delete_error_after_ffmpeg_success_keeps_the_output(
    tmp_path: Path, segments: list[Path], ffmpeg_ok: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_unlink = Path.unlink

    def locked_unlink(self, *args, **kwargs):
        if self == segments[1]:
            raise PermissionError(13, "The process cannot access the file", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked_unlink)

    save_path = tmp_path / "out.mp4"
    size = HLS.merge_segments(segments=segments, save_path=save_path)

    assert size == len(b"merged")
    assert save_path.read_bytes() == b"merged"


def test_ffmpeg_timeout_grows_with_input_size(tmp_path: Path, segments: list[Path], ffmpeg_ok: list[dict]) -> None:
    HLS.merge_segments(segments=segments, save_path=tmp_path / "small.mp4")

    segments[0].parent.mkdir(exist_ok=True)
    for i, path in enumerate(segments):
        path.write_bytes(f"segment-{i}".encode())
    segments[0].write_bytes(b"\0" * 10 * 1024 * 1024)
    HLS.merge_segments(segments=segments, save_path=tmp_path / "large.mp4")

    assert [call["timeout"] for call in ffmpeg_ok] == [300, 302]


def box(kind: bytes, payload: bytes = b"") -> bytes:
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def fmp4(path: Path, profile: bytes, sample: bytes) -> Path:
    """An fMP4 span whose moov holds one avc1 sample entry for `profile`, then one mdat."""
    stsd = box(b"stsd", struct.pack(">II", 0, 1) + box(b"avc1", box(b"avcC", b"\x01" + profile)))
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(box(b"ftyp", b"isom") + box(b"moov", box(b"trak", stsd)) + box(b"mdat", sample))
    return path


def ts(path: Path, pid: int) -> Path:
    """Two MPEG-TS packets, which carry no box and so no stsd."""
    path.parent.mkdir(exist_ok=True)
    path.write_bytes((b"\x47" + pid.to_bytes(2, "big") + b"\x10" + b"\xff" * 184) * 2)
    return path


def ffmpeg_fails(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Patch in an FFmpeg that writes a partial output, then raises `error`."""

    def fake_run(args, **kwargs):
        Path(args[-1]).write_bytes(b"partial")
        raise error

    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", Path("ffmpeg"))
    monkeypatch.setattr("unshackle.core.manifests.hls.subprocess.run", fake_run)


FFMPEG_FAILURES = [
    subprocess.CalledProcessError(1, ["ffmpeg"], output="", stderr=FFMPEG_ERROR),
    subprocess.TimeoutExpired(["ffmpeg"], 300, stderr=FFMPEG_ERROR.encode()),
    OSError(8, "Exec format error"),
]


def test_without_ffmpeg_spans_of_different_codec_configurations_do_not_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Byte concatenation keeps one moov per span and players read the first, so High and Baseline spans stop."""
    spans = [
        fmp4(tmp_path / "Video_segments" / "0.mp4", b"\x64", b"high"),
        fmp4(tmp_path / "Video_segments" / "1.mp4", b"\x42", b"base"),
    ]
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    save_path = tmp_path / "Video.mp4"

    with pytest.raises(OSError, match="FFmpeg") as error:
        HLS.merge_segments(segments=spans, save_path=save_path)

    assert "required" in str(error.value)
    assert not save_path.exists()


@pytest.mark.parametrize("failure", FFMPEG_FAILURES, ids=["exit-code", "timeout", "os-error"])
def test_a_failed_ffmpeg_concat_of_different_codec_configurations_names_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    spans = [
        fmp4(tmp_path / "Video_segments" / "0.mp4", b"\x64", b"high"),
        fmp4(tmp_path / "Video_segments" / "1.mp4", b"\x42", b"base"),
    ]
    ffmpeg_fails(monkeypatch, failure)
    save_path = tmp_path / "Video.mp4"

    with pytest.raises(RuntimeError, match="FFmpeg") as error:
        HLS.merge_segments(segments=spans, save_path=save_path)

    assert str(failure) in str(error.value)
    if getattr(failure, "stderr", None):
        assert FFMPEG_ERROR in str(error.value)
    assert error.value.__cause__ is failure
    assert not save_path.exists()


@pytest.mark.parametrize("failure", [None, *FFMPEG_FAILURES], ids=["no-ffmpeg", "exit-code", "timeout", "os-error"])
@pytest.mark.parametrize("kind", ["one-stsd", "mpeg-ts"])
def test_spans_of_one_codec_configuration_still_byte_concatenate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception | None, kind: str
) -> None:
    store = tmp_path / "Video_segments"
    if kind == "one-stsd":
        spans = [fmp4(store / "0.mp4", b"\x64", b"one"), fmp4(store / "1.mp4", b"\x64", b"two")]
    else:
        spans = [ts(store / "0.ts", 0x100), ts(store / "1.ts", 0x101)]
    expected = b"".join(span.read_bytes() for span in spans)
    if failure is None:
        monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    else:
        ffmpeg_fails(monkeypatch, failure)
    save_path = tmp_path / "Video.mp4"

    size = HLS.merge_segments(segments=spans, save_path=save_path)

    assert save_path.read_bytes() == expected
    assert size == len(expected)


def fmp4_visual_with_btrt(path: Path, profile: bytes, avg_bitrate: int, sample: bytes) -> Path:
    """An fMP4 span with a standard 78-byte VisualSampleEntry header, avcC, and informational btrt box."""
    visual_header = b"\x00" * 78
    avcc = box(b"avcC", b"\x01" + profile)
    btrt = box(b"btrt", struct.pack(">III", 0, avg_bitrate, avg_bitrate))
    stsd = box(b"stsd", struct.pack(">II", 0, 1) + box(b"avc1", visual_header + avcc + btrt))
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(box(b"ftyp", b"isom") + box(b"moov", box(b"trak", stsd)) + box(b"mdat", sample))
    return path


def test_spans_differing_only_in_btrt_bitrate_metadata_still_byte_concatenate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Informational btrt bitrate differences do not change decoding and keep the byte-copy fallback."""
    store = tmp_path / "Video_segments"
    spans = [
        fmp4_visual_with_btrt(store / "0.mp4", b"\x64", 100_000, b"one"),
        fmp4_visual_with_btrt(store / "1.mp4", b"\x64", 120_000, b"two"),
    ]
    expected = b"".join(span.read_bytes() for span in spans)
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    save_path = tmp_path / "Video.mp4"

    size = HLS.merge_segments(segments=spans, save_path=save_path)

    assert save_path.read_bytes() == expected
    assert size == len(expected)


def test_mixed_fmp4_and_no_moov_spans_refuse_byte_concatenation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixing an fMP4 span with a no-moov/MPEG-TS span requires FFmpeg instead of silently byte-concatenating."""
    store = tmp_path / "Video_segments"
    spans = [
        fmp4(store / "0.mp4", b"\x64", b"one"),
        ts(store / "1.ts", 0x100),
    ]
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    save_path = tmp_path / "Video.mp4"

    with pytest.raises(OSError, match="FFmpeg"):
        HLS.merge_segments(segments=spans, save_path=save_path)

    assert not save_path.exists()


def test_missing_ffmpeg_removes_preexisting_stale_output_before_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preexisting file at save_path is removed so callers cannot mistake stale data for merge output."""
    store = tmp_path / "Video_segments"
    spans = [
        fmp4(store / "0.mp4", b"\x64", b"high"),
        fmp4(store / "1.mp4", b"\x42", b"base"),
    ]
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    save_path = tmp_path / "Video.mp4"
    save_path.write_bytes(b"stale-previous-output")

    with pytest.raises(OSError, match="FFmpeg"):
        HLS.merge_segments(segments=spans, save_path=save_path)

    assert not save_path.exists()


def fmp4_full_init(
    path: Path,
    profile: bytes,
    avg_bitrate: int,
    sample: bytes,
    *,
    track_id: int = 1,
    default_duration: int = 1000,
) -> Path:
    """An fMP4 span with tkhd track ID, mdhd timescale, visual stsd+btrt, and mvex/trex defaults."""
    tkhd = box(b"tkhd", b"\x00" * 12 + struct.pack(">I", track_id) + b"\x00" * 68)
    mdhd = box(b"mdhd", b"\x00" * 12 + struct.pack(">I", 90_000) + b"\x00" * 8)
    visual_header = b"\x00" * 78
    avcc = box(b"avcC", b"\x01" + profile)
    btrt = box(b"btrt", struct.pack(">III", 0, avg_bitrate, avg_bitrate))
    stsd = box(b"stsd", struct.pack(">II", 0, 1) + box(b"avc1", visual_header + avcc + btrt))
    trex = box(b"trex", struct.pack(">IIIIII", 0, track_id, 1, default_duration, 0, 0))
    moov = box(b"moov", box(b"trak", tkhd + box(b"mdia", mdhd + stsd)) + box(b"mvex", trex))
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(box(b"ftyp", b"isom") + moov + box(b"mdat", sample))
    return path


def test_spans_with_different_track_ids_or_trex_defaults_refuse_byte_concatenation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even when btrt differs and avcC matches, differing track IDs or trex defaults require FFmpeg."""
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)

    store_tid = tmp_path / "tid_segments"
    tid_spans = [
        fmp4_full_init(store_tid / "0.mp4", b"\x64", 100_000, b"one", track_id=1),
        fmp4_full_init(store_tid / "1.mp4", b"\x64", 120_000, b"two", track_id=2),
    ]
    out_tid = tmp_path / "tid.mp4"
    with pytest.raises(OSError, match="FFmpeg"):
        HLS.merge_segments(segments=tid_spans, save_path=out_tid)
    assert not out_tid.exists()

    store_trex = tmp_path / "trex_segments"
    trex_spans = [
        fmp4_full_init(store_trex / "0.mp4", b"\x64", 100_000, b"one", default_duration=9_000),
        fmp4_full_init(store_trex / "1.mp4", b"\x64", 120_000, b"two", default_duration=18_000),
    ]
    out_trex = tmp_path / "trex.mp4"
    with pytest.raises(OSError, match="FFmpeg"):
        HLS.merge_segments(segments=trex_spans, save_path=out_trex)
    assert not out_trex.exists()


def trak(track_id: int, timescale: int, *, version: int = 0) -> bytes:
    """A trak whose tkhd and mdhd are of `version`, holding one avc1 sample entry."""
    head = bytes([version, 0, 0, 0]) + b"\x00" * (16 if version else 8)
    tkhd = box(b"tkhd", head + struct.pack(">I", track_id) + b"\x00" * 60)
    mdhd = box(b"mdhd", head + struct.pack(">I", timescale) + b"\x00" * 8)
    stsd = box(b"stsd", struct.pack(">II", 0, 1) + box(b"avc1", b"\x00" * 78 + box(b"avcC", b"\x01\x64")))
    return box(b"trak", tkhd + box(b"mdia", mdhd + box(b"minf", box(b"stbl", stsd))))


def trex(track_id: int, default_duration: int) -> bytes:
    return box(b"trex", struct.pack(">IIIIII", 0, track_id, 1, default_duration, 0, 0))


def muxed_init(path: Path, traks: list[bytes], trexs: list[bytes], sample: bytes = b"") -> Path:
    """An fMP4 span whose moov holds `traks` and an mvex of `trexs`, then one mdat."""
    moov = box(b"moov", b"".join(traks) + box(b"mvex", b"".join(trexs)))
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(box(b"ftyp", b"isom") + moov + box(b"mdat", sample))
    return path


def test_codec_config_reads_every_track_of_version_0_and_1_headers_with_its_own_trex(tmp_path: Path) -> None:
    path = muxed_init(
        tmp_path / "init.mp4", [trak(1, 90_000), trak(2, 48_000, version=1)], [trex(2, 1024), trex(1, 3000)]
    )

    config = HLS.codec_config(path)

    assert config is not None
    assert [(track_id, timescale, defaults) for track_id, timescale, _, defaults in config] == [
        (1, 90_000, struct.pack(">IIII", 1, 3000, 0, 0)),
        (2, 48_000, struct.pack(">IIII", 1, 1024, 0, 0)),
    ]


def test_codec_config_reads_truncated_headers_as_unknown(tmp_path: Path) -> None:
    short = box(b"trak", box(b"tkhd", b"\x01" + b"\x00" * 19) + box(b"mdia", box(b"mdhd", b"\x00" * 15)))
    path = muxed_init(tmp_path / "init.mp4", [short], [box(b"trex", b"\x00" * 6)])

    assert HLS.codec_config(path) == ((None, None, b"", b""),)


def test_muxed_spans_that_list_their_trex_boxes_in_another_order_still_byte_concatenate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "Video_segments"
    traks = [trak(1, 90_000), trak(2, 48_000)]
    spans = [
        muxed_init(store / "0.mp4", traks, [trex(1, 3000), trex(2, 1024)], b"one"),
        muxed_init(store / "1.mp4", traks, [trex(2, 1024), trex(1, 3000)], b"two"),
    ]
    expected = b"".join(span.read_bytes() for span in spans)
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    save_path = tmp_path / "Video.mp4"

    assert HLS.merge_segments(segments=spans, save_path=save_path) == len(expected)
    assert save_path.read_bytes() == expected


@pytest.mark.parametrize(
    "second",
    [
        ([trak(1, 90_000), trak(2, 44_100)], [trex(1, 3000), trex(2, 1024)]),
        ([trak(1, 90_000), trak(3, 48_000)], [trex(1, 3000), trex(3, 1024)]),
        ([trak(1, 90_000), trak(2, 48_000)], [trex(1, 3000), trex(2, 2048)]),
    ],
    ids=["timescale", "track-id", "trex-defaults"],
)
def test_muxed_spans_whose_second_track_changes_refuse_byte_concatenation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: tuple[list[bytes], list[bytes]]
) -> None:
    store = tmp_path / "Video_segments"
    spans = [
        muxed_init(store / "0.mp4", [trak(1, 90_000), trak(2, 48_000)], [trex(1, 3000), trex(2, 1024)], b"one"),
        muxed_init(store / "1.mp4", *second, b"two"),
    ]
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    save_path = tmp_path / "Video.mp4"

    with pytest.raises(OSError, match="FFmpeg"):
        HLS.merge_segments(segments=spans, save_path=save_path)

    assert not save_path.exists()


def test_muxed_spans_that_reorder_identical_trak_boxes_still_byte_concatenate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fragments address tracks by ID, so reordering identical trak boxes stays byte-copy compatible."""
    store = tmp_path / "Video_segments"
    t1, t2 = trak(1, 90_000), trak(2, 48_000)
    trexs = [trex(1, 3000), trex(2, 1024)]
    spans = [
        muxed_init(store / "0.mp4", [t1, t2], trexs, b"one"),
        muxed_init(store / "1.mp4", [t2, t1], trexs, b"two"),
    ]
    assert HLS.codec_config(spans[0]) == HLS.codec_config(spans[1])
    expected = b"".join(span.read_bytes() for span in spans)
    monkeypatch.setattr("unshackle.core.manifests.hls.binaries.FFMPEG", None)
    save_path = tmp_path / "Video.mp4"

    assert HLS.merge_segments(segments=spans, save_path=save_path) == len(expected)
    assert save_path.read_bytes() == expected


needs_ffmpeg = pytest.mark.skipif(
    binaries.FFMPEG is None or binaries.FFProbe is None, reason="requires ffmpeg and ffprobe"
)
ENCODER = {
    "libx264": ("-x264-params", "keyint=10:min-keyint=10:scenecut=0"),
    "libx265": ("-tag:v", "hvc1", "-x265-params", "keyint=10:min-keyint=10:scenecut=0:log-level=error"),
}


def encoded(path: Path, codec: str, size: str, timescale: int, *, audio: bool = False) -> Path:
    """1 s of 10 fps `codec` video at `size` in fragmented MP4, its video track on `timescale`, after AAC when `audio`."""
    path.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            *(str(binaries.FFMPEG), "-nostdin", "-v", "error"),
            *(("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1") if audio else ()),
            *("-f", "lavfi", "-i", f"testsrc2=size={size}:rate=10:duration=1"),
            *(("-map", "0:a", "-map", "1:v", "-c:a", "aac") if audio else ()),
            *("-c:v", codec, "-preset", "veryfast", "-pix_fmt", "yuv420p", *ENCODER[codec]),
            *("-video_track_timescale", str(timescale)),
            *("-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(path)),
        ],
        check=True,
    )
    return path


def frames(path: Path) -> tuple[str, list[tuple[float, int, int]]]:
    """The errors FFmpeg prints decoding `path`, and each decoded video frame's time from the first, width and height."""
    errors = subprocess.run(
        [str(binaries.FFMPEG), "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    probe = subprocess.run(
        [str(binaries.FFProbe), "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time,width,height"]
        + ["-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found = sorted((float(f["pts_time"]), f["width"], f["height"]) for f in json.loads(probe)["frames"])
    return errors, [(round(t - found[0][0], 3), width, height) for t, width, height in found]


def counted_ffmpeg_runs(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The arguments of each FFmpeg run merge_segments makes, which still run."""
    runs: list[list[str]] = []
    run = subprocess.run

    def record(args, **kwargs):
        runs.append([str(arg) for arg in args])
        return run(args, **kwargs)

    monkeypatch.setattr("unshackle.core.manifests.hls.subprocess.run", record)
    return runs


@needs_ffmpeg
@pytest.mark.parametrize("audio", [False, True], ids=["video", "muxed"])
def test_inputs_on_different_timescales_keep_every_frame_time(tmp_path: Path, audio: bool) -> None:
    """The concat demuxer times later inputs in the first one's time base, so 1/10000 frames landed near 0.7 s (#162)."""
    store = tmp_path / "Video_segments"
    spans = [
        encoded(store / "0.mp4", "libx264", "160x90", 90_000, audio=audio),
        encoded(store / "1.mp4", "libx264", "160x90", 10_000, audio=audio),
    ]
    save_path = tmp_path / "Video.mp4"

    HLS.merge_segments(segments=spans, save_path=save_path, durations=[1.0, 1.0])

    assert frames(save_path) == ("", [(k / 10, 160, 90) for k in range(20)])
    assert list(tmp_path.iterdir()) == [save_path]


@needs_ffmpeg
def test_hvc1_inputs_with_different_parameter_sets_decode_at_their_own_size(tmp_path: Path) -> None:
    """hvc1 keeps parameter sets in the stsd, of which the concat keeps the first, so 320x180 decoded at 160x90 (#162)."""
    store = tmp_path / "Video_segments"
    spans = [
        encoded(store / "0.mp4", "libx265", "160x90", 90_000),
        encoded(store / "1.mp4", "libx265", "320x180", 90_000),
    ]
    save_path = tmp_path / "Video.mp4"

    HLS.merge_segments(segments=spans, save_path=save_path, durations=[1.0, 1.0])

    assert frames(save_path) == ("", [(k / 10, *((160, 90) if k < 10 else (320, 180))) for k in range(20)])
    assert list(tmp_path.iterdir()) == [save_path]


@needs_ffmpeg
def test_inputs_of_one_timescale_and_hevc_configuration_concat_in_one_ffmpeg_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "Video_segments"
    spans = [encoded(store / f"{i}.mp4", "libx265", "160x90", 90_000) for i in range(2)]
    runs = counted_ffmpeg_runs(monkeypatch)
    save_path = tmp_path / "Video.mp4"

    HLS.merge_segments(segments=spans, save_path=save_path, durations=[1.0, 1.0])

    assert len(runs) == 1 and "concat" in runs[0]
    assert b"hvc1" in save_path.read_bytes()
    assert frames(save_path) == ("", [(k / 10, 160, 90) for k in range(20)])


@pytest.mark.parametrize("failure", FFMPEG_FAILURES, ids=["exit-code", "timeout", "os-error"])
def test_a_failed_remux_of_inputs_on_different_timescales_names_ffmpeg_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    store = tmp_path / "Video_segments"
    spans = [
        muxed_init(store / f"{i}.mp4", [trak(1, timescale)], [trex(1, 1000)], b"one")
        for i, timescale in enumerate((90_000, 10_000))
    ]
    ffmpeg_fails(monkeypatch, failure)
    save_path = tmp_path / "Video.mp4"

    with pytest.raises(RuntimeError, match="FFmpeg") as error:
        HLS.merge_segments(segments=spans, save_path=save_path)

    assert error.value.__cause__ is failure
    assert [path.name for path in tmp_path.iterdir()] == ["Video_segments"]
