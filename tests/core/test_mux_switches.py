"""The per-track-type mux switches: which tracks the mux takes, what is saved beside it, and the mux arguments."""

from __future__ import annotations

import io
import itertools
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest

from tests.admission import refusal
from tests.core.test_music_tagger_roundtrip import make_song
from tests.lang_selection.test_kind_only_selection import FakeService, run
from unshackle.commands.dl import dl, mux_switches, plan_mux, subtitle_output_mode
from unshackle.core.config import config
from unshackle.core.dl_options import cast_dl_params
from unshackle.core.placement import Placement
from unshackle.core.titles import Episode
from unshackle.core.titles.movie import Movie
from unshackle.core.tracks import Attachment, Audio, Subtitle, Tracks, Video


def movie() -> Movie:
    title = Movie(id_="movie-0001", service=type("EXAMPLE", (), {}), name="Some Movie", year=2024)
    title.tracks = Tracks(
        [
            Video(url="https://x.example/v.m3u8", language="en", codec=Video.Codec.HEVC, id_="v"),
            Audio(url="https://x.example/a.m3u8", language="en", codec=Audio.Codec.EC3, id_="a"),
            Subtitle(url="https://x.example/s.vtt", language="en", codec=Subtitle.Codec.WebVTT, id_="s"),
        ]
    )
    return title


def ids(tracks: Iterable[Any]) -> list[str]:
    return [t.id for t in tracks]


COMBINATIONS = list(itertools.product([True, False], repeat=3))


@pytest.mark.parametrize("mux_video,mux_audio,mux_subtitles", COMBINATIONS)
def test_each_combination_muxes_the_enabled_types_and_saves_the_others(
    mux_video: bool, mux_audio: bool, mux_subtitles: bool
) -> None:
    title = movie()
    no_mux, *switches = mux_switches({}, False, mux_video, mux_audio, mux_subtitles)
    skip, standalone = plan_mux(title, no_mux, *switches[:2], subtitles_muxed=mux_subtitles)

    if not (mux_video or mux_audio or mux_subtitles):
        assert (skip, standalone, ids(title.tracks)) == (True, [], ["v", "a", "s"])
        return
    assert skip is False
    assert ids(standalone) == [i for i, on in (("v", mux_video), ("a", mux_audio)) if not on]
    # Subtitles not muxed stay on the title for the sidecar step, which leaves them out of the container.
    assert ids(title.tracks) == [i for i, on in (("v", mux_video), ("a", mux_audio), ("s", True)) if on]


def test_no_mux_overrides_every_switch() -> None:
    title = movie()
    no_mux, *switches = mux_switches({}, True, True, True, True)
    assert plan_mux(title, no_mux, *switches[:2], subtitles_muxed=True) == (True, [])
    assert ids(title.tracks) == ["v", "a", "s"]


@pytest.mark.parametrize("subtitles_muxed", [True, False])
def test_an_enabled_type_with_no_tracks_skips_the_container(subtitles_muxed: bool) -> None:
    """Video muxed but none downloaded, audio not muxed: no container, every track saved on its own."""
    title = movie()
    title.tracks.videos = []
    if not subtitles_muxed:
        assert plan_mux(title, False, True, False, subtitles_muxed=False) == (True, [])
        assert ids(title.tracks) == ["a", "s"]
    else:
        skip, standalone = plan_mux(title, False, True, False, subtitles_muxed=True)
        assert (skip, ids(standalone), ids(title.tracks)) == (False, ["a"], ["s"])


def test_audio_vivid_still_leaves_the_mux_with_every_switch_on() -> None:
    title = movie()
    title.tracks.add(Audio(url="https://x.example/b.m3u8", language="zh", codec=Audio.Codec.AV3A, id_="av3a"))
    skip, standalone = plan_mux(title, False, True, True, subtitles_muxed=True)
    assert (skip, ids(standalone), ids(title.tracks)) == (False, ["av3a"], ["v", "a", "s"])


def test_a_song_ignores_the_switches() -> None:
    song = make_song()
    song.tracks = Tracks([Audio(url="https://x.example/a.m3u8", language="en", codec=Audio.Codec.FLAC, id_="a")])
    assert plan_mux(song, False, False, False, subtitles_muxed=False) == (False, [])
    assert ids(song.tracks) == ["a"]


def test_config_sets_each_switch_and_a_flag_overrides_it() -> None:
    assert mux_switches({}, False, None, None, None) == (False, True, True, True)
    muxing = {"mux_video": True, "mux_audio": False, "mux_subtitles": False}
    assert mux_switches(muxing, False, None, None, None) == (False, True, False, False)
    assert mux_switches(muxing, False, False, True, None) == (False, False, True, False)
    assert mux_switches({"mux_video": False}, False, None, False, False)[0] is True


def test_subtitle_output_mode_is_sidecar_only_when_subtitles_are_not_muxed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "subtitle", {"output_mode": "both"})
    assert subtitle_output_mode(True) == "both"
    assert subtitle_output_mode(False) == "sidecar"
    monkeypatch.setattr(config, "subtitle", {})
    assert subtitle_output_mode(True) == "mux"


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], (None, None, None)),
        (["--no-mux-video", "--mux-audio", "--no-mux-subtitles"], (False, True, False)),
        (["--mux-video", "--no-mux-audio"], (True, False, None)),
    ],
)
def test_cli_flags_default_to_unset(args: list[str], expected: tuple[object, ...]) -> None:
    ctx = dl.cli.make_context("dl", args, resilient_parsing=True)
    assert (ctx.params["mux_video"], ctx.params["mux_audio"], ctx.params["mux_subtitles"]) == expected


def test_api_forwards_each_switch() -> None:
    cast = cast_dl_params(dl.cli, {"mux_video": True, "mux_audio": "false"})
    assert (cast["mux_video"], cast["mux_audio"], cast["mux_subtitles"]) == (True, False, None)
    assert refusal({"mux_subtitles": False}) is None
    assert (refusal({"mux_subtitles": "maybe"}) or "").startswith("Invalid mux_subtitles")


@pytest.mark.parametrize("value", ["false", "true", 0, 1, [], {}])
def test_a_mux_switch_config_that_is_not_a_boolean_is_an_error(value: object) -> None:
    with pytest.raises(click.ClickException, match="muxing.mux_audio must be true or false"):
        mux_switches({"mux_audio": value}, False, None, None, None)


def test_a_null_mux_switch_config_means_on() -> None:
    assert mux_switches({"mux_video": None}, False, None, None, None) == (False, True, True, True)


def test_subs_only_with_subtitles_not_muxed_skips_the_container() -> None:
    title = movie()
    title.tracks.videos, title.tracks.audio = [], []
    assert plan_mux(title, False, True, True, subtitles_muxed=False) == (True, [])
    assert ids(title.tracks) == ["s"]
    # subtitle.output_mode sidecar alone still muxes a subtitle-only download into a .mks
    assert plan_mux(title, False, True, True, subtitles_muxed=True) == (False, [])


def downloaded(track: Any, path: Path) -> Any:
    path.write_bytes(track.id.encode())
    track.path = path
    return track


def test_standalone_tracks_with_the_same_name_never_overwrite_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The save beside the muxed file claims each name through Placement, as the --no-mux save does."""
    media_info = SimpleNamespace(general_tracks=[])
    tracks = [
        downloaded(
            Video(url="https://x.example/1", language="en", codec=Video.Codec.HEVC, height=1080, id_="v1080"),
            tmp_path / "a.mkv",
        ),
        downloaded(
            Video(url="https://x.example/2", language="en", codec=Video.Codec.HEVC, height=720, id_="v720"),
            tmp_path / "b.mkv",
        ),
        downloaded(
            Audio(url="https://x.example/3", language="en", codec=Audio.Codec.EC3, id_="a1"), tmp_path / "c.mka"
        ),
        downloaded(
            Audio(url="https://x.example/4", language="en", codec=Audio.Codec.EC3, id_="a2"), tmp_path / "d.mka"
        ),
    ]
    out = tmp_path / "out"
    placement = Placement(movie(), root=out, no_folder=True, no_source=True, sample=False)
    final = placement.claim(out, "Movie", ".mkv")
    saved = [placement.track_file(final.parent, track, media_info, stem=final.stem) for track in tracks]
    for track, path in zip(tracks, saved, strict=True):
        track.path.rename(path)
    assert [p.name for p in saved] == ["Movie.HEVC.mkv", "Movie.HEVC.2.mkv", "Movie.en.EC3.mka", "Movie.en.EC3.2.mka"]
    assert [p.read_text() for p in saved] == ["v1080", "v720", "a1", "a2"]


def test_no_mux_audio_leaves_the_audio_inside_the_video_out(tmp_path: Path, mux_args: Callable[..., list[str]]) -> None:
    def video() -> Video:
        track = Video(url="https://x.example/v", language="en", codec=Video.Codec.AVC, id_="v")
        track.data["audio_language"] = "en"
        return downloaded(track, tmp_path / "v.ts")

    kept = mux_args(Tracks(video()), {"video": 0, "audio": 1}, audio_expected=False)
    assert "--no-audio" not in kept and "1:en" in kept
    dropped = mux_args(Tracks(video()), {"video": 0, "audio": 1}, audio_expected=False, embedded_audio=False)
    assert dropped.index("--no-audio") < dropped.index(str(tmp_path / "v.ts"))
    assert "1:en" not in dropped and "--track-name" not in dropped


def test_duplicate_sidecars_keep_both_files(tmp_path: Path) -> None:
    title = movie()
    s1 = downloaded(
        Subtitle(url="https://x.example/s1", language="en", codec=Subtitle.Codec.SubRip, id_="s1"), tmp_path / "s1.srt"
    )
    s2 = downloaded(
        Subtitle(url="https://x.example/s2", language="en", codec=Subtitle.Codec.SubRip, id_="s2"), tmp_path / "s2.srt"
    )
    out = tmp_path / "out"
    out.mkdir()

    downloader = dl.__new__(dl)
    downloader.log = logging.getLogger("test")
    saved = downloader.output_subtitle_sidecars([s1, s2], [(None, str(title), out)], "srt")

    expected = [out / f"{title}.en.srt", out / f"{title}.en.2.srt"]
    assert saved == {None: expected}
    assert [p.read_text() for p in expected] == ["s1", "s2"]


class Done(BaseException):
    """Carries the completed files of a run that reached its end."""

    def __init__(self, files: list[Path]) -> None:
        self.files = files


class OnDiskService(FakeService):
    """One SubRip subtitle on disk, a video whose manifest declares a Closed Caption, and a font in the task temp."""

    def __init__(self, folder: Path, user_font: Path) -> None:
        super().__init__({1: {}})
        self.folder = folder
        self.user_font = user_font
        self.font: Path | None = None

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.videos[0].closed_captions = [{"language": "en"}]
        tracks.subtitles = [
            downloaded(
                Subtitle(id_="s", url="https://x/s", language="en", codec=Subtitle.Codec.SubRip),
                self.folder / "s.srt",
            )
        ]
        self.font = config.directories.temp / "font_Arial.ttf"
        self.font.write_bytes(b"font")
        tracks.attachments = [
            Attachment(path=self.font, mime_type="font/ttf"),
            Attachment(path=self.user_font, mime_type="font/ttf"),
        ]
        return tracks


@pytest.fixture
def on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> OnDiskService:
    temp = tmp_path / "temp"
    temp.mkdir()
    user_font = tmp_path / "Mine.ttf"
    user_font.write_bytes(b"font")
    monkeypatch.setattr(config.directories, "temp", temp)
    monkeypatch.setattr(config.directories, "downloads", tmp_path / "out")
    monkeypatch.setattr(dl, "outcome", lambda self: (_ for _ in ()).throw(Done(list(self.completed_files))))

    def ccextractor(self: Video, track_id: str, **_: Any) -> Subtitle:
        return downloaded(
            Subtitle(id_="cc", url="https://x/cc", language="en", codec=Subtitle.Codec.SubRip), tmp_path / "cc.srt"
        )

    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    return OnDiskService(tmp_path, user_font)


def test_sidecars_include_a_caption_extracted_after_download_and_are_recorded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, on_disk: OnDiskService
) -> None:
    def mux_title(title: Episode, **kwargs: Any) -> list[tuple[Path, None]]:
        assert kwargs["embedded_audio"] is True and kwargs["skip_subtitles"] is True
        muxed = config.directories.temp / "muxed.mkv"
        muxed.write_bytes(b"mux")
        return [(muxed, None)]

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr("unshackle.commands.dl.mux_title", mux_title)
    monkeypatch.setattr("unshackle.commands.dl.MediaInfo.parse", lambda *a, **k: SimpleNamespace(general_tracks=[]))
    monkeypatch.setattr("unshackle.commands.dl.tags.tag_file", lambda *a, **k: None)
    monkeypatch.setattr(Episode, "get_filename", lambda self, *a, **k: "Show")
    with pytest.raises(Done) as done:
        run(monkeypatch, caplog, {1: {}}, service=on_disk, to_end=True, mux_subtitles=False, no_folder=True)
    out = tmp_path / "out"
    assert done.value.files == [out / "Show.mkv", out / "Show.en.srt", out / "Show.en.sdh.srt"]
    assert [p.read_text() for p in done.value.files[1:]] == ["s", "cc"]


def test_a_skipped_container_deletes_the_temp_files_and_keeps_the_user_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, on_disk: OnDiskService
) -> None:
    """--subs-only --no-mux-subtitles makes no container; the task temp dir still takes the fonts and copies with it."""
    monkeypatch.setattr(config, "subtitle", {"sidecar_format": "original"})
    with pytest.raises(Done) as done:
        run(monkeypatch, caplog, {1: {}}, service=on_disk, to_end=True, subs_only=True, mux_subtitles=False)
    (saved,) = done.value.files
    assert saved.name.endswith(".en.srt") and saved.read_text() == "s"
    assert on_disk.font and not on_disk.font.exists()
    assert on_disk.user_font.exists()
    assert not list(config.directories.temp.rglob("sidecar_original_*"))


def test_skip_subtitles_excludes_embedded_subtitles_from_video_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[str] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            captured.extend(cmd)
            self.stdout = io.StringIO("")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr("unshackle.core.tracks.tracks.binaries.MKVToolNix", Path("/usr/bin/mkvmerge"))
    monkeypatch.setattr("unshackle.core.tracks.tracks.subprocess.Popen", FakePopen)
    monkeypatch.setattr("unshackle.core.tracks.tracks.file_track_ids", lambda _: {"video": 0, "subtitles": 2})

    track = downloaded(
        Video(url="https://x.example/v", language="en", codec=Video.Codec.AVC, id_="v"), tmp_path / "v.ts"
    )
    Tracks(track).mux("Show", delete=False, skip_subtitles=True)
    assert captured.index("--no-subtitles") < captured.index(str(tmp_path / "v.ts"))


def test_mp4_mux_excludes_embedded_audio_when_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            captured.extend(cmd)
            self.stdout = io.StringIO("")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr("unshackle.core.tracks.tracks.binaries.MP4Box", Path("/usr/bin/MP4Box"))
    monkeypatch.setattr("unshackle.core.tracks.tracks.subprocess.Popen", FakePopen)
    monkeypatch.setattr("unshackle.core.tracks.tracks.prepare_for_mp4box", lambda path, *_: path)
    monkeypatch.setattr("unshackle.core.tracks.tracks.read_top_level_box", lambda *_: None)
    monkeypatch.setattr("unshackle.core.tracks.tracks.has_second_view", lambda *_: True)

    track = Video(url="https://x.example/v", language="en", codec=Video.Codec.HEVC, id_="v")
    track.stereo = True
    downloaded(track, tmp_path / "v3d.mp4")
    Tracks(track).mux("Show", delete=False, audio_expected=False, embedded_audio=False)
    add_arg = captured[captured.index("-add") + 1]
    assert add_arg.startswith(f"{tmp_path / 'v3d.mp4'}#video:")


@pytest.mark.parametrize("handler", [b"sbtl", b"subt"])
@pytest.mark.parametrize("extended", [False, True])
def test_mp4_mux_excludes_embedded_subtitles_while_preserving_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extended: bool, handler: bytes
) -> None:
    def box(kind: bytes, payload: bytes) -> bytes:
        return (len(payload) + 8).to_bytes(4, "big") + kind + payload

    def trak(tid: int, handler: bytes) -> bytes:
        tkhd = box(b"tkhd", b"\x00" * 12 + tid.to_bytes(4, "big") + b"\x00" * 8)
        hdlr = box(b"hdlr", b"\x00" * 8 + handler + b"\x00" * 12)
        return box(b"trak", tkhd + box(b"mdia", hdlr))

    traks = trak(1, b"vide") + trak(2, b"soun") + trak(3, handler)
    # a moov with a 64-bit size has a 16-byte header
    moov = (
        (1).to_bytes(4, "big") + b"moov" + (len(traks) + 16).to_bytes(8, "big") + traks
        if extended
        else box(b"moov", traks)
    )
    captured: list[str] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            captured.extend(cmd)
            self.stdout = io.StringIO("")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr("unshackle.core.tracks.tracks.binaries.MP4Box", Path("/usr/bin/MP4Box"))
    monkeypatch.setattr("unshackle.core.tracks.tracks.subprocess.Popen", FakePopen)
    monkeypatch.setattr("unshackle.core.tracks.tracks.prepare_for_mp4box", lambda path, *_: path)
    monkeypatch.setattr("unshackle.core.tracks.tracks.read_top_level_box", lambda *_: moov)
    monkeypatch.setattr("unshackle.core.tracks.tracks.has_second_view", lambda *_: True)

    track = Video(url="https://x.example/v", language="en", codec=Video.Codec.HEVC, id_="v")
    track.stereo = True
    downloaded(track, tmp_path / "v3d.mp4")
    Tracks(track).mux("Show", delete=False, skip_subtitles=True, embedded_audio=True)
    adds = [captured[i + 1] for i, a in enumerate(captured) if a == "-add"]
    assert any("#trackID=1:" in a for a in adds)
    assert any("#trackID=2:" in a for a in adds)
    assert not any("#trackID=3:" in a for a in adds)
