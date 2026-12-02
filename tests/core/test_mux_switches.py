from __future__ import annotations

import itertools
from typing import Any, Iterable

import pytest

from tests.core.test_music_tagger_roundtrip import make_song
from unshackle.commands.dl import dl, mux_switches, plan_mux, subtitle_output_mode
from unshackle.core.api.handlers import cast_dl_params, validate_download_parameters
from unshackle.core.config import config
from unshackle.core.titles.movie import Movie
from unshackle.core.tracks import Audio, Subtitle, Tracks, Video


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
    assert validate_download_parameters({"mux_subtitles": False}) is None
