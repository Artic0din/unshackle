"""The SDH/CC selection modes, through the real dl.result() selection loop and the API parameter cast."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click
import pytest

from tests.admission import refusal
from tests.lang_selection.test_kind_only_selection import FakeService, Selected, run
from tests.lang_selection.test_track_selection import episode, selection, subtitle
from unshackle.commands.dl import dl
from unshackle.core.config import Config, config
from unshackle.core.dl_options import cast_dl_params
from unshackle.core.run_plan import PlanError, check_options
from unshackle.core.titles import Episode
from unshackle.core.tracks import Subtitle, Tracks, Video


class SubtitleService(FakeService):
    """en has plain and SDH, es plain and CC, de only SDH, fr only plain, plus a forced en."""

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.subtitles = []
        for id_, lang, flags in (
            ("en", "en", {}),
            ("en-sdh", "en", {"sdh": True}),
            ("es", "es", {}),
            ("es-cc", "es", {"cc": True}),
            ("de-sdh", "de", {"sdh": True}),
            ("fr", "fr", {}),
            ("en-forced", "en", {"forced": True}),
        ):
            tracks.add(Subtitle(id_=id_, url=f"https://x/{id_}", language=lang, codec=Subtitle.Codec.WebVTT, **flags))
        return tracks


def kept_subs(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, **flags: Any) -> set[str]:
    ids = run(monkeypatch, caplog, {1: {}}, service=SubtitleService({1: {}}), forced_subs=True, **flags)
    return set(ids["subs"])


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        # strip_sdh adds a plain copy of de, which has no plain track of its own
        (None, {"en", "en-sdh", "es", "es-cc", "de-sdh", "de-sdh_stripped", "fr", "en-forced"}),
        ("in_addition", {"en", "en-sdh", "es", "es-cc", "de-sdh", "de-sdh_stripped", "fr", "en-forced"}),
        # off makes no stripped copy, so de, which has only SDH, goes
        ("off", {"en", "es", "fr", "en-forced"}),
        ("instead", {"en-sdh", "es-cc", "de-sdh", "fr", "en-forced"}),
    ],
)
def test_sdh_mode_picks_the_subtitle_variant(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, mode: Any, expected: set[str]
) -> None:
    monkeypatch.setattr(config, "subtitle", {})
    assert kept_subs(monkeypatch, caplog, sdh_mode=mode) == expected


def test_without_strip_sdh_off_drops_a_language_that_has_only_sdh(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "subtitle", {"strip_sdh": False})
    assert kept_subs(monkeypatch, caplog, sdh_mode="off") == {"en", "es", "fr", "en-forced"}


def test_off_with_strip_sdh_and_no_mux_keeps_no_sdh_cues(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "subtitle", {"strip_sdh": True})
    kept = kept_subs(monkeypatch, caplog, sdh_mode="off", no_mux=True)
    assert kept == {"en", "es", "fr", "en-forced"}


class RegionalService(FakeService):
    """Each id is the track: a plain or flagged subtitle with that language."""

    def __init__(self, subs: tuple[tuple[str, str, dict[str, bool]], ...]) -> None:
        super().__init__({1: {}})
        self.subs = subs

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.subtitles = [
            Subtitle(id_=id_, url=f"https://x/{id_}", language=lang, codec=Subtitle.Codec.WebVTT, **flags)
            for id_, lang, flags in self.subs
        ]
        return tracks


def test_off_falls_back_to_a_plain_variant_when_the_asked_one_is_cc(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "subtitle", {})
    service = RegionalService((("en-cc", "en", {"cc": True}), ("en-gb", "en-GB", {})))
    ids = run(monkeypatch, caplog, {1: {}}, service=service, s_lang=["en"], sdh_mode="off")
    assert ids["subs"] == ["en-gb"]


def test_instead_replaces_the_plain_variant_the_sdh_track_pairs_with(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "subtitle", {})
    service = RegionalService((("en-us", "en-US", {}), ("en-sdh", "en", {"sdh": True}), ("en-gb", "en-GB", {})))
    ids = run(monkeypatch, caplog, {1: {}}, service=service, sdh_mode="instead")
    assert set(ids["subs"]) == {"en-sdh", "en-gb"}


def test_yaml_reads_a_bare_off_as_the_off_mode(tmp_path: Path) -> None:
    path = tmp_path / "unshackle.yaml"
    path.write_text("subtitle:\n  sdh_mode: off\nserve:\n  sdh_mode: off\n", encoding="utf8")
    loaded = Config.from_yaml(path)
    assert loaded.subtitle["sdh_mode"] == "off"
    assert loaded.serve["sdh_mode"] == "off"
    assert cast_dl_params(dl.cli, {"sdh_mode": loaded.serve["sdh_mode"]})["sdh_mode"] == "off"
    path.write_text("subtitle:\n  sdh_mode: on\n", encoding="utf8")
    assert Config.from_yaml(path).subtitle["sdh_mode"] is True


def test_a_true_config_mode_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both front doors run check_options, so the CLI and an API job refuse it before the run starts."""
    monkeypatch.setattr(config, "subtitle", {"sdh_mode": True})
    with pytest.raises(PlanError, match="subtitle.sdh_mode"):
        check_options({"sdh_mode": None})
    assert "subtitle.sdh_mode" in (refusal({}) or "")


def test_the_config_mode_applies_when_the_flag_is_unset(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "subtitle", {"sdh_mode": "instead"})
    assert kept_subs(monkeypatch, caplog, sdh_mode=None) == {"en-sdh", "es-cc", "de-sdh", "fr", "en-forced"}
    assert kept_subs(monkeypatch, caplog, sdh_mode="in_addition") >= {"en", "en-sdh"}


def test_an_unknown_config_mode_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "subtitle", {"sdh_mode": "sometimes"})
    with pytest.raises(PlanError, match="subtitle.sdh_mode"):
        check_options({"sdh_mode": None})
    assert "subtitle.sdh_mode" in (refusal({}) or "")
    check_options({"sdh_mode": "off"})


def test_an_unknown_service_override_mode_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """services.<TAG>.subtitle merges into config.subtitle after check_options, so the run checks it again."""
    monkeypatch.setattr(config, "subtitle", {"sdh_mode": "insted"})
    with pytest.raises(PlanError, match="subtitle.sdh_mode must be one of off, instead, in_addition, not 'insted'"):
        kept_subs(monkeypatch, caplog, sdh_mode=None)


def test_the_api_casts_and_rejects_sdh_mode() -> None:
    assert cast_dl_params(dl.cli, {"sdh_mode": "off"})["sdh_mode"] == "off"
    assert cast_dl_params(dl.cli, {})["sdh_mode"] is None
    with pytest.raises(click.BadParameter, match="Invalid sdh_mode"):
        cast_dl_params(dl.cli, {"sdh_mode": "sometimes"})
    with pytest.raises(click.BadParameter, match="Invalid sdh_mode"):
        cast_dl_params(dl.cli, {"sdh_mode": False})
    assert "Invalid sdh_mode" in (refusal({"sdh_mode": "sometimes"}) or "")


class CaptionService(FakeService):
    """A plain es and an en subtitle, and a video whose manifest declares an es Closed Caption."""

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.videos[0].closed_captions = [{"language": "es"}]
        tracks.subtitles = [
            Subtitle(id_=lang, url=f"https://x/{lang}", language=lang, codec=Subtitle.Codec.WebVTT)
            for lang in ("en", "es")
        ]
        return tracks


@pytest.mark.parametrize(
    ("mode", "extracted", "expected"),
    [
        ("in_addition", True, {"en", "es", "cc"}),
        ("instead", True, {"en", "cc"}),
        ("off", False, {"en", "es"}),
    ],
)
def test_sdh_mode_governs_closed_caption_extraction(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    extracted: bool,
    expected: set[str],
) -> None:
    calls: list[str] = []

    def ccextractor(self: Video, track_id: str, **_: Any) -> Subtitle:
        calls.append(track_id)
        return Subtitle(id_="cc", url="https://x/cc", language="es", codec=Subtitle.Codec.SubRip)

    def after_captions(title: Episode, *_: Any) -> None:
        raise Selected(title.tracks)

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    monkeypatch.setattr("unshackle.commands.dl.remux_music_tracks", after_captions)
    ids = run(monkeypatch, caplog, {1: {}}, service=CaptionService({1: {}}), to_end=True, sdh_mode=mode)
    assert bool(calls) is extracted
    assert set(ids["subs"]) == expected


class ForcedCaptionService(CaptionService):
    """CaptionService plus a forced en subtitle, so a -fso run keeps the title."""

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.add(
            Subtitle(
                id_="en-forced", url="https://x/en-forced", language="en", codec=Subtitle.Codec.WebVTT, forced=True
            )
        )
        return tracks


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ({}, {"en", "es", "cc"}),
        ({"s_lang": ["es"]}, {"es", "cc"}),
        ({"s_lang": ["en"]}, {"en"}),
        ({"s_lang": ["-es"]}, {"en"}),
        ({"forced_subs_only": True}, {"en-forced"}),
    ],
)
def test_in_addition_applies_the_subtitle_filters_to_an_extracted_caption(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    flags: dict[str, Any],
    expected: set[str],
) -> None:
    def ccextractor(self: Video, track_id: str, **_: Any) -> Subtitle:
        cc = Subtitle(id_="cc", url="https://x/cc", language="es", codec=Subtitle.Codec.SubRip)
        cc.path = tmp_path / "cc.srt"
        cc.path.write_text("", encoding="utf8")
        return cc

    def after_captions(title: Episode, *_: Any) -> None:
        raise Selected(title.tracks)

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    monkeypatch.setattr("unshackle.commands.dl.remux_music_tracks", after_captions)
    service = ForcedCaptionService({1: {}})
    ids = run(monkeypatch, caplog, {1: {}}, service=service, to_end=True, sdh_mode="in_addition", **flags)
    assert set(ids["subs"]) == expected
    # a rejected caption leaves no file in the temp directory
    assert (tmp_path / "cc.srt").exists() is ("cc" in expected)


def test_instead_keeps_the_sidecars_in_step_with_an_extracted_caption(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    sidecars: list[str] = []

    class OnDisk(CaptionService):
        def get_tracks(self, title: Episode) -> Tracks:
            tracks = super().get_tracks(title)
            for sub in tracks.subtitles:
                sub.path = tmp_path / f"{sub.id}.vtt"
                sub.path.write_text("WEBVTT\n", encoding="utf8")
            return tracks

    def ccextractor(self: Video, track_id: str, **_: Any) -> Subtitle:
        cc = Subtitle(id_="cc", url="https://x/cc", language="es", codec=Subtitle.Codec.SubRip)
        cc.path = tmp_path / "cc.srt"
        cc.path.write_text("", encoding="utf8")
        return cc

    def after_captions(title: Episode, *_: Any) -> None:
        # save_sidecars reads title.tracks.subtitles after muxing, so on-disk tracks here define the sidecars
        sidecars.extend(s.id for s in title.tracks.subtitles if s.path and s.path.exists())
        raise Selected(title.tracks)

    monkeypatch.setattr(config, "subtitle", {"output_mode": "both"})
    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    monkeypatch.setattr("unshackle.commands.dl.remux_music_tracks", after_captions)
    ids = run(monkeypatch, caplog, {1: {}}, service=OnDisk({1: {}}), to_end=True, sdh_mode="instead")
    assert set(ids["subs"]) == {"en", "cc"}
    assert set(sidecars) == {"en", "cc"}
    assert not (tmp_path / "es.vtt").exists()


@pytest.mark.parametrize(
    ("flags", "rejected"),
    [
        ({}, False),
        ({"s_lang": ["all"]}, False),
        ({"s_lang": ["es"]}, False),
        ({"s_lang": ["en"]}, True),
        ({"s_lang_excl": ["es"]}, True),
        ({"forced_subs": True, "forced_subs_only": True}, True),
    ],
)
def test_instead_rejects_a_caption_the_subtitle_selection_leaves_out(flags: dict[str, Any], rejected: bool) -> None:
    title = episode(subtitle("en"), subtitle("es"))
    caption = subtitle("cc", "es", cc=True)
    assert selection(sdh_mode="instead", **flags).rejects_caption(caption, title) is rejected


def test_in_addition_keeps_extracted_caption_for_orig_when_title_language_is_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """With -sl orig and no title language, the inclusion filter is inactive and keeps extracted captions."""

    class UntypedLangCaptionService(CaptionService):
        def get_titles(self) -> Any:
            titles = super().get_titles()
            for t in titles:
                t.language = None
            return titles

    def ccextractor(self: Video, track_id: str, **_: Any) -> Subtitle:
        cc = Subtitle(id_="cc", url="https://x/cc", language="en", codec=Subtitle.Codec.SubRip)
        cc.path = tmp_path / "cc.srt"
        cc.path.write_text("", encoding="utf8")
        return cc

    def after_captions(title: Episode, *_: Any) -> None:
        raise Selected(title.tracks)

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    monkeypatch.setattr("unshackle.commands.dl.remux_music_tracks", after_captions)
    ids = run(
        monkeypatch,
        caplog,
        {1: {}},
        service=UntypedLangCaptionService({1: {}}),
        to_end=True,
        sdh_mode="in_addition",
        v_lang=["all"],
        a_lang=["all"],
        s_lang=["orig"],
    )
    assert "cc" in ids["subs"]


def test_rejected_caption_delete_oserror_does_not_abort_download(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """A filesystem error unlinking a rejected caption omits the caption without aborting the title."""

    def ccextractor(self: Video, track_id: str, **_: Any) -> Subtitle:
        cc = Subtitle(id_="cc", url="https://x/cc", language="es", codec=Subtitle.Codec.SubRip)
        cc.path = tmp_path / "cc.srt"
        cc.path.write_text("", encoding="utf8")

        def fail_delete() -> None:
            raise OSError("permission denied")

        monkeypatch.setattr(cc, "delete", fail_delete)
        return cc

    def after_captions(title: Episode, *_: Any) -> None:
        raise Selected(title.tracks)

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    monkeypatch.setattr("unshackle.commands.dl.remux_music_tracks", after_captions)
    ids = run(
        monkeypatch,
        caplog,
        {1: {}},
        service=CaptionService({1: {}}),
        to_end=True,
        sdh_mode="in_addition",
        s_lang=["en"],
    )
    assert "cc" not in ids["subs"]
    assert "en" in ids["subs"]
