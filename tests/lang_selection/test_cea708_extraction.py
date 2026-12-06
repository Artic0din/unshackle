"""CEA-708 Closed Captions through the real dl.result() loop: one CC track per declared SERVICE<n>, gated by sdh_mode."""

from __future__ import annotations

from typing import Any

import pytest

from tests.lang_selection.test_kind_only_selection import FakeService, Selected, run
from unshackle.core.config import config
from unshackle.core.titles import Episode
from unshackle.core.tracks import Subtitle, Tracks, Video


class ServiceCaptions(FakeService):
    """A plain en subtitle and a video whose manifest declares en SERVICE1 and es SERVICE2."""

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.videos[0].closed_captions = [
            {"language": "en", "name": "English", "instream_id": "SERVICE1"},
            {"language": "es", "name": "Español", "instream_id": "SERVICE2"},
        ]
        tracks.subtitles = [Subtitle(id_="en", url="https://x/en", language="en", codec=Subtitle.Codec.WebVTT)]
        return tracks


def captions(self: Video) -> list[Subtitle]:
    return [
        Subtitle(id_=f"cea708-{n}", url="", language=lang, codec=Subtitle.Codec.SubRip, cc=True)
        for n, lang in ((1, "en"), (2, "es"))
    ]


def extract(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, mode: str, cea708: Any
) -> tuple[set[str], list[str]]:
    ccextracted: list[str] = []

    def ccextractor(self: Video, track_id: str, **_: Any) -> Subtitle:
        ccextracted.append(track_id)
        return Subtitle(id_="cc", url="", language="en", codec=Subtitle.Codec.SubRip)

    def after_captions(title: Episode, *_: Any) -> None:
        raise Selected(title.tracks)

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr(Video, "extract_cea708", cea708)
    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    monkeypatch.setattr("unshackle.commands.dl.remux_music_tracks", after_captions)
    ids = run(monkeypatch, caplog, {1: {}}, service=ServiceCaptions({1: {}}), to_end=True, sdh_mode=mode)
    return set(ids["subs"]), ccextracted


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("in_addition", {"en", "cea708-1", "cea708-2"}),
        # each caption replaces the plain track of its language
        ("instead", {"cea708-1", "cea708-2"}),
    ],
)
def test_each_declared_service_becomes_a_cc_track(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, mode: str, expected: set[str]
) -> None:
    subs, ccextracted = extract(monkeypatch, caplog, mode, captions)
    assert subs == expected
    assert ccextracted == []  # the CEA-708 tracks take the place of the single CCExtractor track


def test_sdh_mode_off_skips_cea708_extraction(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    subs, ccextracted = extract(monkeypatch, caplog, "off", lambda _: pytest.fail("extracted under sdh_mode off"))
    assert subs == {"en"}
    assert ccextracted == []


def test_no_cea708_captions_falls_back_to_ccextractor(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    subs, ccextracted = extract(monkeypatch, caplog, "in_addition", lambda _: [])
    assert subs == {"en", "cc"}
    assert len(ccextracted) == 1
