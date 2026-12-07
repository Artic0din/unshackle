"""CCExtractor language lookup through the real dl.result() loop: prefer CC1 over closed_captions[0]."""

from __future__ import annotations

from typing import Any

import pytest
from langcodes import Language

from tests.lang_selection.test_kind_only_selection import FakeService, Selected, run
from unshackle.core.config import config
from unshackle.core.titles import Episode
from unshackle.core.tracks import Subtitle, Tracks, Video


class ClosedCaptionService(FakeService):
    """A title with configurable video.closed_captions, title language, and video language."""

    def __init__(
        self,
        closed_captions: list[dict[str, Any]],
        *,
        title_lang: str | None = "en",
        video_lang: str = "ja",
    ) -> None:
        super().__init__({1: {}})
        self._closed_captions = closed_captions
        self._title_lang = title_lang
        self._video_lang = video_lang

    def get_titles(self) -> Any:
        titles = super().get_titles()
        for title in titles:
            title.language = Language.get(self._title_lang) if self._title_lang else None
        return titles

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.videos[0].language = Language.get(self._video_lang)
        tracks.videos[0].closed_captions = self._closed_captions
        return tracks


@pytest.mark.parametrize(
    ("closed_captions", "title_lang", "video_lang", "expected_lang"),
    [
        pytest.param(
            [
                {"instream_id": "CC3", "language": "es"},
                {"instream_id": "CC1", "language": "fr"},
            ],
            "en",
            "ja",
            "fr",
            id="cc3-before-cc1-picks-cc1",
        ),
        pytest.param(
            [
                {"instream_id": "CC3", "language": "es"},
                {"instream_id": ' " cc1 " ', "language": "de"},
            ],
            "en",
            "ja",
            "de",
            id="quoted-lowercase-cc1-matches",
        ),
        pytest.param(
            [{"instream_id": "CC3", "language": "es"}],
            "en",
            "ja",
            "en",
            id="cc1-absent-falls-back-to-title-language",
        ),
        pytest.param(
            [
                {"instream_id": "CC3", "language": "es"},
                {"instream_id": "CC1", "language": None},
            ],
            "en",
            "ja",
            "en",
            id="cc1-without-language-falls-back-to-title-language",
        ),
        pytest.param(
            [{"instream_id": "CC3", "language": "es"}],
            None,
            "ja",
            "ja",
            id="cc1-and-title-language-absent-falls-back-to-video-language",
        ),
        pytest.param(
            [{"instream_id": "SERVICE1", "language": "es"}],
            "en",
            "ja",
            "en",
            id="service1-only-falls-back-to-title-language",
        ),
        pytest.param(
            [
                {"instream_id": "CC3", "language": "es"},
                {"instream_id": "CC1", "language": "123!!"},
            ],
            "en",
            "ja",
            "en",
            id="malformed-cc1-language-falls-back-to-title-language",
        ),
    ],
)
def test_ccextractor_prefers_cc1_language_before_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    closed_captions: list[dict[str, Any]],
    title_lang: str | None,
    video_lang: str,
    expected_lang: str,
) -> None:
    captured_languages: list[Language] = []

    def ccextractor(self: Video, track_id: str, language: Language, **_: Any) -> Subtitle:
        captured_languages.append(language)
        return Subtitle(id_=track_id, url="", language=language, codec=Subtitle.Codec.SubRip)

    def after_captions(title: Episode, *_: Any) -> None:
        raise Selected(title.tracks)

    monkeypatch.setattr(config, "subtitle", {})
    monkeypatch.setattr(Video, "extract_cea708", lambda _: [])
    monkeypatch.setattr(Video, "ccextractor", ccextractor)
    monkeypatch.setattr("unshackle.commands.dl.remux_music_tracks", after_captions)

    service = ClosedCaptionService(closed_captions, title_lang=title_lang, video_lang=video_lang)
    run(
        monkeypatch,
        caplog,
        {1: {}},
        service=service,
        to_end=True,
        sdh_mode="in_addition",
        v_lang=["all"],
        a_lang=["all"],
    )
    assert captured_languages == [Language.get(expected_lang)]
