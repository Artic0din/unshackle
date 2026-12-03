from pathlib import Path
from types import SimpleNamespace

import pytest

from unshackle.commands.dl import dl
from unshackle.core.api import download_manager, handlers
from unshackle.core.api.errors import APIError, APIErrorCode
from unshackle.core.config import config
from unshackle.core.services import Services
from unshackle.core.titles.movie import Movie, Movies
from unshackle.core.tracks import Subtitle


class MovieService:
    def __init__(self, ctx: object) -> None:
        self.movie = Movie("title", type(self), "A Film", year=2024)

    def authenticate(self, *args: object) -> None:
        pass

    def get_titles_cached(self) -> Movies:
        return Movies([self.movie])


@pytest.fixture
def movie_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    monkeypatch.setattr(config.directories, "downloads", tmp_path / "out")
    monkeypatch.setattr(config, "output_template", {"movies": "{title}.{year}"})
    monkeypatch.setattr(Services, "get_path", staticmethod(lambda _: tmp_path))
    monkeypatch.setattr(Services, "load", staticmethod(lambda _: MovieService))
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *args: None)
    monkeypatch.setattr(dl, "get_cookie_jar", staticmethod(lambda *args: None))
    monkeypatch.setattr(dl, "get_credentials", staticmethod(lambda *args: None))


def test_worker_names_sidecars_with_each_jobs_template(
    movie_worker: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def render_from_fixture(command: dl, service: MovieService, **kwargs: object) -> None:
        movie = service.movie
        subtitle = Subtitle("https://example.test/subtitle.srt", "en", codec=Subtitle.Codec.SubRip, id_="s")
        subtitle.path = tmp_path / "subtitle.srt"
        subtitle.path.write_text("fixture", encoding="utf-8")
        movie.tracks.add(subtitle)
        command.save_sidecars(movie, [tmp_path / "fixture.mkv"], "srt", {}, True, True, None, "", record=True)

    monkeypatch.setattr(dl, "result", render_from_fixture)
    monkeypatch.setattr(
        "unshackle.commands.dl.MediaInfo.parse",
        lambda _: SimpleNamespace(tracks=[], general_tracks=[], video_tracks=[], audio_tracks=[], text_tracks=[]),
    )

    for template, name in [
        ("First {title} {year}", "First A Film 2024.en.srt"),
        ("Second {title} {year}", "Second A Film 2024.en.srt"),
        (None, "A.Film.2024.en.srt"),
    ]:
        files = download_manager.perform_download("job", "EXAMPLE", "title", {"output_template": template})
        assert [Path(path).name for path in files] == [name]
    assert config.output_template == {"movies": "{title}.{year}"}


def test_worker_rejects_an_episode_variable_for_a_movie(movie_worker: None) -> None:
    with pytest.raises(APIError) as error:
        download_manager.perform_download("job", "EXAMPLE", "title", {"output_template": "{season_episode}"})

    assert error.value.error_code == APIErrorCode.INVALID_PARAMETERS
    assert "season_episode" in str(error.value)
