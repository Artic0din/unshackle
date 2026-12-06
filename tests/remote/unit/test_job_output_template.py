import logging
from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from unshackle.commands.dl import dl
from unshackle.core import login
from unshackle.core.api import download_manager, handlers
from unshackle.core.api.errors import APIError, APIErrorCode
from unshackle.core.config import config
from unshackle.core.placement import Placement
from unshackle.core.services import Services
from unshackle.core.title_source import TitleSource
from unshackle.core.titles.movie import Movie, Movies
from unshackle.core.tracks import Subtitle, Tracks


class MovieService(TitleSource):
    def __init__(self, ctx: click.Context) -> None:
        self.ctx = ctx
        self.log = logging.getLogger("MovieService")
        self.movie = Movie("title", type(self), "A Film", year=2024)

    def authenticate(self, *args: object) -> None:
        pass

    def get_titles(self) -> Movies:
        return Movies([self.movie])

    def get_titles_cached(self) -> Movies:
        return self.get_titles()

    def get_tracks(self, title: object) -> Tracks:
        return Tracks()

    def get_chapters(self, title: object) -> list:
        return []


@click.command()
@click.argument("title")
@click.pass_context
def movie_cli(ctx: click.Context, title: str) -> MovieService:
    return MovieService(ctx)


@pytest.fixture
def movie_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    monkeypatch.setattr(config.directories, "downloads", tmp_path / "out")
    monkeypatch.setattr(config, "output_template", {"movies": "{title}.{year}"})
    monkeypatch.setattr(config, "cdm", {})  # the machine's cdm map would make dl load a device
    monkeypatch.setattr(Services, "get_path", staticmethod(lambda _: tmp_path))
    monkeypatch.setattr(Services, "load", staticmethod(lambda _: SimpleNamespace(cli=movie_cli)))
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *args: None)
    monkeypatch.setattr(login, "get_cookie_jar", lambda *args: None)
    monkeypatch.setattr(login, "get_credentials", lambda *args: None)


def test_worker_names_sidecars_with_each_jobs_template(
    movie_worker: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media_info = SimpleNamespace(tracks=[], general_tracks=[], video_tracks=[], audio_tracks=[], text_tracks=[])

    def render_from_fixture(command: dl, service: MovieService, **kwargs: object) -> object:
        movie = service.movie
        subtitle = Subtitle("https://example.test/subtitle.srt", "en", codec=Subtitle.Codec.SubRip, id_="s")
        subtitle.path = tmp_path / "subtitle.srt"
        subtitle.path.write_text("fixture", encoding="utf-8")
        placement = Placement(
            movie,
            root=tmp_path / "out",
            no_folder=True,
            no_source=True,
            sample=False,
            template_override=command.output_template,
        )
        muxed = tmp_path / "fixture.mkv"
        muxed.write_text("fixture", encoding="utf-8")
        final = placement.claim(placement.folder(media_info), placement.name(media_info), muxed.suffix)  # type: ignore[arg-type]
        placed, beside = command.place_muxed_output(placement, muxed, final, "replace", [subtitle], "srt", {}, [])
        sidecars.append([path.name for path in beside])
        return command.outcome()

    sidecars: list[list[str]] = []
    monkeypatch.setattr(dl, "result", render_from_fixture)

    for template, name in [
        ("First {title} {year}", "First A Film 2024"),
        ("Second {title} {year}", "Second A Film 2024"),
        (None, "A.Film.2024"),
    ]:
        files = download_manager.perform_download("job", "EXAMPLE", "title", {"output_template": template})
        assert [Path(path).name for path in files] == [f"{name}.mkv"]
        assert sidecars.pop() == [f"{name}.en.srt"]
    assert config.output_template == {"movies": "{title}.{year}"}


def test_worker_rejects_an_episode_variable_for_a_movie(movie_worker: None) -> None:
    with pytest.raises(APIError) as error:
        download_manager.perform_download("job", "EXAMPLE", "title", {"output_template": "{season_episode}"})

    assert error.value.error_code == APIErrorCode.INVALID_PARAMETERS
    assert "season_episode" in str(error.value)
