"""Unit tests for SearchResult.image and Episode series_cover_url across the REST API."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from langcodes import Language

from unshackle.core.api import handlers
from unshackle.core.api.handlers import list_titles_handler, search_handler
from unshackle.core.cacher import Cacher
from unshackle.core.remote_service import RemoteService
from unshackle.core.search_result import SearchResult
from unshackle.core.titles.episode import Episode
from unshackle.core.titles.movie import Movie
from unshackle.core.wire import build_title, serialize_title

pytestmark = pytest.mark.unit


class _FakeSvc:
    pass


def _episode(data: Any = None, **overrides: Any) -> Episode:
    base: dict[str, Any] = dict(
        id_="ep-0001",
        service=_FakeSvc,
        title="My Show",
        season=1,
        number=1,
        name="Pilot",
        year=2024,
        language=Language.get("en"),
        data=data,
    )
    base.update(overrides)
    return Episode(**base)


def _movie(data: Any = None) -> Movie:
    return Movie(
        id_="movie-0001",
        service=_FakeSvc,
        name="Film",
        year=2024,
        language=Language.get("en"),
        data=data,
    )


class _FakeSearchService:
    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results
        self.cache = Cacher("FAKE")

    def search(self) -> list[SearchResult]:
        return self._results


class _FakeListService:
    def __init__(self, titles: list[Any]) -> None:
        self._titles = titles

    def get_titles(self) -> list[Any]:
        return self._titles


def _stub_launch(monkeypatch: pytest.MonkeyPatch, service: Any) -> None:
    monkeypatch.setattr(handlers, "validate_service", lambda tag, request=None: "FAKE")
    monkeypatch.setattr(handlers, "launch_served", lambda *a, **kw: handlers.Launched(service, None, None))


def _stub_search_service(monkeypatch: pytest.MonkeyPatch, results: list[SearchResult]) -> None:
    _stub_launch(monkeypatch, _FakeSearchService(results))


async def test_search_result_with_image_serializes_in_api_search(monkeypatch: pytest.MonkeyPatch) -> None:
    poster = "https://example.com/poster.jpg"
    sr = SearchResult(
        id_="12345",
        title="Planet Earth",
        description="A nature series.",
        label="HD",
        url="https://example.com/title/12345",
        image=poster,
        entitlement="Episodes available",
        channel="Partner Channel",
    )
    assert sr.image == poster
    assert sr.to_dict() == {
        "id": "12345",
        "title": "Planet Earth",
        "description": "A nature series.",
        "label": "HD",
        "url": "https://example.com/title/12345",
        "image": poster,
        "entitlement": "Episodes available",
        "channel": "Partner Channel",
    }

    _stub_search_service(monkeypatch, [sr])
    response = await search_handler({"service": "FAKE", "query": "planet"})
    body = json.loads(response.body)
    assert body["count"] == 1
    assert body["results"] == [sr.to_dict()]
    assert body["results"][0]["image"] == poster


@pytest.mark.parametrize("image_kwargs", [{}, {"image": None}, {"image": ""}], ids=["omitted", "none", "empty"])
async def test_search_result_without_image_serializes_exactly_as_before(
    monkeypatch: pytest.MonkeyPatch, image_kwargs: dict[str, Any]
) -> None:
    sr = SearchResult(id_="12345", title="Planet Earth", **image_kwargs)
    serialized = sr.to_dict()
    assert serialized == {
        "id": "12345",
        "title": "Planet Earth",
        "description": None,
        "label": None,
        "url": None,
    }
    assert list(serialized.keys()) == ["id", "title", "description", "label", "url"]
    assert "image" not in serialized

    _stub_search_service(monkeypatch, [sr])
    response = await search_handler({"service": "FAKE", "query": "planet"})
    body = json.loads(response.body)
    assert body["results"] == [
        {
            "id": "12345",
            "title": "Planet Earth",
            "description": None,
            "label": None,
            "url": None,
        }
    ]


def test_search_result_rejects_non_string_image() -> None:
    with pytest.raises(TypeError, match="Expected image"):
        SearchResult(id_="12345", title="Planet Earth", image=123)  # type: ignore[arg-type]


def test_remote_service_search_forwards_image() -> None:
    class _FakeClient:
        server_url = "https://server.example"
        tunnel: Any = None

        def post(self, endpoint: str, data: dict[str, Any]) -> dict[str, Any]:
            return {
                "results": [
                    {
                        "id": "t1",
                        "title": "With Art",
                        "image": "https://example.com/art.jpg",
                        "entitlement": "Available",
                        "channel": "Partner Channel",
                    },
                    {"id": "t2", "title": "Without Art", "entitlement": 42, "channel": None},
                ]
            }

    svc = RemoteService.__new__(RemoteService)
    svc.service_tag = "TEST"
    svc.title_id = "query"
    svc.client = _FakeClient()  # type: ignore[assignment]
    svc.ctx = SimpleNamespace(parent=SimpleNamespace(params={}), obj=None)  # type: ignore[assignment]
    svc._server_accounts = {"global": True}
    svc._anonymous_search = True
    svc.save_returned_cache = lambda data, profile=None: None  # type: ignore[method-assign]

    results = list(svc.search())
    assert [r.image for r in results] == ["https://example.com/art.jpg", None]
    assert results[0].to_dict()["image"] == "https://example.com/art.jpg"
    assert results[0].to_dict()["entitlement"] == "Available"
    assert results[0].to_dict()["channel"] == "Partner Channel"
    assert "entitlement" not in results[1].to_dict()
    assert "channel" not in results[1].to_dict()
    assert "image" not in results[1].to_dict()


async def test_episode_with_series_cover_url_returns_it_from_list_titles(monkeypatch: pytest.MonkeyPatch) -> None:
    ep = _episode(
        data={
            "cover_url": "https://example.com/ep1.jpg",
            "series_cover_url": "https://example.com/series.jpg",
        }
    )
    serialized = serialize_title(ep, None)
    assert serialized["cover_url"] == "https://example.com/ep1.jpg"
    assert serialized["series_cover_url"] == "https://example.com/series.jpg"

    _stub_launch(monkeypatch, _FakeListService([ep]))
    response = await list_titles_handler({"service": "FAKE", "title_id": "show-1"})
    body = json.loads(response.body)
    assert body["titles"][0]["cover_url"] == "https://example.com/ep1.jpg"
    assert body["titles"][0]["series_cover_url"] == "https://example.com/series.jpg"


@pytest.mark.parametrize(
    "data",
    [None, {}, {"series_cover_url": None}, {"series_cover_url": ""}, {"series_cover_url": 123}],
    ids=["no-data", "empty-dict", "none", "empty-string", "non-string"],
)
def test_episode_without_valid_series_cover_url_omits_key(data: Any) -> None:
    serialized = serialize_title(_episode(data=data), None)
    assert "series_cover_url" not in serialized


def test_movie_never_emits_series_cover_url() -> None:
    movie = _movie(
        data={
            "cover_url": "https://example.com/movie.jpg",
            "series_cover_url": "https://example.com/should-not-appear.jpg",
        }
    )
    serialized = serialize_title(movie, None)
    assert serialized["cover_url"] == "https://example.com/movie.jpg"
    assert "series_cover_url" not in serialized


def test_series_cover_url_survives_remote_build_title_round_trip() -> None:
    ep = _episode(data={"series_cover_url": "https://example.com/series.jpg"})
    rebuilt = build_title(serialize_title(ep, None), "FAKE", "fallback-id")
    assert isinstance(rebuilt, Episode)
    assert rebuilt.data["series_cover_url"] == "https://example.com/series.jpg"

    plain_rebuilt = build_title(serialize_title(_episode(), None), "FAKE", "fallback-id")
    assert "series_cover_url" not in (plain_rebuilt.data or {})
