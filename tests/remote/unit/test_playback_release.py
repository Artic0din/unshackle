"""A remote client has the service on the server release the playback of each title it ended."""

import json
from types import SimpleNamespace

import pytest

from tests.remote.key_source import remote_keys
from tests.remote.sessions import hold_session, session_entry
from unshackle.core.api import handlers
from unshackle.core.api.errors import APIError
from unshackle.core.remote_protocol import ClientErrorKind
from unshackle.core.remote_service import RemoteError, RemoteService
from unshackle.core.titles.movie import Movie

pytestmark = pytest.mark.unit

TITLE = Movie(id_="title-0001", service=object, name="Film", year=2024, language=None)


def remote_service(post) -> RemoteService:
    svc = remote_keys(server_cdm=None)
    svc._title_alias = {"title-0001": "server-title-0001"}
    svc._tracks_by_title = {"title-0001": object()}
    hold_session(svc, "sess")
    svc.client = SimpleNamespace(post=post)
    svc.log = SimpleNamespace(debug=lambda *a, **k: None)
    return svc


def test_the_client_posts_the_server_title_and_the_outcome():
    posted = []
    remote_service(lambda ep, data: posted.append((ep, data)) or {}).release_playback(TITLE, "cancelled")
    assert posted == [("/api/session/sess/release", {"title_id": "server-title-0001", "outcome": "cancelled"})]


def test_the_client_posts_nothing_for_a_title_the_server_never_played_back():
    posted = []
    svc = remote_service(lambda ep, data: posted.append((ep, data)) or {})
    svc._tracks_by_title = {}
    svc.release_playback(TITLE, "completed")
    assert posted == []


@pytest.mark.parametrize("error", [RemoteError("404 Not Found", ClientErrorKind.UNKNOWN), OSError("server down")])
def test_a_server_without_the_route_or_unreachable_does_not_raise(error):
    def post(ep, data):
        raise error

    remote_service(post).release_playback(TITLE, "completed")


@pytest.fixture
def session(monkeypatch):
    released = []

    def release_playback(title, outcome):
        released.append((title.id, outcome))

    entry = session_entry(
        service_instance=SimpleNamespace(fairplay_bridge=lambda: None, release_playback=release_playback)
    )
    entry.title_map["title-0001"] = TITLE

    async def validated(session_id, request):
        return entry

    monkeypatch.setattr(handlers, "get_validated_session", validated)
    monkeypatch.setattr(handlers, "require_authenticated", lambda s: None)
    return entry, released


async def test_the_server_has_its_service_release_the_title(session):
    entry, released = session
    resp = await handlers.session_release_handler({"title_id": "title-0001", "outcome": "failed"}, "sess")
    assert json.loads(resp.body) == {"released": True}
    assert released == [("title-0001", "failed")]


async def test_the_server_answers_released_false_when_the_service_raises(session):
    entry, released = session

    def broken(title, outcome):
        raise RuntimeError("lease gone")

    entry.service_instance.release_playback = broken
    resp = await handlers.session_release_handler({"title_id": "title-0001", "outcome": "completed"}, "sess")
    assert json.loads(resp.body) == {"released": False}


@pytest.mark.parametrize(
    "body", [{"title_id": "title-0001", "outcome": "paused"}, {"title_id": "no-such-title", "outcome": "completed"}]
)
async def test_the_server_refuses_an_unknown_outcome_or_title(session, body):
    entry, released = session
    with pytest.raises(APIError):
        await handlers.session_release_handler(body, "sess")
    assert released == []
