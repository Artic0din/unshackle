"""The search command skips the login for a service that sets ANONYMOUS_SEARCH, and saves only the cookies it changed."""

from types import SimpleNamespace

import pytest
import requests
from requests.cookies import RequestsCookieJar, create_cookie

from unshackle.commands import search as search_command
from unshackle.core import login
from unshackle.core.config import config
from unshackle.core.search_result import SearchResult


class _SearchService:
    ANONYMOUS_SEARCH = False

    def __init__(self):
        self.calls = []
        self.session = SimpleNamespace(cookies=object())

    def authenticate(self, cookies, credential):
        self.calls.append("authenticate")

    def search(self):
        yield SearchResult(id_="abc", title="A Title")


@pytest.fixture
def login_calls(monkeypatch, tmp_path):
    calls = []

    def record(name, value):
        def call(*args):
            calls.append(name)
            return value

        return call

    login = search_command.login
    monkeypatch.setattr(login, "get_cookie_jar", record("get_cookie_jar", None))
    monkeypatch.setattr(login, "get_credentials", record("get_credentials", None))
    monkeypatch.setattr(login, "get_cookie_path", record("get_cookie_path", tmp_path / "cookies.txt"))
    monkeypatch.setattr(login, "save_cookies", record("save_cookies", None))
    return calls


def test_search_authenticates_and_saves_cookies_by_default(login_calls):
    service = _SearchService()
    search_command.result(service)

    assert service.calls == ["authenticate"]
    assert login_calls == ["get_cookie_jar", "get_credentials", "get_cookie_path", "save_cookies"]


def test_anonymous_search_touches_no_login_material_and_no_cookie_file(login_calls):
    service = _SearchService()
    service.ANONYMOUS_SEARCH = True
    search_command.result(service)

    assert service.calls == []
    assert login_calls == []


class _SignedInSearch(_SearchService):
    """Rotates ``a`` while it searches, as a sign-in in another process refreshes ``sid`` in the cookie file."""

    def __init__(self):
        super().__init__()
        self.session = requests.Session()

    def authenticate(self, cookies, credential):
        self.session.cookies.update(cookies)

    def search(self):
        self.session.cookies.set_cookie(create_cookie("a", "2", domain=".example.com"))
        refresh = RequestsCookieJar()
        refresh.set_cookie(create_cookie("sid", "NEW", domain=".example.com"))
        login.save_login_cookies(type(self).__name__, None, refresh)
        yield from super().search()


def test_search_saves_its_own_cookie_changes_and_keeps_a_sign_in_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / f"{_SignedInSearch.__name__}.txt"
    file.write_text("".join(f".example.com\tTRUE\t/\tFALSE\t0\t{n}\t{v}\n" for n, v in (("a", "1"), ("sid", "old"))))

    search_command.result(_SignedInSearch())

    assert {c.name: c.value for c in login.load_cookie_file(file)} == {"a": "2", "sid": "NEW"}
