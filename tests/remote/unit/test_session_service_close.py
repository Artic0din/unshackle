"""The end of a remote session closes its service once, on a worker thread, after the work that still uses it."""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest

from unshackle.core.api import handlers
from unshackle.core.api import session_store as session_store_module
from unshackle.core.api.session_store import SessionStore

pytestmark = pytest.mark.unit

SESSION_ID = "8f0c2b6e-4a59-4c1d-9a63-2f5e7b1d0c44"


class Service:
    """Records the thread of each close() call, and raises ``error`` from it when set."""

    def __init__(self, error: type[BaseException] | None = None) -> None:
        self.error = error
        self.closes: list[threading.Thread] = []
        self.authenticated = threading.Event()
        self.log = logging.getLogger("Service")

    def authenticate(self, cookies: object = None, credential: object = None) -> None:
        self.authenticated.wait(5)

    def close(self) -> None:
        self.closes.append(threading.current_thread())
        if self.error is not None:
            raise self.error("lease gone")


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> SessionStore:
    """A fresh store that the handlers reach through get_session_store()."""
    store = SessionStore()
    monkeypatch.setattr(session_store_module, "session_store", store)
    return store


async def settled(store: SessionStore) -> None:
    await asyncio.wait_for(asyncio.gather(*store._logins), 5)


async def test_a_client_delete_closes_the_service_off_the_loop(store: SessionStore) -> None:
    service = Service()
    entry = await store.create("EXAMPLE", service, session_id="sess")
    entry.presence.attached()

    await handlers.session_delete_handler("sess")
    await settled(store)

    assert len(service.closes) == 1
    assert service.closes[0] is not threading.current_thread()


@pytest.mark.parametrize("via", ["get", "sweep"])
async def test_an_idle_expiry_closes_the_service(store: SessionStore, via: str) -> None:
    service = Service()
    entry = await store.create("EXAMPLE", service, session_id="sess")
    entry.idle_since = time.monotonic() - store.ttl - 100

    if via == "get":
        assert await store.get("sess") is None
    else:
        assert await store.cleanup_expired() == 1
    await settled(store)

    assert len(service.closes) == 1


async def test_a_delete_an_expiry_and_a_shutdown_close_the_service_once(store: SessionStore) -> None:
    service = Service()
    entry = await store.create("EXAMPLE", service, session_id="sess")
    entry.idle_since = time.monotonic() - store.ttl - 100

    await asyncio.gather(store.delete("sess"), store.cleanup_expired(), store.get("sess"), store.delete("sess"))
    await store.close()

    assert len(service.closes) == 1


async def test_the_close_waits_for_the_request_that_holds_the_service(store: SessionStore) -> None:
    service = Service()
    entry = await store.create("EXAMPLE", service, session_id="sess")
    await entry.lock.acquire()

    assert await store.delete("sess")
    await asyncio.sleep(0.05)
    assert service.closes == []

    entry.lock.release()
    await settled(store)
    assert len(service.closes) == 1


async def test_the_close_waits_for_a_login_that_still_runs(store: SessionStore) -> None:
    service = Service()
    entry = await store.create("EXAMPLE", service, session_id="sess")
    login_ends = asyncio.Event()
    entry.login = asyncio.create_task(login_ends.wait())
    store.track_login(entry.login)

    assert await store.delete("sess")
    await asyncio.sleep(0.05)
    assert service.closes == []

    login_ends.set()
    await settled(store)
    assert len(service.closes) == 1


@pytest.mark.usefixtures("example_service")
async def test_the_create_handler_hands_its_login_to_the_session(
    store: SessionStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = Service()
    monkeypatch.setattr(handlers, "launch_served", lambda *args, **kwargs: handlers.Launched(service, None, None))

    await handlers.session_create_handler({"service": "EXAMPLE", "title_id": "movie-0001", "session_id": SESSION_ID})
    entry = store.peek(SESSION_ID)
    assert entry is not None and entry.login is not None and not entry.login.done()

    assert await store.delete(SESSION_ID)
    await asyncio.sleep(0.05)
    assert service.closes == []

    service.authenticated.set()
    await settled(store)
    assert len(service.closes) == 1


@pytest.mark.parametrize("error", [RuntimeError, SystemExit], ids=["raises", "exits"])
async def test_a_close_that_fails_is_logged_and_the_teardown_goes_on(
    store: SessionStore, caplog: pytest.LogCaptureFixture, error: type[BaseException]
) -> None:
    broken, other = Service(error), Service()
    first = await store.create("EXAMPLE", broken, session_id="a")
    await store.create("EXAMPLE", other, session_id="b")

    with caplog.at_level(logging.WARNING, logger="api.session"):
        await store.close()

    assert len(broken.closes) == 1 and len(other.closes) == 1
    assert store.session_count == 0 and first.channel.ended
    assert "Could not close the service of session a: lease gone" in caplog.text


@pytest.mark.usefixtures("example_service")
async def test_slow_login_outlasting_shutdown_still_closes_service(
    store: SessionStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from unshackle.core.api import session_store as store_mod

    service = Service()
    monkeypatch.setattr(store_mod, "LOGIN_WAIT", 0.05)
    monkeypatch.setattr(handlers, "launch_served", lambda *args, **kwargs: handlers.Launched(service, None, None))

    await handlers.session_create_handler({"service": "EXAMPLE", "title_id": "movie-0001", "session_id": SESSION_ID})
    with caplog.at_level(logging.WARNING, logger="api.session"):
        await store.close()
    assert "Timed out waiting" in caplog.text

    # Simulate aiohttp.web.run_app cancelling pending tasks when closing the loop.
    pending = list(store._logins)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    assert service.closes == []

    # When the worker thread finishes authenticate() later, it still closes the retired service once.
    service.authenticated.set()
    for _ in range(100):
        if service.closes:
            break
        await asyncio.sleep(0.02)
    assert len(service.closes) == 1


async def test_close_service_is_idempotent(store: SessionStore) -> None:
    service = Service()
    entry = await store.create("EXAMPLE", service, session_id="idem")
    entry.close_service()
    entry.close_service()
    assert len(service.closes) == 1


async def test_graceful_shutdown_closes_sessions_before_disconnecting_tunnels(
    store: SessionStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.server
    import socketserver

    import requests
    from aiohttp import web

    from unshackle.commands.serve import _install_session_store
    from unshackle.core import tunnel
    from unshackle.core.api.routes import setup_routes

    monkeypatch.setattr(tunnel, "is_public_ip", lambda _address: True)
    monkeypatch.setattr(tunnel, "dialled_itself", lambda _writer: False)

    hits: list[str] = []

    class LeaseTarget(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            body = b"released"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None:
            pass

    target = socketserver.ThreadingTCPServer(("127.0.0.1", 0), LeaseTarget)
    threading.Thread(target=target.serve_forever, daemon=True).start()
    target_port = target.server_address[1]

    app = web.Application()
    _install_session_store(app)
    setup_routes(app, remote_only=True)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    client = tunnel.TunnelClient(f"http://127.0.0.1:{port}", {"X-Secret-Key": "alice"})
    close_results: list[int | Exception] = []
    try:
        tunnel_id = await asyncio.to_thread(client.start)
        proxy = tunnel.tunnel_proxy(tunnel_id, "alice")
        assert proxy is not None

        class LeaseService:
            def close(self) -> None:
                try:
                    resp = requests.get(f"http://127.0.0.1:{target_port}/release", proxies={"all": proxy}, timeout=5)
                    close_results.append(resp.status_code)
                except Exception as exc:
                    close_results.append(exc)

        await store.create("EXAMPLE", LeaseService(), session_id="lease-session")

        await asyncio.wait_for(runner.cleanup(), timeout=5)
    finally:
        await asyncio.to_thread(client.stop)
        target.shutdown()
        target.server_close()

    assert close_results == [200]
    assert hits == ["/release"]
    assert not tunnel.TUNNELS


async def test_session_store_close_ends_pending_creations_and_refuses_new_sessions() -> None:
    """In-flight session creations cannot register after SessionStore.close() begins."""
    from unshackle.core.api.session_store import APIError, PendingCreate

    store = SessionStore()
    pending = PendingCreate("in-flight", "EXAMPLE", "alice", "127.0.0.1")

    async with store.creating(pending):
        await store.close()
        assert pending.ended
        with pytest.raises(APIError):
            await store.create("EXAMPLE", object(), pending=pending)

    assert store.peek("in-flight") is None


class PlaybackService(Service):
    """Records release_playback and close calls in order, optionally raising on selected title IDs."""

    LICENSE_FIRST = False

    def __init__(self, release_errors: dict[str, type[BaseException]] | None = None) -> None:
        super().__init__()
        self.release_errors = release_errors or {}
        self.events: list[tuple[str, ...]] = []
        self.session = type("StubHttpSession", (), {"headers": {}, "cookies": []})()

    def get_tracks(self, title: object) -> object:
        from unshackle.core.tracks import Tracks

        return Tracks()

    def get_chapters(self, title: object) -> list[object]:
        return []

    def decrypts_samples(self, track: object) -> bool:
        return False

    def fairplay_bridge(self) -> None:
        return None

    def release_playback(self, title: object, outcome: str) -> None:
        title_id = str(getattr(title, "id", title))
        self.events.append(("release", title_id, outcome))
        if err := self.release_errors.get(title_id):
            raise err(f"release boom for {title_id}")

    def close(self) -> None:
        self.events.append(("close",))
        super().close()


def _movie(title_id: str) -> object:
    from unshackle.core.titles.movie import Movie

    return Movie(id_=title_id, service=object, name=f"Film {title_id}", year=2024, language=None)


async def _session_with_titles(
    store: SessionStore,
    service: PlaybackService,
    title_ids: tuple[str, ...] = ("title-1",),
    session_id: str = "sess",
) -> session_store_module.SessionEntry:
    entry = await store.create("EXAMPLE", service, session_id=session_id)
    for title_id in title_ids:
        entry.title_map[title_id] = _movie(title_id)
    entry.presence.attached()
    return entry


async def test_delete_without_release_releases_active_title_as_failed_before_close(
    store: SessionStore,
) -> None:
    service = PlaybackService()
    await _session_with_titles(store, service)

    resp = await handlers.session_tracks_handler({"title_id": "title-1"}, "sess")
    assert resp.status == 200

    await handlers.session_delete_handler("sess")
    await settled(store)

    assert service.events == [("release", "title-1", "failed"), ("close",)]


@pytest.mark.parametrize("via", ["get", "sweep"])
async def test_expiry_without_release_releases_active_title_as_failed_before_close(
    store: SessionStore, via: str
) -> None:
    service = PlaybackService()
    entry = await _session_with_titles(store, service)

    resp = await handlers.session_tracks_handler({"title_id": "title-1"}, "sess")
    assert resp.status == 200
    entry.idle_since = time.monotonic() - store.ttl - 100

    if via == "get":
        assert await store.get("sess") is None
    else:
        assert await store.cleanup_expired() == 1
    await settled(store)

    assert service.events == [("release", "title-1", "failed"), ("close",)]


async def test_shutdown_without_release_releases_active_title_as_failed_before_close(
    store: SessionStore,
) -> None:
    service = PlaybackService()
    await _session_with_titles(store, service)

    resp = await handlers.session_tracks_handler({"title_id": "title-1"}, "sess")
    assert resp.status == 200

    await store.close()

    assert service.events == [("release", "title-1", "failed"), ("close",)]


async def test_normal_release_clears_active_title_so_retirement_does_not_double_release(
    store: SessionStore,
) -> None:
    service = PlaybackService()
    await _session_with_titles(store, service)

    await handlers.session_tracks_handler({"title_id": "title-1"}, "sess")
    await handlers.session_release_handler({"title_id": "title-1", "outcome": "completed"}, "sess")
    await store.delete("sess")
    await settled(store)

    assert service.events == [("release", "title-1", "completed"), ("close",)]


async def test_failed_release_handler_keeps_active_title_for_retirement_retry(
    store: SessionStore,
) -> None:
    service = PlaybackService(release_errors={"title-1": RuntimeError})
    await _session_with_titles(store, service)

    await handlers.session_tracks_handler({"title_id": "title-1"}, "sess")
    await handlers.session_release_handler({"title_id": "title-1", "outcome": "completed"}, "sess")
    await store.delete("sess")
    await settled(store)

    assert service.events == [
        ("release", "title-1", "completed"),
        ("release", "title-1", "failed"),
        ("close",),
    ]


async def test_reused_track_id_across_episodes_does_not_reactivate_completed_episode(
    store: SessionStore,
) -> None:
    from unshackle.core.tracks import Tracks, Video

    service = PlaybackService()
    entry = await _session_with_titles(store, service, title_ids=("ep-1", "ep-2"))

    entry.add_tracks("ep-1", Tracks([Video(id_="v1", url="https://example.invalid/1.mp4", language="en")]))
    entry.mark_track_active("v1")
    await handlers.session_release_handler({"title_id": "ep-1", "outcome": "completed"}, "sess")

    entry.add_tracks("ep-2", Tracks([Video(id_="v1", url="https://example.invalid/2.mp4", language="en")]))
    entry.mark_track_active("v1")
    await handlers.session_release_handler({"title_id": "ep-2", "outcome": "completed"}, "sess")

    await store.delete("sess")
    await settled(store)

    assert service.events == [
        ("release", "ep-1", "completed"),
        ("release", "ep-2", "completed"),
        ("close",),
    ]


@pytest.mark.parametrize("error", [RuntimeError, SystemExit], ids=["raises", "exits"])
async def test_failing_release_on_retirement_still_releases_other_titles_and_closes(
    store: SessionStore, caplog: pytest.LogCaptureFixture, error: type[BaseException]
) -> None:
    service = PlaybackService(release_errors={"title-1": error})
    await _session_with_titles(store, service, title_ids=("title-1", "title-2"))

    await handlers.session_tracks_handler({"title_id": "title-1"}, "sess")
    await handlers.session_tracks_handler({"title_id": "title-2"}, "sess")

    with caplog.at_level(logging.WARNING, logger="api.session"):
        await store.delete("sess")
        await settled(store)

    assert service.events == [
        ("release", "title-1", "failed"),
        ("release", "title-2", "failed"),
        ("close",),
    ]
    assert "release boom for title-1" in caplog.text


async def test_license_request_marks_title_active_for_retirement_release(
    store: SessionStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from aiohttp import web

    from unshackle.core.api import server_keys
    from unshackle.core.remote_protocol import LicensingMode, Licensor

    service = PlaybackService()
    entry = await _session_with_titles(store, service, title_ids=("title-1", "title-2"))
    entry.licensing = LicensingMode(Licensor.SERVER_CDM)
    track1 = SimpleNamespace(id="trk-1", drm=None, data={})
    track2 = SimpleNamespace(id="trk-2", drm=None, data={})
    entry.tracks = {"trk-1": track1, "trk-2": track2}  # type: ignore[dict-item]
    entry.tracks_by_title = {"title-1": {"trk-1": track1}, "title-2": {"trk-2": track2}}  # type: ignore[dict-item]

    monkeypatch.setattr(handlers, "handle_proxy_license", lambda *a, **k: web.json_response({"license": "b2s="}))
    monkeypatch.setattr(
        server_keys, "resolve_batch", lambda *a, **k: server_keys.BatchKeys(keys={"trk-2": {"kid": "key"}})
    )
    monkeypatch.setattr(handlers, "request_policy", lambda _req: SimpleNamespace(allows=lambda *a: True))

    handlers.license_response(
        {"track_id": "trk-1", "challenge": "Qw==", "drm_type": "widevine", "mode": "proxy"},
        entry,
        "sess",
        None,
    )
    handlers.license_response(
        {"track_ids": ["trk-2"], "drm_type": "widevine", "mode": "server_cdm"},
        entry,
        "sess",
        None,
    )

    await store.delete("sess")
    await settled(store)

    assert service.events == [
        ("release", "title-1", "failed"),
        ("release", "title-2", "failed"),
        ("close",),
    ]


async def test_close_service_with_active_titles_is_idempotent(store: SessionStore) -> None:
    service = PlaybackService()
    entry = await _session_with_titles(store, service)

    await handlers.session_tracks_handler({"title_id": "title-1"}, "sess")
    entry.close_service()
    entry.close_service()

    assert service.events == [("release", "title-1", "failed"), ("close",)]
