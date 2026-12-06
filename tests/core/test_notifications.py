"""Remote notifications: real HTTP requests to a loopback server, and the dl, serve and login hooks."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from unshackle.core import notifications
from unshackle.core.config import Config

pytestmark = pytest.mark.unit

TOKEN = "123456:SuperSecretBotToken"


class Receiver:
    """A loopback HTTP server that records each request and answers with ``status`` after ``delay`` seconds."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status = 200
        self.delay = 0.0
        self.location = ""
        self.body_length = 0
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                receiver.requests.append(
                    {"path": self.path, "headers": dict(self.headers), "json": json.loads(body or b"null")}
                )
                time.sleep(receiver.delay)
                try:
                    self.send_response(receiver.status)
                    if receiver.location:
                        self.send_header("Location", receiver.location)
                    self.send_header("Content-Length", str(receiver.body_length))
                    self.end_headers()
                    if receiver.body_length:
                        time.sleep(2)  # promise a body that never comes
                except OSError:
                    pass  # the client timed out and left

            do_GET = do_POST  # noqa: N815 - a followed 302 arrives as a GET

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def receiver() -> Iterator[Receiver]:
    server = Receiver()
    yield server
    server.close()


def send(event: str, text: str, settings: dict[str, Any]) -> None:
    for thread in notifications.notify(event, text, settings):
        thread.join(15)


def channel_settings(url: str) -> dict[str, dict[str, Any]]:
    return {
        "telegram": {"bot_token": TOKEN, "chat_id": "42", "api_url": url},
        "discord": {"webhook_url": f"{url}/api/webhooks/1/discord-secret"},
        "bark": {"server": url, "device_key": "bark-device-secret"},
        "ntfy": {"server": url, "topic": "ntfy-topic-secret", "token": "tk_ntfysecret"},
        "webhook": {"url": f"{url}/hook?key=hook-secret", "headers": {"X-Api-Key": "header-secret"}},
    }


# --- off by default ---------------------------------------------------------------------------


def test_config_has_no_notifications_by_default() -> None:
    assert Config().notifications == {}


def test_nothing_is_sent_when_unconfigured(receiver: Receiver, monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.config import config

    monkeypatch.setattr(config, "notifications", {})
    assert notifications.notify("done", "x") == []
    assert notifications.notify_outcome("EX", [Path("a.mkv")]) == []
    assert notifications.notify_needs_auth("EX", "login input") == []
    assert notifications.notify("failed", "x", settings={"events": ["failed"]}) == []
    assert receiver.requests == []


# --- channel payloads -------------------------------------------------------------------------


def test_telegram_posts_send_message(receiver: Receiver) -> None:
    send("done", "EX: 1 file: a.mkv", {"telegram": channel_settings(receiver.url)["telegram"]})
    [request] = receiver.requests
    assert request["path"] == f"/bot{TOKEN}/sendMessage"
    assert request["json"] == {
        "chat_id": "42",
        "text": "Download finished\nEX: 1 file: a.mkv",
        "disable_web_page_preview": True,
    }


def test_discord_posts_content(receiver: Receiver) -> None:
    send("failed", "EX: boom", {"discord": channel_settings(receiver.url)["discord"]})
    [request] = receiver.requests
    assert request["path"] == "/api/webhooks/1/discord-secret"
    assert request["json"] == {"content": "**Download failed**\nEX: boom", "allowed_mentions": {"parse": []}}


def test_bark_posts_push(receiver: Receiver) -> None:
    send("needs_auth", "EX is waiting", {"bark": channel_settings(receiver.url)["bark"]})
    [request] = receiver.requests
    assert request["path"] == "/push"
    assert request["json"] == {
        "device_key": "bark-device-secret",
        "title": "Login needed",
        "body": "EX is waiting",
        "group": "unshackle",
    }


def test_ntfy_posts_json_to_the_root_with_a_bearer_token(receiver: Receiver) -> None:
    send("done", "EX: 2 files", {"ntfy": channel_settings(receiver.url)["ntfy"]})
    [request] = receiver.requests
    assert request["path"] == "/"
    assert request["headers"]["Authorization"] == "Bearer tk_ntfysecret"
    assert request["json"] == {
        "topic": "ntfy-topic-secret",
        "title": "Download finished",
        "message": "EX: 2 files",
        "tags": ["done"],
    }


def test_ntfy_basic_auth(receiver: Receiver) -> None:
    settings = {"server": receiver.url, "topic": "t", "username": "me", "password": "pw"}
    send("done", "x", {"ntfy": settings})
    assert receiver.requests[0]["headers"]["Authorization"] == "Basic bWU6cHc="


def test_webhook_posts_json_with_custom_headers(receiver: Receiver) -> None:
    send("failed", "EX: boom", {"webhook": channel_settings(receiver.url)["webhook"]})
    [request] = receiver.requests
    assert request["path"] == "/hook?key=hook-secret"
    assert request["headers"]["X-Api-Key"] == "header-secret"
    assert request["json"] == {
        "event": "failed",
        "title": "Download failed",
        "message": "EX: boom",
        "source": "unshackle",
    }


def test_every_channel_gets_one_request(receiver: Receiver) -> None:
    send("done", "x", channel_settings(receiver.url))
    assert sorted(r["path"].split("?")[0] for r in receiver.requests) == [
        "/",
        "/api/webhooks/1/discord-secret",
        f"/bot{TOKEN}/sendMessage",
        "/hook",
        "/push",
    ]


# --- event filtering --------------------------------------------------------------------------


def test_events_filter_drops_unwanted_events(receiver: Receiver) -> None:
    settings = {"events": ["failed"], **channel_settings(receiver.url)}
    send("done", "x", settings)
    send("needs_auth", "x", settings)
    assert receiver.requests == []
    send("failed", "x", settings)
    assert len(receiver.requests) == 5


def test_all_events_are_sent_when_events_is_unset(receiver: Receiver) -> None:
    settings = {"webhook": {"url": receiver.url}}
    for event in notifications.EVENTS:
        send(event, "x", settings)
    assert [r["json"]["event"] for r in receiver.requests] == list(notifications.EVENTS)


# --- HTTPS enforcement ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    ["https://example.com/hook", "http://127.0.0.1:8080/x", "http://localhost/x", "http://[::1]:9000/x"],
)
def test_https_or_loopback_http_is_accepted(url: str) -> None:
    assert notifications.check_url(url, "u") == url


def test_a_webhook_keeps_its_trailing_slash_and_a_base_url_loses_it(receiver: Receiver) -> None:
    send(
        "done",
        "x",
        {"webhook": {"url": f"{receiver.url}/hook/"}, "bark": {"server": f"{receiver.url}/", "device_key": "k"}},
    )
    assert sorted(request["path"] for request in receiver.requests) == ["/hook/", "/push"]


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/hook",
        "http://localhost.evil.example/x",
        "http://127.0.0.1@evil.example/x",
        "http://10.0.0.5/x",
        "ftp://example.com/x",
        "example.com/x",
        "",
        None,
    ],
)
def test_plain_http_to_a_remote_host_is_rejected(url: Any) -> None:
    with pytest.raises(ValueError):
        notifications.check_url(url, "u")


def test_a_remote_http_channel_is_skipped_without_a_request(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("must not send")

    monkeypatch.setattr(notifications.requests, "post", no_network)
    settings = {"url": "http://hooks.example.com/secret-path-token"}
    with caplog.at_level(logging.WARNING, logger="notifications"):
        assert notifications.deliver("webhook", settings, "done", "x") is False
    assert "must use HTTPS" in caplog.text
    assert "secret-path-token" not in caplog.text


def test_redirects_are_not_followed(receiver: Receiver) -> None:
    receiver.status = 302
    receiver.location = f"{receiver.url}/followed"
    assert notifications.deliver("webhook", {"url": receiver.url}, "done", "x") is False
    assert [request["path"] for request in receiver.requests] == ["/"]


def test_a_loopback_channel_never_goes_through_a_proxy(receiver: Receiver, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{sock.getsockname()[1]}"
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, closed)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    assert notifications.deliver("webhook", {"url": receiver.url}, "done", "x") is True
    assert len(receiver.requests) == 1


def test_a_loopback_https_channel_keeps_the_environment_ca_bundle(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/nonexistent/bridge-ca.pem")
    with caplog.at_level(logging.WARNING, logger="notifications"):
        assert notifications.deliver("webhook", {"url": "https://127.0.0.1:9/hook"}, "done", "x") is False
    assert "Could not find a suitable TLS CA certificate bundle" in caplog.text


def test_a_2xx_answer_counts_without_reading_its_body(receiver: Receiver, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notifications, "TIMEOUT", 0.5)
    receiver.body_length = 10_000_000
    assert notifications.deliver("webhook", {"url": receiver.url}, "done", "x") is True


# --- redaction --------------------------------------------------------------------------------

LEAKY_ERROR = (
    "403 for https://cdn.example.com/v/manifest.mpd?Policy=abc&Signature=sig123&Key-Pair-Id=kp9 "
    "Authorization: Bearer leaked-bearer-token token=raw-token-value proxy http://user:pa55@proxy.example:8080"
)


def test_payload_text_is_redacted(receiver: Receiver) -> None:
    send("failed", LEAKY_ERROR, {"webhook": {"url": receiver.url}})
    message = receiver.requests[0]["json"]["message"]
    for secret in ("Signature", "sig123", "leaked-bearer-token", "raw-token-value", "pa55", "cdn.example.com"):
        assert secret not in message
    assert "redacted.mpd" in message


def test_notify_outcome_redacts_the_error(receiver: Receiver, monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.config import config

    monkeypatch.setattr(config, "notifications", {"webhook": {"url": receiver.url}})
    for thread in notifications.notify_outcome("EX", error=RuntimeError(LEAKY_ERROR), subject="title-1"):
        thread.join(15)
    message = receiver.requests[0]["json"]["message"]
    assert message.startswith("EX title-1: RuntimeError: 403 for redacted.mpd")
    assert "sig123" not in message and "leaked-bearer-token" not in message


@pytest.mark.parametrize(
    "error",
    [
        "Permission denied: '/mnt/media/Show/Show.S01E01.mkv'",
        "Permission denied: 'D:\\Media\\Show\\Show.S01E01.mkv'",
    ],
)
def test_absolute_folders_never_reach_a_channel(error: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.config import config

    monkeypatch.setattr(config, "redact_paths", False)
    assert notifications.scrub(error) == "Permission denied: 'Show.S01E01.mkv'"


@pytest.mark.parametrize("text", ["1/2 done", "a/b/c.mkv", "<unshackle>/temp/x.mkv", "~/Downloads/x.mkv"])
def test_relative_and_redacted_paths_pass_through(text: str) -> None:
    assert notifications.scrub(text) == text


def test_long_text_is_cut(receiver: Receiver) -> None:
    send("failed", "x" * 5000, {"webhook": {"url": receiver.url}})
    assert len(receiver.requests[0]["json"]["message"]) == notifications.MAX_TEXT


def test_a_run_without_files_or_error_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notifications, "notify", lambda *args, **kwargs: pytest.fail("must not notify"))
    assert notifications.notify_outcome("EX", []) == []


def test_done_lists_file_names_never_folders(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(notifications, "notify", lambda event, text, settings=None: sent.append((event, text)) or [])
    files = [Path(f"/home/me/Downloads/Show.S01E0{i}.mkv") for i in range(1, 8)]
    notifications.notify_outcome("EX", files)
    assert sent == [
        (
            "done",
            "EX: 7 files: Show.S01E01.mkv, Show.S01E02.mkv, Show.S01E03.mkv, Show.S01E04.mkv, Show.S01E05.mkv "
            "and 2 more",
        )
    ]


# --- failures are logged redacted and never raise ---------------------------------------------


def test_http_500_logs_a_warning_and_returns_false(receiver: Receiver, caplog: pytest.LogCaptureFixture) -> None:
    receiver.status = 500
    with caplog.at_level(logging.WARNING, logger="notifications"):
        assert notifications.deliver("telegram", channel_settings(receiver.url)["telegram"], "done", "x") is False
    assert "telegram failed: HTTP 500" in caplog.text
    assert TOKEN not in caplog.text


def test_timeout_logs_a_redacted_warning(
    receiver: Receiver, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(notifications, "TIMEOUT", 0.2)
    receiver.delay = 1.0
    with caplog.at_level(logging.WARNING, logger="notifications"):
        assert notifications.deliver("telegram", channel_settings(receiver.url)["telegram"], "done", "x") is False
    assert "Timeout" in caplog.text
    assert TOKEN not in caplog.text and "SuperSecretBotToken" not in caplog.text


def test_connection_error_logs_no_channel_secret(caplog: pytest.LogCaptureFixture) -> None:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{sock.getsockname()[1]}"
    with caplog.at_level(logging.WARNING, logger="notifications"):
        for name, settings in channel_settings(closed).items():
            assert notifications.deliver(name, settings, "done", "x") is False
    assert "ConnectionError" in caplog.text
    for secret in (TOKEN, "discord-secret", "bark-device-secret", "ntfy-topic-secret", "tk_ntfysecret", "hook-secret"):
        assert secret not in caplog.text


def test_a_failed_channel_does_not_stop_the_others(receiver: Receiver) -> None:
    settings = {"discord": {"webhook_url": "http://remote.example/x"}, "webhook": {"url": receiver.url}}
    send("done", "x", settings)
    assert len(receiver.requests) == 1


def test_malformed_config_never_raises(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="notifications"):
        assert notifications.notify("done", "x", ["not", "a", "mapping"]) == []
        assert notifications.notify("done", "x", {"pager": {"url": "https://x.example"}}) == []
        assert notifications.deliver("telegram", {"chat_id": "1"}, "done", "x") is False
        assert notifications.deliver("webhook", {"url": "https://x.example", "headers": ["x"]}, "done", "x") is False
    assert "bot_token is missing" in caplog.text


def test_unknown_event_names_are_warned_about(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="notifications"):
        assert notifications.wanted("done", {"events": ["don", "failed"]}) is False
    assert "notifications.events has unknown don" in caplog.text


def test_exit_waits_for_alerts_up_to_one_shared_deadline(receiver: Receiver) -> None:
    receiver.delay = 0.3
    [fast] = notifications.notify("done", "x", {"webhook": {"url": receiver.url}})
    assert fast.daemon  # a stuck alert cannot hold a CLI run or a serve worker open
    notifications.wait_for_alerts(5)
    assert not fast.is_alive() and len(receiver.requests) == 1

    receiver.delay = 3
    [slow] = notifications.notify("done", "x", {"webhook": {"url": receiver.url}})
    started = time.monotonic()
    notifications.wait_for_alerts(0.2)
    assert time.monotonic() - started < 1
    slow.join(15)


def test_notify_does_not_block_on_a_slow_channel(receiver: Receiver) -> None:
    receiver.delay = 1.0
    started = time.monotonic()
    threads = notifications.notify("done", "x", {"webhook": {"url": receiver.url}})
    assert time.monotonic() - started < 0.5
    for thread in threads:
        thread.join(15)
    assert len(receiver.requests) == 1


# --- hooks ------------------------------------------------------------------------------------


@pytest.fixture
def outcomes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def record(service: str, files: Any = (), error: Any = None, subject: str = "") -> list[threading.Thread]:
        calls.append((service, list(files), error, subject))
        return []

    monkeypatch.setattr(notifications, "notify_outcome", record)
    return calls


def test_dl_cli_result_notifies_done(outcomes: list[tuple[Any, ...]]) -> None:
    from unshackle.commands.dl import dl
    from unshackle.core.run_plan import RunOutcome

    run = SimpleNamespace(service="EX", result=lambda: RunOutcome([Path("a.mkv")]))
    dl.cli_result(run)  # type: ignore[arg-type]
    assert outcomes == [("EX", [Path("a.mkv")], None, "")]


def test_dl_cli_result_notifies_a_reported_failure(outcomes: list[tuple[Any, ...]]) -> None:
    from unshackle.commands.dl import dl
    from unshackle.core.run_plan import RunOutcome

    error = RuntimeError("boom")
    run = SimpleNamespace(service="EX", result=lambda: RunOutcome([], [], error))
    with pytest.raises(SystemExit):
        dl.cli_result(run)  # type: ignore[arg-type]
    assert outcomes == [("EX", [], error, "")]


def test_dl_cli_result_notifies_a_raised_failure(outcomes: list[tuple[Any, ...]]) -> None:
    from unshackle.commands.dl import dl

    error = RuntimeError("boom")

    def fail() -> None:
        raise error

    with pytest.raises(RuntimeError):
        dl.cli_result(SimpleNamespace(service="EX", result=fail))  # type: ignore[arg-type]
    assert outcomes == [("EX", [], error, "")]


@pytest.mark.parametrize("fails", [False, True])
async def test_serve_job_notifies_its_terminal_state(fails: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.api import download_manager as dm

    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        dm,
        "notify_outcome",
        lambda service, files=(), error=None, subject="": calls.append((service, files, error, subject)),
    )
    monkeypatch.setattr(dm, "record_job_history", lambda job: None)
    manager = dm.DownloadQueueManager(max_concurrent_downloads=1, job_retention_hours=24)

    async def execute(job: dm.DownloadJob) -> None:
        if fails:
            raise RuntimeError("boom with password=hunter2")
        job.status = dm.JobStatus.COMPLETED
        job.output_files = ["/srv/out/a.mkv"]

    monkeypatch.setattr(manager, "execute_download", execute)
    job = manager.create_job("EX", "title-1")
    worker = asyncio.create_task(manager.download_worker("w"))
    for _ in range(200):
        if job.status in dm.TERMINAL_STATUSES:
            break
        await asyncio.sleep(0.01)
    manager._shutdown_event.set()
    await asyncio.wait_for(worker, 5)

    if fails:
        assert calls == [("EX", (), "boom with password=***", "title-1")]
    else:
        assert calls == [("EX", ["/srv/out/a.mkv"], None, "title-1")]


def test_login_prompts_notify_needs_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core import service as service_module
    from unshackle.core.service import Service

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(service_module, "notify_needs_auth", lambda svc, what: calls.append((svc, what)) or [])

    class EX(Service):
        def __init__(self) -> None:
            self._input_bridge = SimpleNamespace(
                request_input=lambda prompt, qr=None: "123456",
                set_approval=lambda approval: None,
                ensure_active=lambda: None,
            )
            self.log = logging.getLogger("EX")

        def get_titles(self) -> Any: ...
        def get_tracks(self, title: Any) -> Any: ...
        def get_chapters(self, title: Any) -> Any: ...

    ex = EX()
    assert ex.request_input("Code?") == "123456"
    assert ex.wait_for_approval("Approve on your TV", lambda: "ok", timeout=5) == "ok"
    assert calls == [("EX", "login input"), ("EX", "a login approval")]


def test_relayed_remote_logins_notify_needs_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core import remote_channel
    from unshackle.core.remote_service import RemoteService

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(remote_channel, "notify_needs_auth", lambda svc, what: calls.append((svc, what)) or [])
    remote = RemoteService.__new__(RemoteService)
    remote.service_tag, remote.auth_qr = "EX", None
    remote._input_bridge = SimpleNamespace(request_input=lambda prompt, qr=None: "1234", set_approval=lambda a: None)
    messages = remote_channel.ServerMessages(remote)

    assert messages.ask_user("Code:") == "1234"
    messages.relay_approval({"message": "Approve on your TV", "code": "AB12"})
    messages.relay_approval({"message": "Approve on your TV", "code": "CD34"})  # a refreshed code is the same wait
    messages.relay_approval(None)
    assert calls == [("EX", "login input"), ("EX", "a login approval")]


def test_needs_auth_text_never_carries_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(notifications, "notify", lambda event, text, settings=None: sent.append((event, text)) or [])
    notifications.notify_needs_auth("EX", "a login approval")
    assert sent == [("needs_auth", "EX is waiting for a login approval")]


# --- CLI test command -------------------------------------------------------------------------


def test_util_notify_test_reports_each_channel(receiver: Receiver, monkeypatch: pytest.MonkeyPatch) -> None:
    from click.testing import CliRunner

    from unshackle.commands.util import util
    from unshackle.core.config import config

    monkeypatch.setattr(config, "notifications", {"events": ["failed"], "webhook": {"url": receiver.url}})
    result = CliRunner().invoke(util, ["notify-test"])
    assert result.exit_code == 0, result.output
    assert receiver.requests[0]["json"]["event"] == "test"

    receiver.status = 500
    result = CliRunner().invoke(util, ["notify-test"])
    assert result.exit_code == 1
    assert "Could not notify webhook" in result.output
