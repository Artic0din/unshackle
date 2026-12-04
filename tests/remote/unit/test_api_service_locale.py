"""``services.<TAG>.default_language`` / ``default_country`` and the request's ``language`` / ``country`` on the API."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import click
import pytest
from filelock import FileLock

from unshackle.core.api import handlers
from unshackle.core.api.errors import APIError, APIErrorCode
from unshackle.core.service import Service

pytestmark = pytest.mark.unit

SERVICES = {"ALPHA": {"default_language": "de", "default_country": "DE"}, "BETA": {}}


class LocaleService(Service):
    def authenticate(self, cookies: Any = None, credential: Any = None) -> None:
        pass

    def search(self) -> Any:
        yield from ()

    def get_titles(self) -> Any:
        return []

    def get_tracks(self, title: Any) -> Any:
        return None

    def get_chapters(self, title: Any) -> Any:
        return []


@pytest.fixture
def built(monkeypatch, tmp_path: Path) -> list[LocaleService]:
    """Run the real config load, parent context and service __init__; record each service built."""
    instances: list[LocaleService] = []

    @click.command()
    @click.argument("title")
    @click.pass_context
    def cli(ctx: click.Context, title: str) -> LocaleService:
        instances.append(LocaleService(ctx))
        return instances[-1]

    monkeypatch.setattr(handlers.config, "services", SERVICES)
    monkeypatch.setattr(handlers.Services, "get_path", staticmethod(lambda service: tmp_path))
    monkeypatch.setattr(handlers.Services, "load", lambda service: SimpleNamespace(cli=cli))
    monkeypatch.setattr(handlers, "resolve_handler_proxy", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *args: None)
    monkeypatch.setattr("unshackle.commands.dl.dl.get_cookie_jar", staticmethod(lambda service, profile: None))
    monkeypatch.setattr("unshackle.commands.dl.dl.get_credentials", staticmethod(lambda service, profile: None))
    return instances


def search(data: dict, service: str) -> None:
    handlers.run_service_search({"no_proxy": True, **data}, service, "query")


def list_titles(data: dict, service: str) -> None:
    handlers.setup_list_service({"no_proxy": True, **data}, service, None, "title")


@pytest.mark.asyncio
async def test_list_titles_auth_can_acquire_a_free_session_lock(
    built: list[LocaleService], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    acquired = False

    def authenticate(service: LocaleService, *_: object) -> None:
        nonlocal acquired
        assert isinstance(service._input_bridge, handlers.NoUserBridge)
        service._input_bridge.ensure_active()
        with FileLock(tmp_path / "session.lock", timeout=0):
            acquired = True

    monkeypatch.setattr(LocaleService, "authenticate", authenticate)
    monkeypatch.setattr(handlers, "validate_service", lambda *args: "ALPHA")

    response = await handlers.list_titles_handler({"service": "ALPHA", "title_id": "title", "no_proxy": True})

    assert response.status == 200
    assert len(built) == 1 and acquired


@pytest.mark.parametrize("call", [search, list_titles])
def test_config_defaults_reach_only_their_own_service(built, call):
    call({}, "ALPHA")
    call({}, "BETA")
    call({}, "ALPHA")
    alpha, beta, alpha_again = built
    assert (alpha.default_language, alpha.default_country) == ("de", "DE")
    assert (beta.default_language, beta.default_country) == (None, None)
    assert (alpha_again.default_language, alpha_again.default_country) == ("de", "DE")


@pytest.mark.parametrize("call", [search, list_titles])
def test_request_values_override_without_changing_config(built, call):
    call({"language": "en-GB", "country": "GB"}, "ALPHA")
    call({}, "ALPHA")
    overridden, plain = built
    assert (overridden.default_language, overridden.default_country) == ("en-GB", "GB")
    assert (plain.default_language, plain.default_country) == ("de", "DE")
    assert SERVICES == {"ALPHA": {"default_language": "de", "default_country": "DE"}, "BETA": {}}


@pytest.mark.parametrize(
    "handler", [handlers.search_handler, handlers.list_titles_handler, handlers.list_tracks_handler]
)
@pytest.mark.parametrize(("key", "value"), [("language", "english"), ("country", "AUS"), ("country", 1)])
def test_handlers_refuse_an_invalid_value(built, handler, key, value):
    data = {"service": "ALPHA", "query": "q", "title_id": "t", key: value}
    with pytest.raises(APIError) as exc_info:
        asyncio.run(handler(data))
    assert exc_info.value.error_code == APIErrorCode.INVALID_PARAMETERS
    assert key in exc_info.value.message
    assert built == []


@pytest.mark.parametrize(("data", "message"), [({"language": "english"}, "language"), ({"country": "A1"}, "country")])
def test_download_refuses_an_invalid_value(data, message):
    assert message in (handlers.validate_download_parameters(data) or "")


def test_download_casts_language_and_country():
    from unshackle.commands.dl import dl

    params = handlers.cast_dl_params(dl.cli, {"language": "en-gb", "country": "gb"})
    assert (params["language"], params["country"]) == ("en-GB", "GB")


class _CapturedCtx(Exception):
    pass


def perform(monkeypatch, tmp_path: Path, service: str, params: dict) -> click.Context:
    import unshackle.commands.dl as dl_module
    from unshackle.core.api import download_manager

    class FakeDl:
        cli = dl_module.dl.cli

        def __init__(self, ctx: click.Context, **kwargs: object) -> None:
            raise _CapturedCtx(ctx)

    monkeypatch.setattr(dl_module, "dl", FakeDl)
    monkeypatch.setattr(handlers.config, "services", SERVICES)
    monkeypatch.setattr(handlers.Services, "get_path", staticmethod(lambda s: tmp_path))
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *a: None)
    with pytest.raises(_CapturedCtx) as exc:
        download_manager.perform_download("job-1", service, "t1", dict(params))
    return exc.value.args[0]


def test_download_job_gets_its_service_defaults_and_request_values(monkeypatch, tmp_path):
    alpha = perform(monkeypatch, tmp_path, "ALPHA", {})
    beta = perform(monkeypatch, tmp_path, "BETA", {})
    sent = perform(monkeypatch, tmp_path, "BETA", {"language": "en-GB", "country": "GB"})
    assert (alpha.obj.config["default_language"], alpha.obj.config["default_country"]) == ("de", "DE")
    assert "default_language" not in beta.obj.config and "default_country" not in beta.obj.config
    assert (beta.params["language"], beta.params["country"]) == (None, None)
    assert (sent.params["language"], sent.params["country"]) == ("en-GB", "GB")


def test_a_lent_device_refills_the_config_the_service_holds(built, monkeypatch):
    from unshackle.core.api.input_bridge import InputBridge

    services = {"ALPHA": {"default_language": "de", "default_country": "DE", "esn": "SERVER"}}
    monkeypatch.setattr(handlers.config, "services", services)
    server_device = object()
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *args: server_device)
    module = SimpleNamespace(cli=handlers.Services.load("ALPHA").cli, CLIENT_CONFIG=("esn",))
    monkeypatch.setattr(handlers.Services, "load", lambda service: module)

    data = {"cdm_type": "widevine", "cdm_relay": True, "service_config": {"esn": "CLIENT"}, "language": "en-GB"}
    service, _, _ = handlers.create_service_instance(
        "ALPHA", "t", data, None, [], None, client_device=True, input_bridge=InputBridge(), local_server_auth=False
    )
    assert service.config is service.ctx.obj.config
    assert (service.config["esn"], service.config["default_language"]) == ("CLIENT", "en-GB")

    assert service.ctx.obj.cdm.lend_server_device() is server_device
    assert service.config["esn"] == "SERVER"
    assert services == {"ALPHA": {"default_language": "de", "default_country": "DE", "esn": "SERVER"}}


@pytest.mark.parametrize("call", [search, list_titles])
def test_no_call_writes_its_locale_into_the_global_config(built, call):
    call({"language": "en-GB", "country": "GB"}, "ALPHA")
    call({"language": "fr", "country": "FR"}, "BETA")
    assert SERVICES == {"ALPHA": {"default_language": "de", "default_country": "DE"}, "BETA": {}}


def test_a_service_option_named_language_still_takes_the_flat_value(monkeypatch, tmp_path):
    received: list[tuple[Any, Any, Any]] = []

    @click.command()
    @click.argument("title")
    @click.option("--language", default=None)
    @click.option("--country", default=None)
    @click.pass_context
    def cli(ctx: click.Context, title: str, language: Any, country: Any) -> LocaleService:
        service = LocaleService(ctx)
        received.append((language, country, service.default_language))
        return service

    monkeypatch.setattr(handlers.config, "services", SERVICES)
    monkeypatch.setattr(handlers.Services, "get_path", staticmethod(lambda service: tmp_path))
    monkeypatch.setattr(handlers.Services, "load", lambda service: SimpleNamespace(cli=cli))
    monkeypatch.setattr(handlers, "resolve_handler_proxy", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *args: None)
    monkeypatch.setattr("unshackle.commands.dl.dl.get_cookie_jar", staticmethod(lambda service, profile: None))
    monkeypatch.setattr("unshackle.commands.dl.dl.get_credentials", staticmethod(lambda service, profile: None))

    list_titles({"language": "fr", "country": "FR"}, "ALPHA")
    list_titles({"language": "fr", "service_params": {"country": "BE"}}, "ALPHA")
    list_titles({"country": "EU"}, "ALPHA")
    assert received == [("fr", "FR", "fr"), (None, "BE", "fr"), (None, "EU", "de")]


def remote_key(**locale: str) -> tuple:
    return handlers.remote_pool_key({"service": "ALPHA", **locale}, "server", {}, None, "t", None)


def test_remote_sessions_pool_per_locale():
    assert remote_key(language="de", country="DE") != remote_key(language="fr", country="FR")
    assert remote_key(language="en-gb", country="gb") == remote_key(language="en-GB", country="GB")
    assert remote_key() != remote_key(language="de")


class _Sent(Exception):
    pass


def remote_service(parent_params: dict) -> Any:
    """A RemoteService whose next request raises _Sent with its body."""
    import logging

    import requests

    from unshackle.core.remote_service import RemoteService

    def post(path: str, data: dict) -> dict:
        raise _Sent(data)

    svc = object.__new__(RemoteService)
    svc.ctx = SimpleNamespace(parent=SimpleNamespace(params={"no_proxy": True, **parent_params}), obj=None)
    svc.service_tag = "ALPHA"
    svc.title_id = "t1"
    svc._server_accounts = {"global": True}
    svc._anonymous_search = True
    svc._server_cdm = True
    svc._service_params = {}
    svc._session = requests.Session()
    svc.log = logging.getLogger("test")
    svc.client = SimpleNamespace(post=post, server_url="https://server.example", tunnel=None)
    return svc


@pytest.mark.parametrize("request_name", ["search", "authenticate"])
@pytest.mark.parametrize(
    ("params", "expected"),
    [({"language": "de", "country": "DE"}, {"language": "de", "country": "DE"}), ({}, {})],
)
def test_remote_requests_forward_the_locale(request_name, params, expected):
    svc = remote_service(params)
    with pytest.raises(_Sent) as exc:
        if request_name == "search":
            next(svc.search())
        else:
            svc.authenticate()
    sent = exc.value.args[0]
    assert {k: sent[k] for k in ("language", "country") if k in sent} == expected


def test_relayed_services_carry_the_request_locale(monkeypatch):
    captured: dict = {}

    def fake_make(ctx: click.Context, *args: Any, **kwargs: Any) -> None:
        captured.update(ctx.parent.params)

    monkeypatch.setattr(handlers, "resolve_handler_proxy", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr("unshackle.core.remote_service.make_remote_service", fake_make)
    handlers.relay_service({"service": "ALPHA", "language": "en-gb", "country": "gb"}, "server", None, "t")
    assert (captured["language"], captured["country"]) == ("en-GB", "GB")


def test_session_create_refuses_an_invalid_locale():
    with pytest.raises(APIError) as exc_info:
        asyncio.run(handlers.session_create_handler({"service": "ALPHA", "title_id": "t", "country": "ZZ"}))
    assert exc_info.value.error_code == APIErrorCode.INVALID_PARAMETERS


def test_session_service_gets_the_request_locale(built):
    service, _, _ = handlers.create_service_instance(
        "ALPHA", "t", {"language": "fr", "country": "FR"}, None, [], None, local_server_auth=False
    )
    assert (service.default_language, service.default_country) == ("fr", "FR")


def enqueued(monkeypatch, data: dict, serve: Optional[dict] = None) -> dict:
    captured: dict = {}

    async def relay_target(data: dict, request: Any) -> tuple:
        return None, None, data

    async def enqueue_job(service: str, title_id: str, params: dict, *args: Any, **kwargs: Any) -> None:
        captured.update(params)

    monkeypatch.setattr(handlers.config, "services", SERVICES)
    monkeypatch.setattr(handlers.config, "serve", serve or {})
    monkeypatch.setattr(handlers, "relay_target", relay_target)
    monkeypatch.setattr(handlers, "validate_service", lambda tag, request=None: tag)
    monkeypatch.setattr(handlers.Services, "load", lambda service: SimpleNamespace())
    monkeypatch.setattr(handlers, "enqueue_job", enqueue_job)
    asyncio.run(handlers.download_handler({"service": "ALPHA", "title_id": "t1", **data}))
    return captured


@pytest.mark.parametrize("key", ["lang", "a_lang", "s_lang"])
def test_a_null_language_selection_does_not_block_default_language(monkeypatch, tmp_path, key):
    from unshackle.commands.dl import apply_default_language

    params = enqueued(monkeypatch, {key: None})
    assert key not in params["client_keys"]
    ctx = perform(monkeypatch, tmp_path, "ALPHA", params)
    apply_default_language(ctx, ctx.obj.config, {})
    assert ctx.params["lang"] == ["de"]


def test_serve_defaults_never_set_the_service_locale(monkeypatch):
    params = enqueued(monkeypatch, {}, serve={"language": "fr", "country": "FR", "downloads": 3})
    assert (params["language"], params["country"], params["downloads"]) == (None, None, 3)
    sent = enqueued(monkeypatch, {"language": "en-GB"}, serve={"language": "fr"})
    assert sent["language"] == "en-GB"


@pytest.mark.parametrize(
    ("block", "message"),
    [({"default_language": False}, "default_language"), ({"default_country": "ZZ"}, "default_country")],
)
def test_a_keys_service_config_locale_is_checked(monkeypatch, tmp_path, block, message):
    monkeypatch.setattr(handlers.config, "services", SERVICES)
    monkeypatch.setattr(handlers.Services, "get_path", staticmethod(lambda service: tmp_path))
    with pytest.raises(APIError) as exc_info:
        handlers.key_service_yaml("ALPHA", {"service_config": {"ALPHA": block}})
    assert message in exc_info.value.message


def test_a_keys_service_config_locale_is_normalized(monkeypatch, tmp_path):
    monkeypatch.setattr(handlers.config, "services", SERVICES)
    monkeypatch.setattr(handlers.Services, "get_path", staticmethod(lambda service: tmp_path))
    user = {"service_config": {"ALPHA": {"default_language": "fr-fr", "default_country": "fr"}}}
    merged = handlers.key_service_yaml("ALPHA", user)
    assert (merged["default_language"], merged["default_country"]) == ("fr-FR", "FR")
    assert user["service_config"]["ALPHA"] == {"default_language": "fr-fr", "default_country": "fr"}
