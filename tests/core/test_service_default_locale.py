"""Per-service default language and country: config validation, the Service attributes, and dl track selection."""

from __future__ import annotations

import logging
from typing import Any

import click
import pytest
from click.core import ParameterSource

from unshackle.commands.dl import apply_default_language, dl
from unshackle.commands.search import search
from unshackle.core import config as config_module
from unshackle.core.api.handlers import served_parent
from unshackle.core.config import Config, restore_bool_languages
from unshackle.core.dl_options import cast_dl_params
from unshackle.core.service import Service
from unshackle.core.utils.click_types import SERVICE_COUNTRY, SERVICE_LANGUAGE, ContextData

log = logging.getLogger("test_service_default_locale")


class LocaleService(Service):
    def get_titles(self) -> Any:
        return []

    def get_tracks(self, title: Any) -> Any:
        return None

    def get_chapters(self, title: Any) -> Any:
        return []


def make_service(service_config: dict, **parent_params: Any) -> LocaleService:
    obj = ContextData(config=service_config, cdm=None, proxy_providers=[], profile=None)
    parent = served_parent(obj, {"no_proxy": True}, {}, None)
    parent.params.update(parent_params)
    return LocaleService(click.Context(click.Command("LocaleService"), parent=parent, obj=parent.obj))


def test_config_normalizes_service_defaults():
    cfg = Config(services={"ALPHA": {"default_language": "en-gb", "default_country": "au"}, "BETA": {}})
    assert cfg.services["ALPHA"] == {"default_language": "en-GB", "default_country": "AU"}
    assert cfg.services["BETA"] == {}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("default_language", "english"),
        ("default_language", "und"),
        ("default_language", 7),
        ("default_country", "AUS"),
        ("default_country", "A1"),
        ("default_country", ["AU"]),
        ("default_country", "ZZ"),
        ("default_language", False),
        ("default_language", True),
    ],
)
def test_config_rejects_an_invalid_service_default(key, value):
    with pytest.raises(ValueError, match=f"services.ALPHA.{key}"):
        Config(services={"ALPHA": {key: value}})


@pytest.mark.parametrize("value", [False, True])
def test_a_yaml_boolean_language_is_refused_not_read_as_no_or_yes(value):
    with pytest.raises(ValueError, match="services.ALPHA.default_language"):
        Config(**restore_bool_languages({"services": {"ALPHA": {"default_language": value}}}))


def test_service_takes_its_config_defaults():
    service = make_service({"default_language": "de", "default_country": "DE"})
    assert (service.default_language, service.default_country) == ("de", "DE")


def test_service_without_defaults_resolves_to_none():
    service = make_service({})
    assert (service.default_language, service.default_country) == (None, None)
    assert service.config["default_language"] is None and service.config["default_country"] is None


def test_request_values_beat_config_defaults_in_the_config_the_service_holds():
    service = make_service({"default_language": "de", "default_country": "DE"}, language="en-GB", country="GB")
    assert (service.default_language, service.default_country) == ("en-GB", "GB")
    assert (service.config["default_language"], service.config["default_country"]) == ("en-GB", "GB")
    # a loader that refills ctx.obj.config, such as lend_server_device(), must reach the service
    assert service.config is service.ctx.obj.config


def test_title_cache_keeps_each_locale_apart(monkeypatch, tmp_path):
    monkeypatch.setattr(config_module.config.directories, "cache", tmp_path)
    monkeypatch.setattr(config_module.config, "title_cache_enabled", True)

    def titles(language: str, country: str) -> Any:
        service = make_service({}, language=language, country=country)
        service.get_titles = lambda: [f"{service.default_language}/{service.default_country}"]
        return service.get_titles_cached("title-1")

    assert titles("de", "DE") == ["de/DE"]
    assert titles("fr", "FR") == ["fr/FR"]
    assert titles("de", "DE") == ["de/DE"]


def test_title_cache_region_without_a_locale_is_the_proxy_region():
    service = make_service({})
    service.current_region = "au"
    assert service.title_cache_region == "au"
    service.default_language, service.default_country = "en-GB", "GB"
    assert service.title_cache_region == "r-au_l-en-GB_c-GB"
    lang_only = make_service({})
    lang_only.current_region, lang_only.default_language = "us", "fr"
    country_only = make_service({})
    country_only.current_region, country_only.default_country = "us", "FR"
    assert lang_only.title_cache_region is not None and country_only.title_cache_region is not None
    assert lang_only.title_cache_region.lower() != country_only.title_cache_region.lower()


def test_one_services_defaults_never_reach_another():
    alpha = make_service({"default_language": "de", "default_country": "DE"})
    beta = make_service({})
    assert (alpha.default_language, alpha.default_country) == ("de", "DE")
    assert (beta.default_language, beta.default_country) == (None, None)


@pytest.mark.parametrize("command", [dl.cli, search])
def test_cli_offers_language_and_country(command):
    by_name = {p.name: p for p in command.params}
    assert by_name["language"].type is SERVICE_LANGUAGE
    assert by_name["country"].type is SERVICE_COUNTRY


@pytest.mark.parametrize(("value", "expected"), [("en-gb", "en-GB"), ("de", "de"), ("en_GB", "en-GB")])
def test_language_type_normalizes(value, expected):
    assert SERVICE_LANGUAGE.convert(value, None, None) == expected


@pytest.mark.parametrize("value", ["english", "und", ""])
def test_language_type_refuses(value):
    with pytest.raises(click.BadParameter):
        SERVICE_LANGUAGE.convert(value, None, None)


@pytest.mark.parametrize("value", ["AUS", "1A", ""])
def test_country_type_refuses(value):
    with pytest.raises(click.BadParameter):
        SERVICE_COUNTRY.convert(value, None, None)


def dl_ctx(body: dict[str, Any]) -> click.Context:
    """A dl context built the way perform_download builds one: client-sent keys are COMMANDLINE."""
    ctx = click.Context(dl.cli)
    ctx.params = cast_dl_params(dl.cli, body)
    for name in ctx.params:
        ctx.set_parameter_source(name, ParameterSource.COMMANDLINE if name in body else ParameterSource.DEFAULT)
    return ctx


@pytest.mark.parametrize(
    ("body", "service_config", "service_dl", "expected"),
    [
        ({}, {"default_language": "de"}, {}, ["de"]),
        ({"language": "en-GB"}, {"default_language": "de"}, {}, ["en-GB"]),
        ({}, {}, {}, ["orig"]),
        ({"lang": ["ja"]}, {"default_language": "de"}, {}, ["ja"]),
        ({"a_lang": ["ja"]}, {"default_language": "de"}, {}, ["orig"]),
        ({"s_lang": ["ja"]}, {"default_language": "de"}, {}, ["orig"]),
        # services.<TAG>.dl.lang outranks default_language; apply_service_dl_overrides sets it
        ({}, {"default_language": "de"}, {"lang": "fr"}, ["orig"]),
        ({"language": "en-GB"}, {"default_language": "de"}, {"lang": "fr"}, ["en-GB"]),
    ],
)
def test_default_language_picks_tracks_only_when_nothing_else_chose(body, service_config, service_dl, expected):
    ctx = dl_ctx(body)
    apply_default_language(ctx, service_config, service_dl)
    assert ctx.params["lang"] == expected
