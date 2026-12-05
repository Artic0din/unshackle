import base64
import datetime as dt
import logging
import tracemalloc
import zlib
from types import SimpleNamespace

import pytest

from unshackle.core.api import handlers, sanitize
from unshackle.core.api.sanitize import MAX_CACHE_PAYLOAD_DEPTH, safe_cache_payload
from unshackle.core.cacher import Cacher
from unshackle.core.config import config
from unshackle.core.remote_service import RemoteService

pytestmark = pytest.mark.unit

TAG = "TESTSVC"


def b64z(text: str) -> str:
    return base64.b64encode(zlib.compress(text.encode())).decode("ascii")


@pytest.mark.parametrize("text", ['{"a": [1, "b", null]}', '"token"'])
def test_plain_json_is_safe(text) -> None:
    assert safe_cache_payload(text)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"py/object": "collections.OrderedDict"}',
        '{"py/type": "builtins.dict"}',
        '{"py/function": "builtins.print"}',
        '{"py/repr": "builtins/1"}',
        '{"py/reduce": [{"py/function": "builtins.print"}, {"py/tuple": ["x"]}]}',
        '{"py/object": "datetime.datetime", "__reduce__": [{"py/type": "collections.OrderedDict"}, []]}',
        '{"py/object": "datetime.datetime", "py/state": {}}',
        pytest.param("[" * 100000 + "]" * 100000, id="deep-nesting"),
        pytest.param("[" * 200 + "]" * 200, id="over-depth-limit"),
    ],
)
def test_unsafe_payload_is_refused(text) -> None:
    assert safe_cache_payload(text) is False


def nested(levels: int) -> object:
    """None inside ``levels`` lists, so the None sits at depth ``levels`` counting the root as 0."""
    node: object = None
    for _ in range(levels):
        node = [node]
    return node


def test_unsafe_payload_refuses_deep_tree_after_json_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    root = nested(MAX_CACHE_PAYLOAD_DEPTH + 1)
    monkeypatch.setattr(sanitize.json, "loads", lambda _: root)

    assert safe_cache_payload("[]") is False


def test_cache_payload_depth_counts_the_root_as_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    at_limit, over_limit = nested(MAX_CACHE_PAYLOAD_DEPTH), nested(MAX_CACHE_PAYLOAD_DEPTH + 1)

    monkeypatch.setattr(sanitize.json, "loads", lambda _: at_limit)
    assert safe_cache_payload("null") is True
    monkeypatch.setattr(sanitize.json, "loads", lambda _: over_limit)
    assert safe_cache_payload("null") is False


@pytest.mark.parametrize("broad", [[0] * 100_000, {str(i): 0 for i in range(100_000)}], ids=["list", "dict"])
def test_broad_payload_validation_memory_follows_depth_not_width(monkeypatch: pytest.MonkeyPatch, broad) -> None:
    monkeypatch.setattr(sanitize.json, "loads", lambda _: broad)
    tracemalloc.start()
    try:
        assert safe_cache_payload("[]") is True
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 100_000


def save_returned(cache_map: dict) -> None:
    RemoteService.save_returned_cache(SimpleNamespace(service_tag=TAG, log=logging.getLogger("test")), cache_map)


@pytest.mark.parametrize(
    "write", [lambda m: handlers.write_client_cache(m, TAG), save_returned], ids=["server", "client"]
)
def test_writer_skips_unsafe_entry(tmp_path, monkeypatch, write) -> None:
    monkeypatch.setattr(config.directories, "cache", tmp_path)
    write({"good": b64z('{"a": 1}'), "bad": b64z('{"py/function": "builtins.print"}')})
    assert (tmp_path / TAG / "good.json").exists()
    assert not (tmp_path / TAG / "bad.json").exists()


@pytest.mark.parametrize(
    "write", [lambda m: handlers.write_client_cache(m, TAG), save_returned], ids=["server", "client"]
)
def test_writer_preserves_previous_cache_if_publication_fails(tmp_path, monkeypatch, write) -> None:
    monkeypatch.setattr(config.directories, "cache", tmp_path)
    folder = tmp_path / TAG
    folder.mkdir()
    cache_file = folder / "good.json"
    cache_file.write_text('{"before": true}', encoding="utf-8")

    def fail_publication(self, target):
        assert target == cache_file
        assert cache_file.read_text(encoding="utf-8") == '{"before": true}'
        raise OSError("simulated publication failure")

    monkeypatch.setattr(type(cache_file), "replace", fail_publication)
    write({"good": b64z('{"after": true}')})

    assert cache_file.read_text(encoding="utf-8") == '{"before": true}'
    assert list(folder.iterdir()) == [cache_file]


@pytest.mark.parametrize(
    "expiration",
    [None, dt.datetime(2030, 1, 1, 12, 0, 0), dt.datetime(2030, 1, 1, 12, 0, 0, tzinfo=dt.UTC)],
    ids=["none", "naive", "aware"],
)
def test_real_cacher_file_round_trips(tmp_path, monkeypatch, expiration) -> None:
    monkeypatch.setattr(config.directories, "cache", tmp_path / "src")
    cache = Cacher(TAG, "tok")
    cache.set({"token": "abc", "n": [1, 2]}, expiration=expiration)
    text = cache.path.read_text(encoding="utf8")

    monkeypatch.setattr(config.directories, "cache", tmp_path / "dst")
    save_returned({"tok": b64z(text)})
    assert Cacher(TAG).get("tok").data == {"token": "abc", "n": [1, 2]}
