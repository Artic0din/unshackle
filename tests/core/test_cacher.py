import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from stat import S_IMODE
from threading import Event
from typing import IO, Any

import jsonpickle
import jwt
import pytest

from unshackle.core import cacher
from unshackle.core.cacher import Cacher

CLOSE = timedelta(seconds=5)


def set_zone(monkeypatch: pytest.MonkeyPatch, zone: str) -> None:
    monkeypatch.setenv("TZ", zone)
    time.tzset()


@pytest.fixture
def zone(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """Let a test change the process time zone, and put it back afterwards."""
    if not hasattr(time, "tzset"):
        pytest.skip("needs time.tzset")
    yield lambda name: set_zone(monkeypatch, name)
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cacher:
    monkeypatch.setattr(cacher.config.directories, "cache", tmp_path)
    return Cacher("TAG")


def test_seconds_until_expiration_ignore_the_1970_utc_offset(zone) -> None:  # type: ignore[no-untyped-def]
    zone("Asia/Kathmandu")
    if time.localtime(0).tm_gmtoff == time.localtime().tm_gmtoff:
        pytest.skip("zone data missing: the 1970 offset equals the current one")
    assert abs(Cacher.resolve_datetime(283) - (datetime.now() + timedelta(seconds=283))) < CLOSE


@pytest.mark.parametrize("value", [283, 283.5, "283"])
def test_small_number_is_seconds_until_expiration(value: object) -> None:
    assert abs(Cacher.resolve_datetime(value) - (datetime.now() + timedelta(seconds=283))) < CLOSE  # type: ignore[arg-type]


@pytest.mark.parametrize("offset", [-3600, 3600])
def test_unix_timestamp_is_absolute_also_when_it_is_in_the_past(offset: int) -> None:
    stamp = int(time.time()) + offset
    assert Cacher.resolve_datetime(stamp) == datetime.fromtimestamp(stamp)
    assert Cacher.resolve_datetime(stamp * 1000) == datetime.fromtimestamp(stamp)


def test_iso_string_with_utc_offset_becomes_naive_local_time() -> None:
    moment = datetime.now(UTC).replace(microsecond=0) + timedelta(hours=1)
    expected = datetime.fromtimestamp(moment.timestamp())
    assert Cacher.resolve_datetime(moment.isoformat()) == expected
    assert Cacher.resolve_datetime(moment.strftime("%Y-%m-%dT%H:%M:%SZ")) == expected
    assert Cacher.resolve_datetime(moment) == expected


@pytest.mark.parametrize("value", [float("inf"), 10**17, "not a time"])
def test_unusable_value_raises_value_error(value: object) -> None:
    with pytest.raises(ValueError):
        Cacher.resolve_datetime(value)  # type: ignore[arg-type]


def test_zero_seconds_expires_now(cache: Cacher) -> None:
    entry = cache.get("key")
    entry.set({"a": 1}, expiration=0)
    assert entry.expired


def test_expired_jwt_is_stored_as_expired(cache: Cacher) -> None:
    entry = cache.get("key")
    entry.set(jwt.encode({"exp": int(time.time()) - 60}, "k" * 32, algorithm="HS256"))
    assert entry.expired


def test_jwt_without_exp_is_stored_with_no_expiration(cache: Cacher) -> None:
    token = jwt.encode({"sub": "user"}, "k" * 32, algorithm="HS256")
    cache.get("key").set(token)
    stored = cache.get("key")
    assert stored.data == token
    assert stored.expiration is None


def test_expiration_survives_a_change_of_time_zone(cache: Cacher, zone) -> None:  # type: ignore[no-untyped-def]
    zone("UTC")
    cache.get("key").set({"a": 1}, expiration=300)
    zone("America/Denver")
    entry = cache.get("key")
    assert entry.data == {"a": 1}
    assert abs(entry.expiration - (datetime.now() + timedelta(seconds=300))) < CLOSE


def test_entry_without_expires_at_reads_its_local_expiration(cache: Cacher) -> None:
    entry = cache.get("key")
    entry.set({"a": 1}, expiration=300)
    payload = jsonpickle.loads(entry.path.read_text(encoding="utf8"))
    del payload["expires_at"], payload["crc32"]
    payload["crc32"] = cacher.zlib.crc32(jsonpickle.dumps(payload).encode("utf8"))
    entry.path.write_text(jsonpickle.dumps(payload), encoding="utf8")

    legacy = cache.get("key")
    assert not legacy.expired
    assert abs(legacy.expiration - (datetime.now() + timedelta(seconds=300))) < CLOSE


def test_concurrent_writes_leave_a_readable_cache(cache: Cacher, monkeypatch: pytest.MonkeyPatch) -> None:
    old, first, second = {"value": "old"}, {"value": "first"}, {"value": "second"}
    cache.get("key").set(old)
    real_fdopen = os.fdopen
    calls = 0
    first_half_written = Event()
    resume = Event()

    class PausingHandle:
        def __init__(self, handle: IO[bytes]) -> None:
            self.handle = handle

        def __enter__(self) -> "PausingHandle":
            self.handle.__enter__()
            return self

        def __exit__(self, *args: Any) -> None:
            self.handle.__exit__(*args)

        def write(self, content: bytes) -> int:
            half = len(content) // 2
            written = self.handle.write(content[:half])
            self.handle.flush()
            first_half_written.set()
            assert resume.wait(timeout=5)
            return written + self.handle.write(content[half:])

        def __getattr__(self, name: str) -> Any:
            return getattr(self.handle, name)

    def hooked_fdopen(descriptor: int, *args: Any, **kwargs: Any) -> IO[bytes] | PausingHandle:
        nonlocal calls
        calls += 1
        handle = real_fdopen(descriptor, *args, **kwargs)
        return PausingHandle(handle) if calls == 1 else handle

    # The cache writer opens its temporary file with os.fdopen, so that is where a write can be paused.
    monkeypatch.setattr(os, "fdopen", hooked_fdopen)
    with ThreadPoolExecutor(max_workers=1) as executor:
        paused_writer = executor.submit(cache.get("key").set, first)
        try:
            if not first_half_written.wait(timeout=5):
                paused_writer.result(timeout=0)  # a writer that failed before writing raises its own error here
                pytest.fail("the pausing write hook was never reached")
            assert cache.get("key").data == old
            cache.get("key").set(second)
            assert cache.get("key").data == second
        finally:
            resume.set()
        paused_writer.result(timeout=5)

    assert cache.get("key").data == first
    assert calls == 2


def test_replacing_a_private_cache_keeps_it_private(tmp_path: Path) -> None:
    target = tmp_path / "session.json"
    target.write_bytes(b"old")
    target.chmod(0o600)
    previous = os.umask(0o022)
    try:
        cacher.write_cache_file(target, b"new")
    finally:
        os.umask(previous)

    assert target.read_bytes() == b"new"
    assert S_IMODE(target.stat().st_mode) == 0o600


def test_a_cache_name_at_the_filesystem_limit_still_writes(tmp_path: Path) -> None:
    target = tmp_path / ("k" * 255)

    cacher.write_cache_file(target, b"data")

    assert target.read_bytes() == b"data"
