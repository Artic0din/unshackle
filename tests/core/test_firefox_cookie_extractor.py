"""Firefox extraction reads only ordinary sessions, sees writes still in the WAL, and reads LSNG LocalStorage.

Every database here is a real SQLite file laid out the way Firefox writes it.
"""

import logging
import os
import shutil
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.request import Request as UrllibRequest

import pytest
import requests

from unshackle.core.service import Service
from unshackle.core.session import RnetSession
from unshackle.core.utils import firefox_cookie_extractor as ff

COOKIES = (
    "CREATE TABLE moz_cookies (id INTEGER PRIMARY KEY, originAttributes TEXT DEFAULT '', name TEXT, value TEXT,"
    " host TEXT, path TEXT, expiry INTEGER, isSecure INTEGER, isHttpOnly INTEGER)"
)
COOKIE_ROW = (
    "INSERT INTO moz_cookies (originAttributes, name, value, host, path, expiry, isSecure, isHttpOnly)"
    " VALUES (?, ?, ?, ?, '/', 2000000000, 1, 1)"
)
WEBAPPS = "CREATE TABLE webappsstore2 (originAttributes TEXT, originKey TEXT, scope TEXT, key TEXT, value TEXT)"
WEBAPPS_ROW = "INSERT INTO webappsstore2 (originAttributes, originKey, key, value) VALUES (?, ?, ?, ?)"
LSNG = (
    "CREATE TABLE data (key TEXT PRIMARY KEY, utf16_length INTEGER NOT NULL, conversion_type INTEGER NOT NULL,"
    " compression_type INTEGER NOT NULL, last_access_time INTEGER NOT NULL DEFAULT 0, value BLOB NOT NULL)"
)
LSNG_ROW = "INSERT INTO data (key, utf16_length, conversion_type, compression_type, value) VALUES (?, 0, ?, ?, ?)"

UTF8, RAW_UTF16 = 1, 0
PLAIN, SNAPPY = 0, 1
# Raw Snappy: length 13, literal "abc", a 9-byte copy at offset 3 that overlaps itself, literal "X".
SNAPPY_ABC = b"\x0d\x08abc\x15\x03\x00X"


def _write(db: Path, schema: str, insert: str, rows: list[tuple]) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(schema)
        conn.executemany(insert, rows)
        conn.commit()


@contextmanager
def _live_wal(db: Path, schema: str, insert: str, rows: list[tuple]) -> Iterator[sqlite3.Connection]:
    """Hold a writer open with checkpoints off, as a running Firefox does, so the rows live only in the WAL."""
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute(schema)
        conn.executemany(insert, rows)
        conn.commit()
        assert db.with_name(db.name + "-wal").stat().st_size > 0
        assert db.with_name(db.name + "-shm").exists()
        yield conn


def _main_file_rows(db: Path, table: str, tmp: Path) -> list[tuple]:
    """Rows a reader sees from the main file alone, without the sidecars."""
    copy = tmp / f"main-only-{db.name}"
    shutil.copyfile(db, copy)
    try:
        with closing(sqlite3.connect(copy)) as conn:
            return conn.execute(f"SELECT * FROM {table}").fetchall()
    except sqlite3.OperationalError:
        return []


def _on_copy(monkeypatch: pytest.MonkeyPatch, of: Path, hook: Callable[[], None]) -> list[Path]:
    """Record each file the snapshot copies, and run hook right after each copy of `of`, as a Firefox write would."""
    copied: list[Path] = []
    copyfile = shutil.copyfile

    def copy(src, dst):
        copyfile(src, dst)
        copied.append(Path(src))
        if Path(src) == of:
            hook()

    monkeypatch.setattr(ff.shutil, "copyfile", copy)
    return copied


def _jar(jar) -> dict[tuple[str, str], str]:
    return {(c.domain, c.name): c.value for c in jar}


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "firefox"
    path = root / "Profiles" / "abc.default-release"
    path.mkdir(parents=True)
    monkeypatch.setattr(ff, "get_firefox_root", lambda: root)
    return path


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    path = tmp_path / "scratch"
    path.mkdir()
    return path


def test_container_and_partitioned_cookies_are_excluded(profile: Path) -> None:
    _write(
        profile / "cookies.sqlite",
        COOKIES,
        COOKIE_ROW,
        [
            ("", "sid", "ordinary", ".example.com"),
            (None, "legacy", "null-attributes", "www.example.com"),
            ("^userContextId=1", "sid", "container", ".example.com"),
            ("^partitionKey=%28https%2Cother.org%29", "chips", "partitioned", "www.example.com"),
            ("^userContextId=2&partitionKey=%28https%2Cother.org%29", "both", "container", ".example.com"),
            ("", "sid", "other-site", ".notexample.com"),
        ],
    )

    jar = ff.get_firefox_cookies({"hosts": ["example.com"]})

    assert jar is not None
    assert _jar(jar) == {(".example.com", "sid"): "ordinary", ("www.example.com", "legacy"): "null-attributes"}


def test_cookie_table_without_origin_attributes_is_read(profile: Path) -> None:
    _write(
        profile / "cookies.sqlite",
        "CREATE TABLE moz_cookies (id INTEGER PRIMARY KEY, name TEXT, value TEXT, host TEXT, path TEXT,"
        " expiry INTEGER, isSecure INTEGER, isHttpOnly INTEGER)",
        "INSERT INTO moz_cookies (name, value, host, path, expiry, isSecure, isHttpOnly)"
        " VALUES (?, ?, ?, '/', 2000000000, 0, 0)",
        [("sid", "old-schema", ".example.com")],
    )

    jar = ff.get_firefox_cookies({"hosts": ["example.com"]})

    assert jar is not None
    assert _jar(jar) == {(".example.com", "sid"): "old-schema"}


def test_snapshot_copies_wal_and_shm_owner_only(tmp_path: Path, scratch: Path) -> None:
    source = tmp_path / "live" / "cookies.sqlite"
    snapshot = scratch / "cookies.sqlite"

    with _live_wal(source, COOKIES, COOKIE_ROW, [("", "sid", "in-wal", ".example.com")]):
        ff._snapshot_sqlite(source, snapshot)

    copies = [snapshot, scratch / "cookies.sqlite-wal", scratch / "cookies.sqlite-shm"]
    assert [stat.S_IMODE(path.stat().st_mode) for path in copies] == [0o600, 0o600, 0o600]
    with closing(sqlite3.connect(snapshot)) as conn:
        assert conn.execute("SELECT value FROM moz_cookies").fetchall() == [("in-wal",)]


def test_snapshot_without_sidecars_copies_the_main_file(tmp_path: Path, scratch: Path) -> None:
    source = tmp_path / "cookies.sqlite"
    _write(source, COOKIES, COOKIE_ROW, [("", "sid", "flushed", ".example.com")])

    ff._snapshot_sqlite(source, scratch / "cookies.sqlite")

    assert sorted(p.name for p in scratch.iterdir()) == ["cookies.sqlite"]
    assert stat.S_IMODE((scratch / "cookies.sqlite").stat().st_mode) == 0o600


def test_snapshot_of_a_closed_wal_database_is_owner_only(tmp_path: Path, scratch: Path) -> None:
    # Firefox closed: the main file is in WAL mode but its sidecars are gone.
    source = tmp_path / "live" / "cookies.sqlite"
    with _live_wal(source, COOKIES, COOKIE_ROW, [("", "sid", "flushed", ".example.com")]):
        pass
    assert sorted(p.name for p in source.parent.iterdir()) == ["cookies.sqlite"]

    ff._snapshot_sqlite(source, scratch / "cookies.sqlite")

    assert {stat.S_IMODE(path.stat().st_mode) for path in scratch.iterdir()} == {0o600}
    with closing(sqlite3.connect(scratch / "cookies.sqlite")) as conn:
        assert conn.execute("SELECT value FROM moz_cookies").fetchall() == [("flushed",)]


def test_snapshot_split_by_a_checkpoint_is_taken_again(
    tmp_path: Path, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "live" / "cookies.sqlite"
    with _live_wal(source, COOKIES, COOKIE_ROW, [("", "sid", "old", ".example.com")]) as firefox:
        firefox.execute("CREATE TABLE other (x)")
        firefox.commit()
        firefox.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        firefox.execute("UPDATE moz_cookies SET value = 'new'")
        firefox.commit()

        def checkpoint_and_restart_the_wal() -> None:
            if copied.count(source) == 1:
                # 'new' moves into the main file and a later write, to another page, restarts the WAL at the same
                # size. Paired with the main file copied before this, the WAL would read as 'old' plus 'later'.
                firefox.execute("PRAGMA wal_checkpoint(RESTART)")
                firefox.execute("INSERT INTO other VALUES ('later')")
                firefox.commit()

        copied = _on_copy(monkeypatch, source, checkpoint_and_restart_the_wal)
        ff._snapshot_sqlite(source, scratch / "cookies.sqlite")

    assert copied.count(source) == 2
    with closing(sqlite3.connect(scratch / "cookies.sqlite")) as conn:
        assert conn.execute("SELECT value FROM moz_cookies").fetchall() == [("new",)]
        assert conn.execute("SELECT x FROM other").fetchall() == [("later",)]


def test_snapshot_sqlite_cannot_read_is_taken_again(
    tmp_path: Path, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "cookies.sqlite"
    snapshot = scratch / "cookies.sqlite"
    _write(source, COOKIES, COOKIE_ROW, [("", "sid", "flushed", ".example.com")])

    def tear_the_first_copy() -> None:
        if copied.count(source) == 1:
            # A torn read that left the file sizes and times as they were.
            snapshot.write_bytes(b"not a database")

    copied = _on_copy(monkeypatch, source, tear_the_first_copy)
    ff._snapshot_sqlite(source, snapshot)

    assert copied.count(source) == 2
    with closing(sqlite3.connect(snapshot)) as conn:
        assert conn.execute("SELECT value FROM moz_cookies").fetchall() == [("flushed",)]


def test_snapshot_retry_drops_sidecars_of_the_earlier_copy(
    tmp_path: Path, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "live" / "cookies.sqlite"
    with _live_wal(source, COOKIES, COOKIE_ROW, [("", "sid", "in-wal", ".example.com")]) as firefox:

        def leave_wal_mode() -> None:
            if copied.count(source) == 1:
                # The WAL is folded in and deleted, then a write goes straight to the main file.
                firefox.execute("PRAGMA journal_mode=DELETE")
                firefox.execute("UPDATE moz_cookies SET value = 'main-only'")
                firefox.commit()

        copied = _on_copy(monkeypatch, source.with_name("cookies.sqlite-shm"), leave_wal_mode)
        ff._snapshot_sqlite(source, scratch / "cookies.sqlite")

    assert copied.count(source) == 2
    assert sorted(p.name for p in scratch.iterdir()) == ["cookies.sqlite"]
    with closing(sqlite3.connect(scratch / "cookies.sqlite")) as conn:
        assert conn.execute("SELECT value FROM moz_cookies").fetchall() == [("main-only",)]


def test_snapshot_gives_up_on_a_database_that_keeps_changing(
    tmp_path: Path, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "live" / "cookies.sqlite"
    with _live_wal(source, COOKIES, COOKIE_ROW, [("", "sid", "v0", ".example.com")]) as firefox:

        def write() -> None:
            firefox.execute("UPDATE moz_cookies SET value = ?", (f"v{len(copied)}",))
            firefox.commit()

        copied = _on_copy(monkeypatch, source, write)
        with pytest.raises(sqlite3.DatabaseError):
            ff._snapshot_sqlite(source, scratch / "cookies.sqlite")

    assert copied.count(source) == ff.SNAPSHOT_ATTEMPTS
    assert list(scratch.iterdir()) == []


def test_snapshot_failing_mid_copy_leaves_no_files(
    tmp_path: Path, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "live" / "cookies.sqlite"
    with _live_wal(source, COOKIES, COOKIE_ROW, [("", "sid", "in-wal", ".example.com")]):

        def fail() -> None:
            raise PermissionError("copy failed partway")

        _on_copy(monkeypatch, source, fail)
        with pytest.raises(PermissionError):
            ff._snapshot_sqlite(source, scratch / "cookies.sqlite")

    assert list(scratch.iterdir()) == []


def test_cookies_still_in_the_wal_are_read(profile: Path, scratch: Path) -> None:
    db = profile / "cookies.sqlite"
    with _live_wal(db, COOKIES, COOKIE_ROW, [("", "sid", "in-wal", ".example.com")]):
        assert _main_file_rows(db, "moz_cookies", scratch) == []

        jar = ff.get_firefox_cookies({"hosts": ["example.com"]})

    assert jar is not None
    assert _jar(jar) == {(".example.com", "sid"): "in-wal"}


def test_legacy_local_storage_still_in_the_wal_is_read(profile: Path, scratch: Path) -> None:
    db = profile / "webappsstore.sqlite"
    with _live_wal(db, WEBAPPS, WEBAPPS_ROW, [("", "moc.elpmaxe.www.:https:443", "token", "in-wal")]):
        assert _main_file_rows(db, "webappsstore2", scratch) == []

        assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
            "https://www.example.com": {"token": "in-wal"}
        }


def test_lsng_local_storage_still_in_the_wal_is_read(profile: Path, scratch: Path) -> None:
    db = profile / "storage" / "default" / "https+++www.example.com" / "ls" / "data.sqlite"
    with _live_wal(db, LSNG, LSNG_ROW, [("token", UTF8, PLAIN, b"in-wal")]):
        assert _main_file_rows(db, "data", scratch) == []

        assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
            "https://www.example.com": {"token": "in-wal"}
        }


def test_legacy_local_storage_skips_container_and_partitioned_origins(profile: Path, scratch: Path) -> None:
    _write(
        profile / "webappsstore.sqlite",
        WEBAPPS,
        WEBAPPS_ROW,
        [
            ("", "moc.elpmaxe.www.:https:443", "token", "ordinary"),
            (None, "moc.elpmaxe.:https:443", "refresh", "null-attributes"),
            ("^userContextId=1", "moc.elpmaxe.www.:https:443", "token", "container"),
            ("^partitionKey=%28https%2Cother.org%29", "moc.elpmaxe.www.:https:443", "chips", "partitioned"),
            ("", "moc.elpmaxeton.:https:443", "other", "other-site"),
        ],
    )

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
        "https://www.example.com": {"token": "ordinary"},
        "https://example.com": {"refresh": "null-attributes"},
    }


def _lsng(profile: Path, origin: str, rows: list[tuple]) -> None:
    _write(profile / "storage" / "default" / origin / "ls" / "data.sqlite", LSNG, LSNG_ROW, rows)


def test_lsng_values_decode_as_firefox_stores_them(profile: Path, scratch: Path) -> None:
    _lsng(
        profile,
        "https+++www.example.com",
        [
            ("utf8", UTF8, PLAIN, "héllo".encode()),
            ("snappy", UTF8, SNAPPY, SNAPPY_ABC),
            ("utf16", RAW_UTF16, PLAIN, "wide".encode("utf-16-le")),
            ("lone-surrogate", RAW_UTF16, PLAIN, "a\ud800".encode("utf-16-le", "surrogatepass")),
            ("corrupt-snappy", UTF8, SNAPPY, b"\x05\x00"),
            ("bad-utf8", UTF8, PLAIN, b"\xff"),
            ("unknown-compression", UTF8, 7, b"x"),
        ],
    )

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
        "https://www.example.com": {
            "utf8": "héllo",
            "snappy": "abcabcabcabcX",
            "utf16": "wide",
            "lone-surrogate": "a\ud800",
        }
    }


def test_lsng_empty_value_stored_as_text_keeps_every_token(profile: Path, scratch: Path) -> None:
    # Firefox binds an empty value as TEXT, since an empty BLOB would become NULL (dom/localstorage/ActorsParent.cpp).
    _lsng(profile, "https+++a.example.com", [("token", UTF8, PLAIN, b"a-token"), ("region", UTF8, PLAIN, "")])
    _lsng(profile, "https+++b.example.com", [("other", UTF8, PLAIN, b"b-token")])

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
        "https://a.example.com": {"token": "a-token", "region": ""},
        "https://b.example.com": {"other": "b-token"},
    }


def test_lsng_reads_only_ordinary_matching_origins(profile: Path, scratch: Path) -> None:
    _lsng(profile, "https+++www.example.com", [("token", UTF8, PLAIN, b"ordinary")])
    _lsng(profile, "https+++example.com+8443", [("port", UTF8, PLAIN, b"with-port")])
    _lsng(profile, "https+++www.example.com^userContextId=1", [("token", UTF8, PLAIN, b"container")])
    _lsng(profile, "https+++www.example.com^partitionKey=%28https%2Cother.org%29", [("chips", UTF8, PLAIN, b"p")])
    _lsng(profile, "https+++notexample.com", [("other", UTF8, PLAIN, b"other-site")])
    _lsng(profile, "moz-extension+++0b6c1a4e-example.com", [("extension", UTF8, PLAIN, b"extension")])

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
        "https://www.example.com": {"token": "ordinary"},
        "https://example.com:8443": {"port": "with-port"},
    }


def test_lsng_wins_over_legacy_and_both_are_read(profile: Path, scratch: Path) -> None:
    _write(
        profile / "webappsstore.sqlite",
        WEBAPPS,
        WEBAPPS_ROW,
        [("", "moc.elpmaxe.www.:https:443", "token", "stale"), ("", "moc.elpmaxe.www.:https:443", "legacy", "kept")],
    )
    _lsng(profile, "https+++www.example.com", [("token", UTF8, PLAIN, b"current")])

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
        "https://www.example.com": {"token": "current", "legacy": "kept"}
    }


def test_unreadable_lsng_store_leaves_the_others(profile: Path, scratch: Path) -> None:
    _lsng(profile, "https+++a.example.com", [("token", UTF8, PLAIN, b"ok")])
    broken = profile / "storage" / "default" / "https+++b.example.com" / "ls" / "data.sqlite"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"not a database")

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {"https://a.example.com": {"token": "ok"}}


def test_local_storage_joins_the_cookie_jar(profile: Path) -> None:
    _write(profile / "cookies.sqlite", COOKIES, COOKIE_ROW, [("", "sid", "cookie", ".example.com")])
    _lsng(profile, "https+++www.example.com", [("token", UTF8, SNAPPY, SNAPPY_ABC)])
    _lsng(profile, "https+++www.example.com^userContextId=1", [("container", UTF8, PLAIN, b"x")])

    jar = ff.get_firefox_cookies({"hosts": ["example.com"], "local_storage": True})

    assert jar is not None
    assert _jar(jar) == {(".example.com", "sid"): "cookie", (".localstorage", "token"): "abcabcabcabcX"}
    assert jar.local_storage == {"https://www.example.com": {"token": "abcabcabcabcX"}}


def _legacy(profile: Path, rows: list[tuple[str, str, str]]) -> None:
    _write(profile / "webappsstore.sqlite", WEBAPPS, WEBAPPS_ROW, [("", *row) for row in rows])


# The same key on two origins, written to the store each test names. Neither origin's host is example.com exactly.
TWO_ORIGINS = pytest.mark.parametrize(
    "store",
    [
        pytest.param(
            lambda profile: (
                _lsng(profile, "https+++www.example.com", [("token", UTF8, PLAIN, b"www")]),
                _lsng(profile, "https+++api.example.com", [("token", UTF8, PLAIN, b"api")]),
            ),
            id="lsng",
        ),
        pytest.param(
            lambda profile: _legacy(
                profile,
                [("moc.elpmaxe.www.:https:443", "token", "www"), ("moc.elpmaxe.ipa.:https:443", "token", "api")],
            ),
            id="legacy",
        ),
    ],
)


@TWO_ORIGINS
def test_a_key_two_origins_hold_keeps_each_origins_value(
    profile: Path, scratch: Path, store: Callable[[Path], None]
) -> None:
    store(profile)

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
        "https://www.example.com": {"token": "www"},
        "https://api.example.com": {"token": "api"},
    }


@pytest.mark.parametrize(
    ("hosts", "origin", "value"),
    [
        pytest.param(["example.com"], "https://api.example.com", "api", id="no-exact-host-first-origin"),
        pytest.param(["example.com", "www.example.com"], "https://www.example.com", "www", id="exact-host"),
        pytest.param(
            ["api.example.com", "www.example.com"], "https://api.example.com", "api", id="first-configured-exact-host"
        ),
    ],
)
@TWO_ORIGINS
def test_the_local_storage_cookie_takes_the_preferred_origin_and_names_it(
    profile: Path, store: Callable[[Path], None], hosts: list[str], origin: str, value: str
) -> None:
    _write(profile / "cookies.sqlite", COOKIES, COOKIE_ROW, [("", "sid", "cookie", ".example.com")])
    store(profile)

    jar = ff.get_firefox_cookies({"hosts": hosts, "local_storage": True})

    assert jar is not None
    assert jar.local_storage == {
        "https://www.example.com": {"token": "www"},
        "https://api.example.com": {"token": "api"},
    }
    [cookie] = [c for c in jar if c.domain == ff.LOCAL_STORAGE_DOMAIN]
    assert (cookie.name, cookie.value, cookie.get_nonstandard_attr("origin")) == ("token", value, origin)


def test_local_storage_of_another_scheme_or_port_is_its_own_origin(profile: Path, scratch: Path) -> None:
    _write(profile / "cookies.sqlite", COOKIES, COOKIE_ROW, [])
    _legacy(
        profile,
        [
            ("moc.elpmaxe.:http:80", "token", "http"),
            ("moc.elpmaxe.:https:443", "token", "https"),
            ("moc.elpmaxe.:https:8443", "token", "port"),
        ],
    )
    _lsng(profile, "https+++example.com", [("token", UTF8, PLAIN, b"https-lsng")])

    assert ff.get_local_storage_data(profile, ["example.com"], scratch) == {
        "http://example.com": {"token": "http"},
        "https://example.com": {"token": "https-lsng"},
        "https://example.com:8443": {"token": "port"},
    }
    jar = ff.get_firefox_cookies({"hosts": ["example.com"], "local_storage": True})
    assert jar is not None
    assert [(c.value, c.get_nonstandard_attr("origin")) for c in jar] == [("https-lsng", "https://example.com")]


@pytest.mark.parametrize(
    ("compressed", "expected"),
    [
        pytest.param(SNAPPY_ABC, b"abcabcabcabcX", id="overlapping-1-byte-offset-copy"),
        pytest.param(b"\x08\x0cabcd\x0e\x04\x00", b"abcdabcd", id="2-byte-offset-copy"),
        pytest.param(b"\x08\x0cabcd\x0f\x04\x00\x00\x00", b"abcdabcd", id="4-byte-offset-copy"),
        pytest.param(b"\xc8\x01\xf0\xc7" + bytes(range(200)), bytes(range(200)), id="2-byte-length-long-literal"),
        pytest.param(b"\x00", b"", id="empty"),
    ],
)
def test_snappy_decompress(compressed: bytes, expected: bytes) -> None:
    assert ff._snappy_decompress(compressed) == expected


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(b"", id="no-length"),
        pytest.param(b"\x80\x80\x80\x80\x80\x01", id="length-over-32-bits"),
        pytest.param(b"\x03\x15\x03", id="copy-before-any-output"),
        pytest.param(b"\x08\x0cabcd\x0e\x00\x00", id="zero-offset"),
        pytest.param(b"\x08\x0cabcd\x0e\x05\x00", id="offset-past-the-start"),
        pytest.param(b"\x05\x10ab", id="literal-past-the-input"),
        pytest.param(b"\x05\xf0", id="literal-length-past-the-input"),
        pytest.param(b"\x08\x0cabcd\x0e\x04", id="copy-offset-past-the-input"),
        pytest.param(b"\x05\x00a", id="shorter-than-declared"),
        pytest.param(b"\x02\x08abc", id="longer-than-declared"),
    ],
)
def test_snappy_decompress_rejects_corrupt_input(corrupt: bytes) -> None:
    with pytest.raises(ValueError):
        ff._snappy_decompress(corrupt)


def test_sqlite_readonly_uri_handles_posix_drive_and_unc_paths() -> None:
    assert (
        ff._sqlite_readonly_uri(PurePosixPath("/tmp/a b/cookies.sqlite")) == "file:///tmp/a%20b/cookies.sqlite?mode=ro"
    )
    assert (
        ff._sqlite_readonly_uri(PureWindowsPath(r"C:\Temp\cookies.sqlite")) == "file:///C:/Temp/cookies.sqlite?mode=ro"
    )
    assert (
        ff._sqlite_readonly_uri(PureWindowsPath(r"\\server\share\temp\cookies.sqlite"))
        == "file:////server/share/temp/cookies.sqlite?mode=ro"
    )


def test_file_state_detects_same_size_and_mtime_header_rewrite(tmp_path: Path) -> None:
    wal = tmp_path / "cookies.sqlite-wal"
    wal.write_bytes(b"\x37\x7f\x06\x82" + b"\x00" * 96)
    st = wal.stat()
    before = ff._file_state(wal)

    wal.write_bytes(b"\x37\x7f\x06\x82" + b"\x01" * 96)
    os.utime(wal, ns=(st.st_atime_ns, st.st_mtime_ns))

    assert ff._file_state(wal) != before


def test_snapshot_exhaustion_logs_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    src = tmp_path / "cookies.sqlite"
    src.write_bytes(b"not a sqlite db")
    dest = tmp_path / "copy.sqlite"
    monkeypatch.setattr(ff, "SNAPSHOT_RETRY_DELAY", 0.0)

    with caplog.at_level(logging.WARNING, logger=ff.__name__), pytest.raises(sqlite3.DatabaseError):
        ff._snapshot_sqlite(src, dest)

    assert any("cookies.sqlite" in r.getMessage() and "snapshot attempts" in r.getMessage() for r in caplog.records)


def test_local_storage_cookie_is_readable_but_never_sent_on_http_requests(profile: Path) -> None:
    _write(profile / "cookies.sqlite", COOKIES, COOKIE_ROW, [("", "sid", "cookie", ".example.com")])
    _lsng(profile, "https+++www.example.com", [("token", UTF8, PLAIN, b"ls-secret")])

    jar = ff.get_firefox_cookies({"hosts": ["example.com"], "local_storage": True})
    assert jar is not None

    localstorage_urls = (
        "https://localstorage/",
        "http://localstorage/",
        "https://foo.localstorage/",
        "http://foo.localstorage/",
    )

    # Direct FirefoxCookieJar: never matches .localstorage hosts, still sends real cookies.
    for url in localstorage_urls:
        req = UrllibRequest(url)
        jar.add_cookie_header(req)
        assert req.get_header("Cookie") is None
    real_req = UrllibRequest("https://www.example.com/")
    jar.add_cookie_header(real_req)
    assert real_req.get_header("Cookie") == "sid=cookie"

    # Both plain requests.Session and Service.get_session() (ServerExpiryJar): lookup works, wire stays clean.
    for session in (requests.Session(), Service.get_session()):
        session.cookies.update(jar)
        assert session.cookies.get("token") == "ls-secret"
        assert session.cookies.get("token", domain=ff.LOCAL_STORAGE_DOMAIN) == "ls-secret"
        assert session.cookies["token"] == "ls-secret"
        for url in localstorage_urls:
            prep = requests.Request("GET", url).prepare()
            prep.prepare_cookies(session.cookies)
            assert prep.headers.get("Cookie") is None
        real_prep = requests.Request("GET", "https://www.example.com/").prepare()
        real_prep.prepare_cookies(session.cookies)
        assert real_prep.headers.get("Cookie") == "sid=cookie"

    # RnetSession: lookup works, client jar never receives the synthetic LocalStorage entry.
    rnet_session = RnetSession()
    rnet_session.cookies.update(jar)
    assert rnet_session.cookies.get("token") == "ls-secret"
    assert rnet_session.cookies.get("token", domain=ff.LOCAL_STORAGE_DOMAIN) == "ls-secret"
    assert rnet_session.cookies["token"] == "ls-secret"
    client = rnet_session.ensure_client()
    for url in localstorage_urls:
        assert client.get_cookies(url) is None
    assert client.get_cookies("https://www.example.com/") == b"sid=cookie"
