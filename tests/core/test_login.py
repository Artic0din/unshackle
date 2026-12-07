"""Cookie files load the way every caller expects: spaces or tabs, and the user's file never rewritten.

Saves to one cookie file, from any thread or process, merge in turn and replace the file whole.
"""

import email.message
import multiprocessing
import stat
import sys
import threading
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from http.cookiejar import Cookie, CookieJar, MozillaCookieJar
from multiprocessing.synchronize import Barrier
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests
from requests.cookies import create_cookie

from unshackle.core import login
from unshackle.core.config import config
from unshackle.core.session import RnetSession
from unshackle.core.utils.firefox_cookie_extractor import LOCAL_STORAGE_DOMAIN

HEADER = "# Netscape HTTP Cookie File\n"
SAVES_PER_PROCESS = 100


def _names(jar) -> dict:
    return {c.name: c.value for c in jar}


def test_tab_separated_value_keeps_spaces(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(
        HEADER + "\t".join([".example.com", "TRUE", "/", "TRUE", "1234567890", "sid", "a b c"]) + "\n", "utf8"
    )

    assert _names(login.load_cookie_file(file)) == {"sid": "a b c"}


def test_mixed_separators_in_one_file(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(
        HEADER
        + "\t".join([".a.com", "TRUE", "/", "TRUE", "1234567890", "tabbed", "1"])
        + "\n.b.com TRUE / TRUE 1234567890 spaced 2\n",
        "utf8",
    )

    assert _names(login.load_cookie_file(file)) == {"tabbed": "1", "spaced": "2"}


def test_malformed_row_is_reported(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(HEADER + ".a.com\tTRUE\t/\tTRUE\t1\tsid\tv\nnot a cookie\n", "utf8")

    with pytest.raises(ValueError, match="line 3"):
        login.load_cookie_file(file)


def test_missing_header_is_added(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(".example.com\tTRUE\t/\tTRUE\t1234567890\tsid\tabc123\n", "utf8")

    assert _names(login.load_cookie_file(file)) == {"sid": "abc123"}


def test_utf8_bom_is_ignored(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_bytes(b"\xef\xbb\xbf" + (HEADER + ".example.com\tTRUE\t/\tTRUE\t1234567890\tsid\tabc123\n").encode())

    assert _names(login.load_cookie_file(file)) == {"sid": "abc123"}


def test_json_export_gives_clear_error(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text('[{"domain": ".example.com", "name": "sid", "value": "abc123"}]\n', "utf8")

    with pytest.raises(ValueError, match="JSON export"):
        login.load_cookie_file(file)


def test_the_users_file_is_never_rewritten(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    original = ".example.com TRUE / TRUE 1234567890 sid abc123\n"
    file.write_text(original, "utf8")

    login.load_cookie_file(file)

    assert file.read_text("utf8") == original


def test_save_cookies_onto_an_unrepaired_file(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(".example.com TRUE / TRUE 1234567890 sid abc123\n", "utf8")

    login.save_cookies(file, CookieJar())

    assert _names(login.load_cookie_file(file)) == {"sid": "abc123"}


def test_tabbed_row_is_never_resplit_on_spaces(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(HEADER + ".a.com\tTRUE\t/\tFALSE\thello world\n", "utf8")

    with pytest.raises(ValueError, match="not a Netscape cookie row"):
        login.load_cookie_file(file)


def test_file_without_cookies_is_reported(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(HEADER + "# nothing else here\n", "utf8")

    with pytest.raises(ValueError, match="holds no cookies"):
        login.load_cookie_file(file)


def test_round_trip_keeps_httponly_and_blank_expiry(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    file.write_text(HEADER + "#HttpOnly_.example.com TRUE / TRUE 1234567890 sid abc123\n", "utf8")

    login.save_cookies(file, CookieJar())

    assert _names(login.load_cookie_file(file)) == {"sid": "abc123"}
    assert "#HttpOnly_" in file.read_text("utf8")


def _row(name: str, value: str) -> str:
    return f".example.com\tTRUE\t/\tFALSE\t0\t{name}\t{value}\n"


def _jar(**values: str) -> CookieJar:
    jar = CookieJar()
    for name, value in values.items():
        cookie: Cookie = create_cookie(name, value, domain=".example.com")
        jar.set_cookie(cookie)
    return jar


def _sign_in_while_dl_merges(monkeypatch: pytest.MonkeyPatch, dl_file: Path, profile: str | None) -> None:
    """Hold dl's save of ``a=2`` to ``dl_file`` between its read and write while a sign-in saves ``session=NEW``."""
    merging, release = threading.Event(), threading.Event()
    original_load = login.load_cookie_file

    def load_then_hold(path: Path) -> MozillaCookieJar:
        jar = original_load(path)
        if not merging.is_set():
            merging.set()
            assert release.wait(5)
        return jar

    monkeypatch.setattr(login, "load_cookie_file", load_then_hold)
    with ThreadPoolExecutor(2) as pool:
        dl = pool.submit(login.save_cookies, dl_file, _jar(a="2"))
        assert merging.wait(5)
        sign_in = pool.submit(login.save_login_cookies, "EXAMPLE", profile, _jar(session="NEW"))
        wait([sign_in], timeout=0.5)  # time for a sign-in that does not wait its turn to finish mid-merge
        release.set()
        dl.result(timeout=5)
        sign_in.result(timeout=5)


def test_a_sign_in_saved_while_dl_merges_keeps_its_cookie(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("a", "1"), "utf8")

    _sign_in_while_dl_merges(monkeypatch, file, None)

    assert _names(login.load_cookie_file(file)) == {"a": "2", "session": "NEW"}


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need extra rights on Windows")
def test_profiles_linked_to_one_cookie_file_save_it_in_turn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    shared = tmp_path / "shared.txt"
    shared.write_text(HEADER + _row("a", "1"), "utf8")
    (tmp_path / "EXAMPLE").mkdir()
    for profile in ("home", "work"):
        (tmp_path / "EXAMPLE" / f"{profile}.txt").symlink_to(shared)

    _sign_in_while_dl_merges(monkeypatch, tmp_path / "EXAMPLE" / "home.txt", "work")

    assert _names(login.load_cookie_file(shared)) == {"a": "2", "session": "NEW"}


def test_a_failed_save_cookies_leaves_the_old_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    original = HEADER + _row("sid", "old")
    file.write_text(original, "utf8")

    def fail(self: MozillaCookieJar, filename: str | None = None, **kwargs: bool) -> None:
        Path(filename or self.filename).write_text("partial", "utf8")
        raise OSError("write failed")

    monkeypatch.setattr(MozillaCookieJar, "save", fail)
    with pytest.raises(OSError, match="write failed"):
        login.save_cookies(file, _jar(sid="new"))

    assert [p.read_text("utf8") for p in tmp_path.iterdir() if p.suffix != ".lock"] == [original]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need extra rights on Windows")
def test_save_cookies_writes_through_a_symlink_and_keeps_the_mode(tmp_path: Path) -> None:
    target = tmp_path / "synced.txt"
    target.write_text(HEADER + _row("a", "1"), "utf8")
    target.chmod(0o644)
    link = tmp_path / "EXAMPLE.txt"
    link.symlink_to(target)

    login.save_cookies(link, _jar(b="2"))

    assert link.is_symlink()
    assert _names(login.load_cookie_file(target)) == {"a": "1", "b": "2"}
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot replace a read-only file")
def test_a_sign_in_replaces_a_read_only_cookie_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("a", "1"), "utf8")
    file.chmod(0o444)

    login.save_login_cookies("EXAMPLE", None, _jar(session="NEW"))

    assert _names(login.load_cookie_file(file)) == {"a": "1", "session": "NEW"}
    assert stat.S_IMODE(file.stat().st_mode) == 0o444


def _save_new_cookies(path: str, prefix: str, start: Barrier) -> None:
    """In a child process, save SAVES_PER_PROCESS new cookies to ``path`` one by one, as dl or a sign-in does."""
    cookie_file = Path(path)
    config.directories.cookies = cookie_file.parent
    start.wait(30)
    for i in range(SAVES_PER_PROCESS):
        jar = _jar(**{f"{prefix}{i}": "v"})
        if prefix == "dl":
            login.save_cookies(cookie_file, jar)
        else:
            login.save_login_cookies("EXAMPLE", None, jar)


def test_two_processes_saving_one_cookie_file_keep_every_cookie(tmp_path: Path) -> None:
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("seed", "v"), "utf8")
    spawn = multiprocessing.get_context("spawn")
    start = spawn.Barrier(2)
    writers = [spawn.Process(target=_save_new_cookies, args=(str(file), prefix, start)) for prefix in ("dl", "signin")]
    try:
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(60)
    finally:
        for writer in writers:
            writer.kill()

    assert [writer.exitcode for writer in writers] == [0, 0]
    expected = {"seed"} | {f"{prefix}{i}" for prefix in ("dl", "signin") for i in range(SAVES_PER_PROCESS)}
    assert {cookie.name for cookie in login.load_cookie_file(file)} == expected


def test_an_html_entity_in_a_value_survives_save_and_reload(tmp_path: Path) -> None:
    file = tmp_path / "cookies.txt"
    saved = CookieJar()
    saved.set_cookie(requests.cookies.create_cookie("sid", "a&amp;b&#39;c", domain=".example.com"))

    login.save_cookies(file, saved)

    assert _names(login.load_cookie_file(file)) == {"sid": "a&amp;b&#39;c"}


SESSIONS = pytest.mark.parametrize("make_session", [requests.Session, RnetSession], ids=["requests", "rnet"])


def _dl_session(make_session: Callable[[], Any], file: Path) -> tuple[Any, dict[login.CookieKey, tuple]]:
    """A dl session that loaded ``file``, and the baseline dl takes of the jar it loaded."""
    loaded = login.load_cookie_file(file)
    session = make_session()
    session.cookies.update(loaded)
    return session, login.snapshot_login_cookies(loaded)


@SESSIONS
def test_a_cookie_a_sign_in_refreshed_during_dl_survives_its_save(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_session: Callable[[], Any]
) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("a", "1") + _row("sid", "old"), "utf8")
    session, baseline = _dl_session(make_session, file)

    login.save_login_cookies("EXAMPLE", None, _jar(sid="NEW"))
    login.save_cookies(file, session.cookies, baseline)

    assert _names(login.load_cookie_file(file)) == {"a": "1", "sid": "NEW"}


@SESSIONS
def test_dl_saves_a_cookie_its_session_rotated_or_added(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_session: Callable[[], Any]
) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("a", "1") + _row("sid", "old"), "utf8")
    session, baseline = _dl_session(make_session, file)

    session.cookies.update(_jar(a="2", b="1"))
    login.save_login_cookies("EXAMPLE", None, _jar(sid="NEW"))
    login.save_cookies(file, session.cookies, baseline)

    assert _names(login.load_cookie_file(file)) == {"a": "2", "b": "1", "sid": "NEW"}


@SESSIONS
def test_each_dl_save_compares_with_what_the_last_one_wrote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_session: Callable[[], Any]
) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("a", "1"), "utf8")
    session, baseline = _dl_session(make_session, file)
    session.cookies.update(_jar(a="2"))
    baseline = login.save_cookies(file, session.cookies, baseline)

    login.save_login_cookies("EXAMPLE", None, _jar(a="3"))
    baseline = login.save_cookies(file, session.cookies, baseline)
    assert _names(login.load_cookie_file(file)) == {"a": "3"}

    session.cookies.update(_jar(a="4"))
    login.save_cookies(file, session.cookies, baseline)
    assert _names(login.load_cookie_file(file)) == {"a": "4"}


@SESSIONS
def test_save_cookies_with_no_baseline_writes_every_cookie_of_the_jar(
    tmp_path: Path, make_session: Callable[[], Any]
) -> None:
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("a", "1") + _row("sid", "old"), "utf8")
    session, _ = _dl_session(make_session, file)
    file.write_text(HEADER + _row("sid", "NEW") + _row("other", "kept"), "utf8")

    state = login.save_cookies(file, session.cookies)

    assert _names(login.load_cookie_file(file)) == {"a": "1", "sid": "old", "other": "kept"}
    assert set(state) == {(".example.com", "/", "a"), (".example.com", "/", "sid")}


def test_a_cookie_a_response_resets_unchanged_keeps_a_sign_in_refresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + "#HttpOnly_" + _row("sid", "old"), "utf8")
    session, baseline = _dl_session(requests.Session, file)
    headers = email.message.Message()
    headers["Set-Cookie"] = "sid=old; Domain=example.com; Path=/; HttpOnly; SameSite=Lax; Max-Age=3600"
    response = SimpleNamespace(info=lambda: headers)
    session.cookies.extract_cookies(response, urllib.request.Request("https://www.example.com/"))

    login.save_login_cookies("EXAMPLE", None, _jar(sid="NEW"))
    login.save_cookies(file, session.cookies, baseline)

    assert _names(login.load_cookie_file(file)) == {"sid": "NEW"}


def test_an_unchanged_dl_save_does_not_recreate_a_file_a_sign_in_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("sid", "old"), "utf8")
    session, baseline = _dl_session(requests.Session, file)
    expiring = CookieJar()
    expiring.server_expired = {(".example.com", "/", "sid")}  # type: ignore[attr-defined]

    login.save_login_cookies("EXAMPLE", None, expiring)
    assert not file.exists()
    login.save_cookies(file, session.cookies, baseline)

    assert not file.exists()


# A session whose cookies came from Firefox: (cookie file at the start, the Firefox jar, the session's own change, a
# sign-in's refresh of the cookie file while the session runs, the cookie file after the session's save)
FIREFOX_SAVES = pytest.mark.parametrize(
    ("start", "firefox", "change", "refresh", "saved"),
    [
        pytest.param(
            None,
            {"a": "1", "sid": "ff"},
            {},
            {"other": "x"},
            {"a": "1", "sid": "ff", "other": "x"},
            id="seeds-a-file-made-during-the-run",
        ),
        pytest.param({"sid": "old"}, {"sid": "ff"}, {}, {"sid": "NEW"}, {"sid": "NEW"}, id="keeps-a-refresh"),
        pytest.param(
            {"sid": "old"}, {"sid": "ff"}, {"sid": "SESSION"}, {}, {"sid": "SESSION"}, id="saves-the-session-change"
        ),
        pytest.param(
            {"sid": "old"},
            {"a": "1", "sid": "ff"},
            {},
            {"sid": "NEW"},
            {"a": "1", "sid": "NEW"},
            id="seeds-a-missing-cookie-and-keeps-a-refresh",
        ),
    ],
)


def _write_rows(file: Path, rows: dict[str, str] | None) -> None:
    if rows is not None:
        file.write_text(HEADER + "".join(_row(n, v) for n, v in rows.items()), "utf8")


@FIREFOX_SAVES
@SESSIONS
def test_a_firefox_session_seeds_the_cookie_file_and_keeps_a_sign_in_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_session: Callable[[], Any],
    start: dict[str, str] | None,
    firefox: dict[str, str],
    change: dict[str, str],
    refresh: dict[str, str],
    saved: dict[str, str],
) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    _write_rows(tmp_path / "EXAMPLE.txt", start)
    session = make_session()
    session.cookies.update(_jar(**firefox))
    baseline = login.snapshot_login_cookies(_jar(**firefox))

    session.cookies.update(_jar(**change))
    login.save_login_cookies("EXAMPLE", None, _jar(**refresh))
    file = login.get_cookie_path("EXAMPLE", None)
    assert file is not None
    login.save_cookies(file, session.cookies, baseline, True)

    assert _names(login.load_cookie_file(file)) == saved


def test_a_firefox_session_seeds_no_cookie_the_file_holds_under_another_domain_spelling(tmp_path: Path) -> None:
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + "example.com\tFALSE\t/\tFALSE\t0\tsid\tNEW\n", "utf8")
    firefox = _jar(sid="ff")
    session = requests.Session()
    session.cookies.update(firefox)

    login.save_cookies(file, session.cookies, login.snapshot_login_cookies(firefox), True)

    assert [(c.domain, c.value) for c in login.load_cookie_file(file)] == [("example.com", "NEW")]


def test_a_firefox_session_seeds_distinct_host_and_domain_scopes(tmp_path: Path) -> None:
    """When Firefox holds both host-only and domain-wide cookies for the same slot, seed the missing scope."""
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + "example.com\tFALSE\t/\tFALSE\t0\tsid\tNEW_HOST\n", "utf8")
    firefox = CookieJar()
    firefox.set_cookie(
        Cookie(0, "sid", "host", None, False, "example.com", False, False, "/", True, False, None, True, None, None, {})
    )
    firefox.set_cookie(
        Cookie(0, "sid", "wide", None, False, ".example.com", True, True, "/", True, False, None, True, None, None, {})
    )
    session = requests.Session()
    session.cookies.update(firefox)

    login.save_cookies(file, session.cookies, login.snapshot_login_cookies(firefox), True)

    saved = {(c.domain, c.value) for c in login.load_cookie_file(file)}
    assert saved == {("example.com", "NEW_HOST"), (".example.com", "wide")}


def test_subsequent_save_after_initial_seed_does_not_reseed_removed_cookie(tmp_path: Path) -> None:
    """Once seeded, disabling seed on later saves prevents resurrecting a cookie a sign-in removed."""
    file = tmp_path / "EXAMPLE.txt"
    firefox = _jar(a="1", sid="ff")
    session = requests.Session()
    session.cookies.update(firefox)
    baseline = login.snapshot_login_cookies(firefox)

    baseline = login.save_cookies(file, session.cookies, baseline, True)
    assert _names(login.load_cookie_file(file)) == {"a": "1", "sid": "ff"}

    # Simulate a concurrent sign-in expiring/removing `sid` from the cookie file.
    _write_rows(file, {"a": "1"})

    baseline = login.save_cookies(file, session.cookies, baseline, False)
    assert _names(login.load_cookie_file(file)) == {"a": "1"}


def _with_local_storage(jar: CookieJar, **values: str) -> CookieJar:
    """``jar`` with a Firefox LocalStorage value for each of ``values``, as the extractor adds them."""
    for name, value in values.items():
        cookie: Cookie = create_cookie(
            name, value, domain=LOCAL_STORAGE_DOMAIN, discard=True, rest={"origin": "https://www.example.com"}
        )
        jar.set_cookie(cookie)
    return jar


def _rows(file: Path) -> dict[tuple[str, str], str]:
    return {(c.domain, c.name): c.value for c in login.load_cookie_file(file)}


@pytest.mark.parametrize(
    ("use_baseline", "seed"),
    [
        pytest.param(False, False, id="no-baseline"),
        pytest.param(True, True, id="firefox-seed"),
        pytest.param(True, False, id="later-save"),
    ],
)
@SESSIONS
def test_save_cookies_never_writes_a_local_storage_value(
    tmp_path: Path, make_session: Callable[[], Any], use_baseline: bool, seed: bool
) -> None:
    file = tmp_path / "EXAMPLE.txt"
    firefox = _with_local_storage(_jar(sid="ff"), token="ff-token")
    session = make_session()
    session.cookies.update(firefox)
    session.cookies.update(_with_local_storage(_jar(sid="rotated"), token="rotated-token"))

    login.save_cookies(file, session.cookies, login.snapshot_login_cookies(firefox) if use_baseline else None, seed)

    assert _rows(file) == {(".example.com", "sid"): "rotated"}


def test_a_save_drops_a_local_storage_row_an_earlier_save_wrote(tmp_path: Path) -> None:
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("sid", "old") + f"{LOCAL_STORAGE_DOMAIN}\tTRUE\t/\tFALSE\t0\ttoken\tleaked\n", "utf8")
    session, baseline = _dl_session(requests.Session, file)

    session.cookies.update(_with_local_storage(_jar(sid="NEW"), token="fresh"))
    login.save_cookies(file, session.cookies, baseline)

    assert _rows(file) == {(".example.com", "sid"): "NEW"}


def test_a_sign_in_never_saves_a_local_storage_value(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(HEADER + _row("a", "1") + f"{LOCAL_STORAGE_DOMAIN}\tTRUE\t/\tFALSE\t0\ttoken\tleaked\n", "utf8")

    login.save_login_cookies("EXAMPLE", None, _with_local_storage(_jar(session="NEW"), token="fresh"))

    assert _rows(file) == {(".example.com", "a"): "1", (".example.com", "session"): "NEW"}


def test_loaded_cookie_file_never_sends_legacy_local_storage_rows(tmp_path: Path) -> None:
    file = tmp_path / "EXAMPLE.txt"
    file.write_text(
        HEADER + _row("sid", "real") + f"{LOCAL_STORAGE_DOMAIN}\tTRUE\t/\tFALSE\t0\ttoken\tleaked\n", "utf8"
    )

    jar = login.load_cookie_file(file)

    for url in ("https://localstorage/", "https://foo.localstorage/"):
        prep = requests.Request("GET", url).prepare()
        prep.prepare_cookies(jar)
        assert prep.headers.get("Cookie") is None
    real_prep = requests.Request("GET", "https://www.example.com/").prepare()
    real_prep.prepare_cookies(jar)
    assert real_prep.headers.get("Cookie") == "sid=real"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need extra rights on Windows")
def test_expiring_last_http_cookie_in_shared_symlink_preserves_profile_links(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Removing an emptied shared cookie file unlinks the resolved target and keeps profile symlinks intact."""
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    shared = tmp_path / "shared.txt"
    shared.write_text(
        HEADER + _row("sid", "old") + ".localstorage\tTRUE\t/\tFALSE\t0\tauth\tleaked\n",
        "utf8",
    )
    (tmp_path / "EXAMPLE").mkdir()
    home_link = tmp_path / "EXAMPLE" / "home.txt"
    work_link = tmp_path / "EXAMPLE" / "work.txt"
    home_link.symlink_to(shared)
    work_link.symlink_to(shared)

    class _ExpiredJar:
        jar = CookieJar()
        server_expired = {(".example.com", "/", "sid")}

    login.save_login_cookies("EXAMPLE", "work", _ExpiredJar())

    assert not shared.exists()
    assert home_link.is_symlink()
    assert work_link.is_symlink()
    assert login.get_cookie_path("EXAMPLE", "home") is None
    assert login.get_cookie_path("EXAMPLE", "work") is None

    # A later sign-in reuses the preserved dangling symlink and recreates the shared target for both profiles.
    login.save_login_cookies("EXAMPLE", "work", _jar(sid="FRESH"))
    assert shared.exists()
    assert _names(login.load_cookie_file(home_link)) == {"sid": "FRESH"}
    assert _names(login.load_cookie_file(work_link)) == {"sid": "FRESH"}


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need extra rights on Windows")
def test_named_profile_sign_in_does_not_revive_dangling_default_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Expiring a symlinked default file must not let a named profile without its own file overwrite default."""
    monkeypatch.setattr(config.directories, "cookies", tmp_path)
    shared_default = tmp_path / "default_shared.txt"
    shared_default.write_text(HEADER + _row("sid", "default-old"), "utf8")
    (tmp_path / "EXAMPLE").mkdir()
    default_link = tmp_path / "EXAMPLE" / "default.txt"
    default_link.symlink_to(shared_default)

    class _ExpiredJar:
        jar = CookieJar()
        server_expired = {(".example.com", "/", "sid")}

    login.save_login_cookies("EXAMPLE", None, _ExpiredJar())
    assert not shared_default.exists()
    assert default_link.is_symlink()

    # Signing in as `work` (which has no cookie file) must write EXAMPLE/work.txt, not revive default_shared.txt.
    login.save_login_cookies("EXAMPLE", "work", _jar(sid="WORK_ONLY"))
    assert not shared_default.exists()
    assert login.get_cookie_path("EXAMPLE", None) is None
    work_file = tmp_path / "EXAMPLE" / "work.txt"
    assert work_file.exists()
    assert _names(login.load_cookie_file(work_file)) == {"sid": "WORK_ONLY"}


def test_parse_cookie_text_marks_legacy_localstorage_non_routable() -> None:
    """Legacy .localstorage rows stay readable after copying into a plain requests.Session without being sent."""
    import requests

    jar = login.parse_cookie_text(
        ".localstorage\tTRUE\t/\tFALSE\t0\tls_token\tsecret-token\n",
        "legacy.txt",
    )
    session = requests.Session()
    session.cookies.update(jar)

    assert session.cookies.get("ls_token", domain=".localstorage") == "secret-token"
    prepared = session.prepare_request(requests.Request("GET", "https://api.localstorage/path"))
    assert "Cookie" not in prepared.headers
