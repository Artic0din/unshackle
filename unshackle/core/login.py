"""Login state for a service: its cookie file, cookie jar and credentials, read from the config."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterable
from contextlib import suppress
from http.cookiejar import Cookie, CookieJar, DefaultCookiePolicy, MozillaCookieJar
from io import StringIO
from pathlib import Path
from typing import Any

from filelock import FileLock

from unshackle.core.config import config
from unshackle.core.constants import LOCAL_STORAGE_DOMAIN
from unshackle.core.credential import Credential


def get_cookie_path(service: str, profile: str | None) -> Path | None:
    """Get Service Cookie File Path for Profile."""
    direct_cookie_file = config.directories.cookies / f"{service}.txt"
    profile_cookie_file = config.directories.cookies / service / f"{profile}.txt"
    default_cookie_file = config.directories.cookies / service / "default.txt"

    if direct_cookie_file.exists():
        return direct_cookie_file
    elif profile_cookie_file.exists():
        return profile_cookie_file
    elif default_cookie_file.exists():
        return default_cookie_file
    return None


def _cookie_save_path(service: str, profile: str | None) -> Path:
    """Return the cookie file path for saving, reusing an existing (even dangling) symlink for that profile."""
    if existing := get_cookie_path(service, profile):
        return existing
    if profile:
        return config.directories.cookies / service / f"{profile}.txt"
    for candidate in (
        config.directories.cookies / f"{service}.txt",
        config.directories.cookies / service / "default.txt",
    ):
        if candidate.is_symlink():
            return candidate
    return config.directories.cookies / service / "default.txt"


def get_cookie_jar(service: str, profile: str | None) -> CookieJar | None:
    """
    Get Service Cookies for Profile.

    If the config has firefox_cookies for the service, cookies come from Firefox first. If that extraction
    raises or returns nothing, unshackle uses the profile's cookie file instead and does not log the failure.
    """
    ff_settings = getattr(config, "firefox_cookies", {}).get(service)
    if ff_settings:
        try:
            from unshackle.core.utils.firefox_cookie_extractor import get_firefox_cookies

            extracted_jar = get_firefox_cookies(ff_settings)
            if extracted_jar:
                return extracted_jar
        except Exception:
            pass

    cookie_file = get_cookie_path(service, profile)
    if cookie_file:
        return load_cookie_file(cookie_file)

    return None


def load_cookie_file(cookie_file: Path) -> MozillaCookieJar:
    """Load a Netscape cookie file with every expiry blanked, so no layer drops an expired cookie."""
    cookie_jar = parse_cookie_text(cookie_file.read_text("utf-8-sig"), str(cookie_file))
    cookie_jar.filename = str(cookie_file)
    return cookie_jar


def parse_cookie_text(text: str, source: str) -> MozillaCookieJar:
    """Parse Netscape cookie text the way :func:`load_cookie_file` does; ``source`` names it in errors."""
    cookie_jar = MozillaCookieJar(policy=DefaultCookiePolicy(blocked_domains=[LOCAL_STORAGE_DOMAIN]))
    cookie_data = text.splitlines(keepends=False)
    head = next((line.lstrip() for line in cookie_data if line.strip()), "")
    if head[:1] in ("[", "{"):
        raise ValueError(f"{source} is a JSON export; export it again in Netscape format")
    for i, line in enumerate(cookie_data):
        body = line.lstrip()
        prefix = "#HttpOnly_" if body.startswith("#HttpOnly_") else ""
        body = body[len(prefix) :]
        if not body or body.startswith("#"):
            continue
        line_data = body.split("\t") if "\t" in body else body.split(None, 6)
        if len(line_data) == 6:
            line_data.append("")
        if len(line_data) != 7:
            raise ValueError(f"{source} line {i + 1} is not a Netscape cookie row: {line!r}")
        line_data[4] = ""
        line_data[1] = str(line_data[0].startswith(".")).upper()
        cookie_data[i] = prefix + "\t".join(line_data)
    cookie_data.insert(0, "# Netscape HTTP Cookie File")
    cookie_jar._really_load(StringIO("\n".join(cookie_data)), source, True, True)  # type: ignore[attr-defined]
    for cookie in cookie_jar:
        if is_local_storage(cookie):
            cookie.port = "none"
            cookie.port_specified = True
    if not len(cookie_jar):
        raise ValueError(f"{source} holds no cookies; export it again in Netscape format")
    return cookie_jar


def cookie_file_lock(path: Path) -> FileLock:
    """The lock file beside a cookie file that every read-merge-write of it holds, across threads and processes.
    It sits beside a symlinked file's target, so every link to one file shares its lock.
    """
    path = path.resolve()
    return FileLock(path.with_name(f".{path.name}.lock"))


def write_cookie_file(cookie_jar: MozillaCookieJar, path: Path) -> None:
    """Replace ``path`` with the jar through a temp file beside it: a reader never sees half a file, and a failed
    write leaves the old one. A symlinked file is replaced at its target and keeps its mode, as an in-place save did.
    """
    path = path.resolve()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cookie_jar.save(filename=str(tmp_path), ignore_discard=True, ignore_expires=True)
        if path.exists():
            shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_cookies(
    path: Path, cookies: CookieJar, baseline: dict[CookieKey, tuple] | None = None, seed: bool = False
) -> dict[CookieKey, tuple]:
    """Merge a session's cookies into the cookie file at ``path``; return their state, the next save's ``baseline``.

    With ``baseline`` (:func:`snapshot_login_cookies` of the jar the session loaded, or this function's last return), a
    cookie is written only when the session added it or changed what a file row holds of it (:func:`row_state`), so a
    newer value a sign-in saved to the file stays. With none, every cookie is written. With ``seed``, for a session
    whose cookies came from Firefox, not this file, a cookie is also written when the file holds no row for it
    (:func:`cookie_slot`). A save that writes no cookie leaves the file alone, so it never recreates one a sign-in
    removed as an empty file that fails to load. A Firefox LocalStorage value is never written, and a write drops
    the rows of them an earlier version saved (:func:`is_local_storage`).
    """
    if hasattr(cookies, "jar"):
        cookies = cookies.jar

    valid = [cookie for cookie in cookies if cookie.name and cookie.domain and not is_local_storage(cookie)]
    slot_scopes: dict[CookieKey, set[CookieKey]] = {}
    for cookie in valid:
        slot_scopes.setdefault(cookie_slot(cookie), set()).add(cookie_scope_key(cookie))

    state: dict[CookieKey, tuple] = {}
    with cookie_file_lock(path):
        cookie_jar = drop_local_storage(load_cookie_file(path)) if path.exists() else MozillaCookieJar(path)
        held_slots = {cookie_slot(c) for c in cookie_jar}
        held_scopes = {cookie_scope_key(c) for c in cookie_jar}
        changed = False
        for cookie in valid:
            key = cookie_key(cookie)
            slot = cookie_slot(cookie)
            state[key] = cookie_state(cookie)
            missing_on_disk = (
                cookie_scope_key(cookie) not in held_scopes if len(slot_scopes[slot]) > 1 else slot not in held_slots
            )
            if (
                baseline is None
                or key not in baseline
                or row_state(baseline[key]) != row_state(state[key])
                or (seed and missing_on_disk)
            ):
                cookie_jar.set_cookie(cookie)
                changed = True
        if changed:
            write_cookie_file(cookie_jar, path)
    return state


CookieKey = tuple[str, str, str]


def is_local_storage(cookie: Cookie) -> bool:
    """Whether ``cookie`` carries a Firefox LocalStorage value, which no cookie file keeps."""
    return (getattr(cookie, "domain", None) or "").lower() == LOCAL_STORAGE_DOMAIN


def drop_local_storage(cookie_jar: MozillaCookieJar) -> MozillaCookieJar:
    """``cookie_jar`` without the Firefox LocalStorage rows an earlier version saved to its cookie file."""
    for cookie in [c for c in cookie_jar if is_local_storage(c)]:
        cookie_jar.clear(cookie.domain, cookie.path, cookie.name)
    return cookie_jar


def cookie_key(cookie: Cookie) -> CookieKey:
    """(domain, path, name), the row a cookie file holds a cookie in."""
    return cookie.domain or "", "/" if cookie.path is None else cookie.path, cookie.name


def cookie_scope_key(cookie: Cookie) -> CookieKey:
    """Case- and IPv6-normalized key that keeps the leading dot distinguishing host-only from domain-wide cookies."""
    return (cookie.domain or "").strip("[]").lower(), cookie_key(cookie)[1], cookie.name


def cookie_slot(cookie: Cookie) -> CookieKey:
    """The key with the domain's leading dot, IPv6 brackets and case removed: rows that hold one cookie for one host."""
    return (cookie.domain or "").lstrip(".").strip("[]").lower(), cookie_key(cookie)[1], cookie.name


def cookie_state(cookie: Cookie) -> tuple:
    """What a sign-in can change about a cookie: its value, expiry, flags and attributes."""
    return (
        cookie.domain or "",
        cookie.value,
        cookie.expires,
        bool(cookie.secure),
        cookie.domain_specified,
        cookie.domain_initial_dot,
        tuple(sorted(cookie._rest.items())),  # type: ignore[attr-defined]
    )


def row_state(state: tuple) -> tuple:
    """What a cookie file row keeps of a :func:`cookie_state`: value, Secure and HttpOnly.

    Loading the file blanks expiry, and a response re-setting a cookie spells its domain dot, HttpOnly and SameSite
    differently from the file, so comparing those would count an unchanged cookie as changed.
    """
    _, value, _, secure, _, _, rest = state
    return value, secure, any(name.lower() == "httponly" for name, _ in rest)


def login_jar(cookies: Any) -> Iterable[Cookie]:
    """The cookies of a service's ``login_cookies`` that a sign-in saves, each with a name and a domain.

    A Firefox LocalStorage value is left out (:func:`is_local_storage`).
    """
    export = getattr(cookies, "persistable_jar", None)
    jar = export() if callable(export) else getattr(cookies, "jar", cookies)
    return [c for c in jar if getattr(c, "name", None) and getattr(c, "domain", None) and not is_local_storage(c)]


def snapshot_login_cookies(cookies: Any) -> dict[CookieKey, tuple]:
    """The state of each cookie a sign-in starts with, the baseline :func:`save_login_cookies` compares against."""
    return {} if cookies is None else {cookie_key(c): cookie_state(c) for c in login_jar(cookies)}


def save_login_cookies(
    service: str, profile: str | None, cookies: Any, baseline: dict[CookieKey, tuple] | None = None
) -> None:
    """Merge a server-side sign-in's cookies into the profile's cookie file, making the file when there is none.

    A cookie is written when the sign-in changed it from ``baseline`` (see :func:`snapshot_login_cookies`), or when
    the file lacks it and holds no other row for its host, so overlapping sign-ins each keep the other's refresh.
    A written cookie replaces the rows for its host that the sign-in no longer holds. A row goes when a server
    expired its cookie during the sign-in (``server_expired`` on the cookie jar) and the sign-in does not hold it
    again; a row the sign-in merely lacks stays, because some services never load the file. A file left with no
    rows goes, because an empty one fails to load. The file is replaced atomically under :func:`cookie_file_lock`,
    which :func:`save_cookies` also holds, so a failed write leaves the old file.
    """
    held = [] if cookies is None else login_jar(cookies)
    kept_keys = {cookie_key(c) for c in held}
    expired = set(getattr(cookies, "server_expired", ())) - kept_keys
    if not held and not expired:
        return
    baseline = baseline or {}
    cookie_file = _cookie_save_path(service, profile)
    cookie_file.resolve().parent.mkdir(parents=True, exist_ok=True)
    with cookie_file_lock(cookie_file):
        target = drop_local_storage(load_cookie_file(cookie_file)) if cookie_file.exists() else None
        target_keys = {cookie_key(c) for c in target or ()}
        target_by_slot: dict[CookieKey, list[Cookie]] = {}
        for existing in target or ():
            target_by_slot.setdefault(cookie_slot(existing), []).append(existing)
        updates = [
            c
            for c in held
            if cookie_state(c) != baseline.get(cookie_key(c))
            or (
                cookie_key(c) not in target_keys
                and all(cookie_key(existing) in kept_keys for existing in target_by_slot.get(cookie_slot(c), ()))
            )
        ]
        dropped = [c for c in target or () if cookie_key(c) in expired]
        if not updates and not dropped:
            return
        if target is None:
            target = MozillaCookieJar(cookie_file)
        for cookie in dropped:
            target.clear(cookie.domain, cookie.path, cookie.name)
        for slot in {cookie_slot(c) for c in updates}:
            for existing in target_by_slot.get(slot, ()):
                if cookie_key(existing) not in kept_keys:
                    with suppress(KeyError):
                        target.clear(existing.domain, existing.path, existing.name)
        for cookie in updates:
            target.set_cookie(cookie)
        if not len(target):
            cookie_file.resolve().unlink(missing_ok=True)
            return
        write_cookie_file(target, cookie_file)


def get_credentials(service: str, profile: str | None) -> Credential | None:
    """Get Service Credentials for Profile."""
    credentials = config.credentials.get(service)
    if credentials:
        if isinstance(credentials, dict):
            if profile:
                credentials = credentials.get(profile) or credentials.get("default")
            else:
                credentials = credentials.get("default")
        if credentials:
            return Credential.from_config(credentials)
    return None
