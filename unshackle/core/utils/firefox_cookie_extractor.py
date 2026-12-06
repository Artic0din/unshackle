"""
Firefox Cookie and LocalStorage Extractor Utility for unshackle.
Provides a secure, read-only mechanism to extract authentication tokens from Firefox.
"""

import logging
import os
import platform
import re
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from http.cookiejar import Cookie, CookieJar
from pathlib import Path, PurePath
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

# Ordinary http(s) LSNG origin directories, e.g. https+++www.example.com or http+++localhost+8080.
# Container and partitioned origins carry a ^ suffix (^userContextId=1, ^partitionKey=...), which this rejects.
LSNG_ORIGIN_DIR = re.compile(r"(https?)\+\+\+([^+^]+)(?:\+(\d+))?")
DEFAULT_PORTS = {"http": "80", "https": "443"}

# A copy takes milliseconds, so a few tries spaced out a little get past a checkpoint or a burst of writes.
SNAPSHOT_ATTEMPTS = 5
SNAPSHOT_RETRY_DELAY = 0.05

# The domain of the cookie a LocalStorage key becomes. No request host ends in it, so the cookie is never sent,
# and a cookie file never keeps it (unshackle.core.login).
LOCAL_STORAGE_DOMAIN = ".localstorage"


class FirefoxCookieJar(CookieJar):
    """Firefox cookies, plus in :attr:`local_storage` the LocalStorage of each matching origin, such as
    ``{"https://www.example.com": {"token": "..."}}``, so a key that several origins hold keeps each origin's value.
    """

    def __init__(self) -> None:
        super().__init__()
        self.local_storage: dict[str, dict[str, str]] = {}


def get_firefox_root() -> Path:
    """Locates the operating system specific root directory for Firefox profiles."""
    system = platform.system()
    home = Path.home()
    if system == "Windows":
        return Path(os.getenv("APPDATA", "")) / "Mozilla" / "Firefox"
    elif system == "Darwin":
        return home / "Library" / "Application Support" / "Firefox"
    elif system == "Linux":
        paths = [
            home / ".mozilla" / "firefox",
            Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "mozilla" / "firefox",
            home / "snap" / "firefox" / "common" / ".mozilla" / "firefox",
            home / ".var" / "app" / "org.mozilla.firefox" / ".mozilla" / "firefox",
        ]
        for p in paths:
            if p.exists():
                return p
        return paths[0]
    raise RuntimeError(f"Unsupported operating system: {system}")


def get_latest_profile_path(ff_root: Path) -> Path:
    """Finds the most recently modified valid Firefox profile subdirectory."""
    search_dirs = [ff_root / "Profiles", ff_root]
    valid_profiles = []
    for base in search_dirs:
        if base.exists():
            valid_profiles.extend([p for p in base.iterdir() if p.is_dir() and (p / "cookies.sqlite").exists()])

    if not valid_profiles:
        raise FileNotFoundError("No active Firefox profiles detected.")

    return max(valid_profiles, key=lambda p: (p / "cookies.sqlite").stat().st_mtime)


def _sqlite_files(db: Path) -> list[Path]:
    """A SQLite database file followed by its -wal and -shm sidecars."""
    return [db.with_name(db.name + suffix) for suffix in ("", "-wal", "-shm")]


def _file_state(path: Path) -> tuple[int, int, int, bytes] | None:
    """Size, modification time, inode, and SQLite/WAL header bytes; None when the file is absent.

    Reading the first 100 bytes covers both the full SQLite database header (change counter, version) and
    the 32-byte WAL header (checkpoint sequence and salts), catching same-size writes even on coarse mtime
    filesystems.
    """
    try:
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            header = f.read(100)
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime_ns, st.st_ino, header


def _copy_sqlite_files(source: Path, dest: Path) -> None:
    """Copy a SQLite database and any -wal and -shm sidecars, owner-only, so the copy holds unflushed writes."""
    for src, target in zip(_sqlite_files(source), _sqlite_files(dest), strict=True):
        # A sidecar left by an earlier copy would pair with this copy's main file.
        target.unlink(missing_ok=True)
        try:
            shutil.copyfile(src, target)
        except FileNotFoundError:
            # Sidecars exist only while Firefox has the database open, and can go at any moment.
            if src == source:
                raise
            continue
        os.chmod(target, 0o600)


def _sqlite_readonly_uri(db: PurePath) -> str:
    """Build a read-only SQLite file URI, encoding Windows UNC shares without a URI authority."""
    uri = db.as_uri()
    if uri.startswith("file://") and not uri.startswith("file:///"):
        uri = "file:////" + uri[len("file://") :]
    return f"{uri}?mode=ro"


def _opens_cleanly(db: Path) -> bool:
    """Whether SQLite reads a copy as an intact database. Read-only, so closing it leaves the copied WAL in place."""
    try:
        with closing(sqlite3.connect(_sqlite_readonly_uri(db.absolute()), uri=True)) as conn:
            return conn.execute("PRAGMA quick_check").fetchone() == ("ok",)
    except sqlite3.DatabaseError:
        return False


def _snapshot_sqlite(source: Path, dest: Path) -> None:
    """Copy a SQLite database and its sidecars as one database state, while Firefox may still be writing to it.

    A checkpoint between the file copies pairs a main file from before it with a WAL from after it. A copy taken
    while the main file or WAL changed, or that SQLite cannot read, is taken again. Plain file copies take no lock,
    so Firefox is never blocked.
    """
    # Only the main file and -wal are watched; -shm is still copied (SQLite rebuilds it from the WAL if needed).
    watched = _sqlite_files(source)[:2]
    try:
        for attempt in range(SNAPSHOT_ATTEMPTS):
            if attempt:
                time.sleep(SNAPSHOT_RETRY_DELAY)
            before = [_file_state(path) for path in watched]
            _copy_sqlite_files(source, dest)
            if [_file_state(path) for path in watched] == before and _opens_cleanly(dest):
                return
        log.warning(
            "Firefox database %s changed or was unreadable on all %d snapshot attempts",
            source.name,
            SNAPSHOT_ATTEMPTS,
        )
        raise sqlite3.DatabaseError(f"{source.name} changed or was unreadable on all {SNAPSHOT_ATTEMPTS} copies")
    except BaseException:
        for target in _sqlite_files(dest):
            target.unlink(missing_ok=True)
        raise


def _ordinary_only(conn: sqlite3.Connection, table: str) -> str:
    """SQL condition that drops container and partitioned rows, whose originAttributes is set (^userContextId=1)."""
    has_column = conn.execute("SELECT 1 FROM pragma_table_info(?) WHERE name = 'originAttributes'", (table,)).fetchone()
    return " AND COALESCE(originAttributes, '') = ''" if has_column else ""


def _snappy_decompress(data: bytes) -> bytes:
    """Decode a raw (unframed) Snappy block, the format Firefox LSNG compresses LocalStorage values with."""
    expected, pos = 0, 0
    for shift in range(0, 35, 7):
        if pos >= len(data):
            raise ValueError("Snappy length is truncated")
        expected |= (data[pos] & 0x7F) << shift
        pos += 1
        if not data[pos - 1] & 0x80:
            break
    else:
        raise ValueError("Snappy length is over 32 bits")

    out = bytearray()
    while pos < len(data):
        tag = data[pos]
        pos += 1
        if tag & 0x03 == 0:  # literal: the length is in the tag, or in the 1-4 bytes after it
            length, width = tag >> 2, max((tag >> 2) - 59, 0)
            if pos + width > len(data):
                raise ValueError("Snappy literal runs past the input")
            if width:
                length = int.from_bytes(data[pos : pos + width], "little")
                pos += width
            length += 1
            if pos + length > len(data):
                raise ValueError("Snappy literal runs past the input")
            out += data[pos : pos + length]
            pos += length
        else:  # copy of earlier output, with a 1, 2 or 4 byte offset
            width = (1, 2, 4)[(tag & 0x03) - 1]
            if pos + width > len(data):
                raise ValueError("Snappy copy runs past the input")
            offset = int.from_bytes(data[pos : pos + width], "little")
            pos += width
            if width == 1:
                length, offset = 4 + ((tag >> 2) & 0x07), offset | (tag >> 5) << 8
            else:
                length = 1 + (tag >> 2)
            if not 0 < offset <= len(out):
                raise ValueError("Snappy copy offset is out of range")
            # A copy may overlap its own output, which repeats the bytes it has copied so far.
            chunk = out[len(out) - offset : len(out) - offset + length]
            out += (chunk * (length // len(chunk) + 1))[:length]
        if len(out) > expected:
            raise ValueError("Snappy output is longer than its declared length")
    if len(out) != expected:
        raise ValueError("Snappy output is shorter than its declared length")
    return bytes(out)


def _decode_lsng_value(value: bytes | str, conversion_type: int, compression_type: int) -> str:
    """Decode an LSNG value: Snappy when compression_type is 1, UTF-8 when conversion_type is 1, else raw UTF-16."""
    if conversion_type not in (0, 1) or compression_type not in (0, 1):
        raise ValueError(f"Unknown LSNG value types {conversion_type}/{compression_type}")
    if isinstance(value, str):
        # Firefox stores an empty value as TEXT, because an empty BLOB would become NULL.
        value = value.encode()
    raw = _snappy_decompress(value) if compression_type == 1 else bytes(value)
    # Firefox keeps raw UTF-16 only for strings with a lone surrogate; surrogatepass keeps them as stored.
    return raw.decode("utf-8") if conversion_type == 1 else raw.decode("utf-16-le", "surrogatepass")


def _origin(scheme: str, host: str, port: str | None) -> str:
    """An origin as a browser writes it, such as https://example.com:8443, leaving out the scheme's default port."""
    return f"{scheme}://{host}" + (f":{port}" if port and port != DEFAULT_PORTS.get(scheme) else "")


def _legacy_local_storage(profile_path: Path, hosts: list[str], tmp_dir_path: Path) -> dict[str, dict[str, str]]:
    """Read ordinary origins from the legacy webappsstore.sqlite, by origin."""
    ls_db = profile_path / "webappsstore.sqlite"
    if not ls_db.exists():
        return {}

    temp_ls = tmp_dir_path / "webappsstore.sqlite"
    extracted_storage: dict[str, dict[str, str]] = {}
    _snapshot_sqlite(ls_db, temp_ls)
    with closing(sqlite3.connect(temp_ls)) as conn:
        query = "SELECT originKey, key, value FROM webappsstore2 WHERE originKey LIKE ?" + _ordinary_only(
            conn, "webappsstore2"
        )
        for host in hosts:
            # Firefox stores LocalStorage as reversed host (e.g., moc.elpmaxe.:https:443)
            # Use strict prefix matching to prevent over-broad harvesting
            for origin_key, key, value in conn.execute(query, (f"{host[::-1]}.%",)):
                reversed_host_scheme, _, port = origin_key.rpartition(":")
                reversed_host, _, scheme = reversed_host_scheme.rpartition(":")
                extracted_storage.setdefault(_origin(scheme, reversed_host[::-1].lstrip("."), port), {})[key] = value
    return extracted_storage


def _lsng_local_storage(profile_path: Path, hosts: list[str], tmp_dir_path: Path) -> dict[str, dict[str, str]]:
    """Read ordinary origins from modern Firefox LocalStorage, storage/default/<origin>/ls/data.sqlite, by origin."""
    origins = profile_path / "storage" / "default"
    if not origins.is_dir():
        return {}

    extracted_storage: dict[str, dict[str, str]] = {}
    for index, origin in enumerate(sorted(origins.iterdir())):
        match = LSNG_ORIGIN_DIR.fullmatch(origin.name)
        ls_db = origin / "ls" / "data.sqlite"
        if not match or not any(match[2] == h or match[2].endswith(f".{h}") for h in hosts) or not ls_db.exists():
            continue
        temp_ls = tmp_dir_path / f"ls-{index}.sqlite"
        try:
            _snapshot_sqlite(ls_db, temp_ls)
            with closing(sqlite3.connect(temp_ls)) as conn:
                rows = conn.execute("SELECT key, value, conversion_type, compression_type FROM data").fetchall()
        except (sqlite3.Error, OSError):
            continue
        values: dict[str, str] = {}
        for key, value, conversion_type, compression_type in rows:
            try:
                values[key] = _decode_lsng_value(value, conversion_type, compression_type)
            except ValueError:
                continue
        if values:
            extracted_storage.setdefault(_origin(*match.groups()), {}).update(values)
    return extracted_storage


def get_local_storage_data(profile_path: Path, hosts: list[str], tmp_dir_path: Path) -> dict[str, dict[str, str]]:
    """
    Extracts LocalStorage tokens of ordinary (not container or partitioned) origins with strict origin matching,
    keyed by origin (https://www.example.com), so origins that share a key each keep their own value.
    Reads the legacy webappsstore.sqlite, then modern LSNG stores, whose values win on a key of the same origin.
    Operates within a secure temporary directory.
    """
    extracted_storage: dict[str, dict[str, str]] = {}
    for read in (_legacy_local_storage, _lsng_local_storage):
        try:
            for origin, values in read(profile_path, hosts, tmp_dir_path).items():
                extracted_storage.setdefault(origin, {}).update(values)
        except Exception:
            pass
    return extracted_storage


def _preferred_local_storage(storage: dict[str, dict[str, str]], hosts: list[str]) -> dict[str, tuple[str, str]]:
    """Each key's (origin, value) from the first origin that holds it.

    Origins on a configured host exactly come first, in the order of ``hosts``, then the others; https before http,
    then by origin.
    """

    def rank(origin: str) -> tuple[int, bool, str]:
        host = urlsplit(origin).hostname or ""
        return hosts.index(host) if host in hosts else len(hosts), not origin.startswith("https:"), origin

    preferred: dict[str, tuple[str, str]] = {}
    for origin in sorted(storage, key=rank):
        for key, value in storage[origin].items():
            preferred.setdefault(key, (origin, value))
    return preferred


def get_firefox_cookies(service_settings: dict) -> FirefoxCookieJar | None:
    """
    Extracts cookies and optionally localStorage from Firefox based on provided host patterns.
    Implements security hardening and data consistency (it copies the WAL and SHM sidecars) as per PR review.

    Each LocalStorage key becomes one cookie on LOCAL_STORAGE_DOMAIN, valued from its preferred origin (see
    _preferred_local_storage), which the cookie's ``origin`` attribute names. The jar's ``local_storage`` holds
    every origin's values.
    """
    raw_hosts = service_settings.get("hosts", [])
    # Filter empty or dangerously short hosts to prevent full store dumps (Finding #3)
    priority_hosts = [h.strip().lower() for h in raw_hosts if h and len(h.strip()) >= 3]
    use_local_storage = service_settings.get("local_storage", False)

    if not priority_hosts:
        return None

    try:
        profile_path = get_latest_profile_path(get_firefox_root())
    except Exception:
        return None

    cookie_jar = FirefoxCookieJar()

    with tempfile.TemporaryDirectory(prefix="unshackle_ff_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        os.chmod(tmp_dir, 0o700)

        temp_db = tmp_dir_path / "cookies.sqlite"

        try:
            # Copy main DB with its WAL and SHM sidecars to ensure fresh data capture (Finding #5)
            _snapshot_sqlite(profile_path / "cookies.sqlite", temp_db)

            conn = sqlite3.connect(temp_db)
            cursor = conn.cursor()
            # Precise matching: exact host or dot-prefixed domain suffix (Finding #2)
            query = """
                SELECT host, name, value, path, expiry, isSecure, isHttpOnly
                FROM moz_cookies
                WHERE (host = ? OR host LIKE ?)
            """ + _ordinary_only(conn, "moz_cookies")

            for host in priority_hosts:
                cursor.execute(query, (host, f"%.{host}"))
                rows = cursor.fetchall()

                for h, n, v, p, e, secure, httponly in rows:
                    if h == host or h.endswith(f".{host}"):
                        c = Cookie(
                            version=0,
                            name=n,
                            value=v,
                            port=None,
                            port_specified=False,
                            domain=h,
                            domain_specified=True,
                            domain_initial_dot=h.startswith("."),
                            path=p,
                            path_specified=True,
                            secure=bool(secure),
                            expires=e,
                            discard=False,
                            comment=None,
                            comment_url=None,
                            rest={"HttpOnly": str(bool(httponly))},
                            rfc2109=False,
                        )
                        cookie_jar.set_cookie(c)
            conn.close()

            if use_local_storage:
                cookie_jar.local_storage = get_local_storage_data(profile_path, priority_hosts, tmp_dir_path)
                for key, (origin, val) in _preferred_local_storage(cookie_jar.local_storage, priority_hosts).items():
                    c = Cookie(
                        version=0,
                        name=key,
                        value=val,
                        port=None,
                        port_specified=False,
                        domain=LOCAL_STORAGE_DOMAIN,
                        domain_specified=True,
                        domain_initial_dot=False,
                        path="/",
                        path_specified=True,
                        secure=False,
                        expires=None,
                        discard=True,
                        comment=None,
                        comment_url=None,
                        rest={"origin": origin},
                        rfc2109=False,
                    )
                    cookie_jar.set_cookie(c)

        except Exception:
            return None

    return cookie_jar if len(list(cookie_jar)) > 0 else None
