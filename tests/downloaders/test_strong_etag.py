"""Strong-ETag validation on HTTP resume and ranged parts.

A resumed body is appended to a partial file only when it carries the strong ETag the transfer recorded, and a
ranged part is written into the shared file only when it carries the probe's strong ETag, or, after an ETag-less
probe, the first strong ETag any part of the transfer carried. A changed, weak or dropped ETag (or a 412 to the
resume's If-Match) discards the partial and restarts from byte 0, so two versions of one resource never end up in
one file. A server that never sends a strong ETag keeps resuming on the Content-Range and length checks alone.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from requests import HTTPError, Session

from unshackle.core.downloaders.ranges import Answer, Mode, Verdict, range_answer, strong_etag

dl = importlib.import_module("unshackle.core.downloaders.requests")

pytestmark = pytest.mark.unit

W, A, RESTART, REJECT = Verdict.WRITE, Verdict.APPEND, Verdict.RESTART, Verdict.REJECT
V1, V2 = '"v1"', '"v2"'
OLD = bytes(range(256)) * 16  # 4096 bytes
NEW = bytes(reversed(range(256))) * 12  # 3072 bytes: a different version of a different length


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('"abc"', '"abc"'),
        (b'"abc"', '"abc"'),
        (' "abc" ', '"abc"'),
        ('"5f1b-1a2b3c"', '"5f1b-1a2b3c"'),
        ('W/"abc"', None),
        ('w/"abc"', None),
        ('""', None),
        ("abc", None),
        ('"abc', None),
        ('"a"b"', None),
        ('"a b"', None),
        ('"a", "b"', None),
        ("", None),
        (None, None),
    ],
)
def test_strong_etag(value, expected):
    assert strong_etag(value) == expected


def resume(status, content_range, etag, validator, **kwargs):
    return range_answer(
        Mode.RESUME, {"Range": "bytes=40-"}, status, content_range, etag=etag, validator=validator, **kwargs
    )


def test_resume_appends_with_matching_strong_etag():
    assert resume(206, "bytes 40-99/100", V1, V1, length=60) == Answer(A, 100, 60, (40, 99, 100), etag=V1)


@pytest.mark.parametrize(
    ("status", "etag"),
    [(206, V2), (206, 'W/"v1"'), (206, None), (206, "v1"), (412, None), (412, V1)],
    ids=["changed", "weak", "dropped", "unquoted", "412", "412-same-tag"],
)
def test_resume_restarts_without_the_recorded_strong_etag(status, etag):
    content_range = "bytes 40-99/100" if status == 206 else None
    answer = resume(status, content_range, etag, V1, length=60, total=100)
    assert answer == Answer(RESTART, None, 60, reason=f"resume got {status} ETag {etag!r}, expected {V1}")


@pytest.mark.parametrize("etag", [None, 'W/"v1"', V2])
def test_resume_without_a_recorded_validator_keeps_the_range_checks(etag):
    # an ETag-less or weak-only origin still resumes, and the first strong tag seen becomes the validator
    answer = resume(206, "bytes 40-99/100", etag, None, length=60)
    assert answer == Answer(A, 100, 60, (40, 99, 100), etag=strong_etag(etag))


def test_resume_412_without_a_validator_is_an_http_error():
    # no If-Match was sent, so the caller's raise_for_status reports it
    assert resume(412, None, None, None) == Answer(W, None, 0)


@pytest.mark.parametrize("etag", [V2, None])
def test_whole_body_rewrite_takes_the_new_tag(etag):
    # a 200 to a resume starts the file over, so its tag (or its lack of one) is the transfer's from here
    assert resume(200, None, etag, V1, length=100) == Answer(W, 100, 100, etag=etag)


def part(etag, validator, status=206):
    return range_answer(
        Mode.PART, {"Range": "bytes=0-49"}, status, "bytes 0-49/100", part=(0, 49), etag=etag, validator=validator
    )


def test_part_writes_with_matching_strong_etag():
    assert part(V1, V1) == Answer(W, None, 0, (0, 49, 100), etag=V1)


@pytest.mark.parametrize("etag", [V2, 'W/"v1"', None])
def test_part_rejects_without_the_probe_etag(etag):
    assert part(etag, V1) == Answer(REJECT, None, 0, reason=f"part got ETag {etag!r}, expected {V1}")


def test_part_without_a_validator_records_the_first_strong_etag():
    assert part(V2, None) == Answer(W, None, 0, (0, 49, 100), etag=V2)
    assert part(None, None) == Answer(W, None, 0, (0, 49, 100))


def test_item_ignores_etags():
    answer = range_answer(Mode.ITEM, {"Range": "bytes=0-49"}, 206, "bytes 0-49/100", etag=V2, validator=V1)
    assert answer == Answer(W, None, 50, (0, 49, 100))


class _Server:
    """One resource whose body and ETag header a test can change between requests.

    ``versions`` is served by request number, the last one repeating, unless ``pick`` chooses the version from the
    request's Range. ``truncate_first`` requests send half their body and close, so the next try resumes.
    ``honor_if_match`` answers a stale If-Match with a 412, and ``status`` answers every request with that bodiless
    status.
    """

    def __init__(self, versions: list[tuple[bytes, str | None]]) -> None:
        self.versions = versions
        self.pick: Callable[[str | None], tuple[bytes, str | None]] | None = None
        self.truncate_first = 0
        self.honor_if_match = False
        self.status: int | None = None
        self.requests: list[tuple[str | None, str | None]] = []
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a: object) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802 (stdlib name)
                rng, if_match = self.headers.get("Range"), self.headers.get("If-Match")
                with server.lock:
                    n = len(server.requests)
                    server.requests.append((rng, if_match))
                    body, tag = server.pick(rng) if server.pick else server.versions[min(n, len(server.versions) - 1)]
                if server.status is not None or (server.honor_if_match and if_match is not None and if_match != tag):
                    self.send_response(server.status or 412)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start, _, end = (rng or "bytes=0-").removeprefix("bytes=").partition("-")
                first, last = int(start), int(end) if end else len(body) - 1
                if first >= len(body):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(body)}")
                    self.end_headers()
                    return
                chunk = body[first : last + 1]
                self.send_response(206 if rng else 200)
                if rng:
                    self.send_header("Content-Range", f"bytes {first}-{first + len(chunk) - 1}/{len(body)}")
                if tag is not None:
                    self.send_header("ETag", tag)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk[: len(chunk) // 2] if n < server.truncate_first else chunk)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> _Server:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/file"


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(dl, "RETRY_WAIT", 0)
    dl.DOWNLOAD_CANCELLED.clear()
    yield
    dl.DOWNLOAD_CANCELLED.clear()


def fetch(srv: _Server, tmp_path: Path) -> bytes:
    save = tmp_path / "file.bin"
    for _ in dl.download(url=srv.url, save_path=save, session=Session()):
        pass
    assert not save.with_name("file.bin.!dev").exists()
    return save.read_bytes()


def resumed_from(rng: str | None) -> int:
    assert rng is not None
    return int(rng.removeprefix("bytes=").split("-", 1)[0])


def test_matching_strong_etag_appends_and_sends_if_match(tmp_path):
    with _Server([(OLD, V1)]) as srv:
        srv.truncate_first = 1
        assert fetch(srv, tmp_path) == OLD
    (first, _), (rng, if_match) = srv.requests
    assert first is None
    assert 0 < resumed_from(rng) < len(OLD)
    assert if_match == V1


@pytest.mark.parametrize(
    ("second", "expected"),
    [((NEW, V2), NEW), ((OLD, 'W/"v1"'), OLD), ((OLD, None), OLD)],
    ids=["changed", "weak", "dropped"],
)
def test_resume_without_the_recorded_strong_etag_restarts_from_zero(tmp_path, second, expected):
    with _Server([(OLD, V1), second]) as srv:
        srv.truncate_first = 1
        assert fetch(srv, tmp_path) == expected
    ranges = [rng for rng, _ in srv.requests]
    assert ranges[0] is None and resumed_from(ranges[1]) > 0
    assert ranges[2:] == [None], "the partial must be discarded and the file fetched again from byte 0"


def test_412_to_the_resume_restarts_from_zero(tmp_path):
    with _Server([(OLD, V1), (NEW, V2)]) as srv:
        srv.truncate_first = 1
        srv.honor_if_match = True
        assert fetch(srv, tmp_path) == NEW
    assert [if_match for _, if_match in srv.requests] == [None, V1, None]


@pytest.mark.parametrize("tag", [None, 'W/"v1"'], ids=["no-etag", "weak-only"])
def test_origin_without_a_strong_etag_still_resumes(tmp_path, tag):
    with _Server([(OLD, tag)]) as srv:
        srv.truncate_first = 1
        assert fetch(srv, tmp_path) == OLD
    (first, _), (rng, if_match) = srv.requests
    assert first is None and resumed_from(rng) > 0
    assert if_match is None


def test_partial_from_an_earlier_run_records_the_first_strong_etag(tmp_path, monkeypatch):
    # a partial left by an earlier run has no validator, so the first resume answer's strong ETag becomes it
    monkeypatch.setattr(dl, "MAX_ATTEMPTS", 3)
    save = tmp_path / "file.bin"
    save.with_name("file.bin.!dev").write_bytes(OLD[:1000])
    with _Server([(OLD, V1), (NEW, V2)]) as srv:
        srv.truncate_first = 1
        for _ in dl.download(url=srv.url, save_path=save, session=Session()):
            pass
    assert save.read_bytes() == NEW
    assert [rng for rng, _ in srv.requests][0] == "bytes=1000-"
    assert srv.requests[1][1] == V1
    assert srv.requests[-1] == (None, None)


def test_resume_412_without_a_validator_raises_and_keeps_the_partial(tmp_path, monkeypatch):
    # no If-Match was sent, so a 412 is an ordinary HTTP error: download raises it and never discards the partial
    monkeypatch.setattr(dl, "MAX_ATTEMPTS", 2)
    save = tmp_path / "file.bin"
    tmp = save.with_name("file.bin.!dev")
    tmp.write_bytes(OLD[:1000])
    with _Server([(OLD, V1)]) as srv:
        srv.status = 412
        with pytest.raises(HTTPError, match="412"):
            for _ in dl.download(url=srv.url, save_path=save, session=Session()):
                pass
    assert srv.requests and all(req == ("bytes=1000-", None) for req in srv.requests)
    assert tmp.read_bytes() == OLD[:1000]
    assert not save.exists()


def run_parallel(srv: _Server, tmp_path: Path, monkeypatch) -> bytes:
    monkeypatch.setattr(dl, "RANGE_PARALLEL_MIN_SIZE", 1024)
    monkeypatch.setattr(dl, "RANGE_PARALLEL_MIN_PART_SIZE", 1024)
    monkeypatch.setattr(dl, "MAX_ATTEMPTS", 2)
    for _ in dl.requests([{"url": srv.url}], output_dir=tmp_path, filename="out.bin", max_workers=4):
        pass
    return (tmp_path / "out.bin").read_bytes()


def test_ranged_parts_with_the_probe_etag_merge(tmp_path, monkeypatch):
    with _Server([(OLD, V1)]) as srv:
        assert run_parallel(srv, tmp_path, monkeypatch) == OLD
    parts = [rng for rng, _ in srv.requests[1:]]
    assert srv.requests[0][0] == "bytes=0-0" and len(parts) >= 2 and None not in parts


def test_ranged_parts_of_another_version_fall_back_instead_of_mixing(tmp_path, monkeypatch):
    # the probe and the first part see v1, every later request sees v2 of the same length
    newer = bytes(reversed(OLD))
    with _Server([(OLD, V1), (OLD, V1), (newer, V2)]) as srv:
        assert run_parallel(srv, tmp_path, monkeypatch) == newer
    assert srv.requests[-1][0] is None, "the ranged download must fall back to one fresh sequential fetch"


def test_dispatch_parts_rejects_a_part_with_another_etag(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "MAX_ATTEMPTS", 2)
    with _Server([(OLD, V2)]) as srv:
        gen = dl.dispatch_parts(
            url=srv.url, save_path=tmp_path / "out.bin", session=Session(), total_size=len(OLD), max_workers=2, etag=V1
        )
        with pytest.raises(OSError, match="part got ETag"):
            for _ in gen:
                pass


NEWER = bytes(reversed(OLD))  # another version of the same length, so the part plan still fits


def split_versions(rng: str | None) -> tuple[bytes, str | None]:
    """An ETag-less probe, v1 for the leading part, v2 for every later part and for a whole-file fetch."""
    if rng == "bytes=0-0":
        return OLD, None
    return (OLD, V1) if rng is not None and rng.startswith("bytes=0-") else (NEWER, V2)


def test_shared_etag_keeps_the_first_strong_etag_offered():
    shared = dl.SharedETag()
    assert shared.claim(V1) == V1
    assert shared.claim(V2) == V1
    assert shared.claim(None) == V1
    assert dl.SharedETag(V2).claim(V1) == V2, "the probe's ETag is the validator from the start"

    unvalidated = dl.SharedETag()
    assert unvalidated.claim(None) is None
    assert unvalidated.claim(V1) is None, "a strong ETag after an ETag-less part must mismatch"


def test_shared_etag_has_one_winner_under_concurrent_claims():
    shared = dl.SharedETag()
    tags = [f'"v{i}"' for i in range(16)]
    gate = threading.Barrier(len(tags))
    won: list[str | None] = []
    errors: list[BaseException] = []

    def claim(tag: str) -> None:
        try:
            gate.wait()
            won.append(shared.claim(tag))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=claim, args=(tag,)) for tag in tags]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(won) == len(tags)
    assert len(set(won)) == 1 and won[0] in tags


def test_ranged_parts_mixing_etagless_and_strong_etag_fall_back(tmp_path, monkeypatch):
    def pick(rng: str | None) -> tuple[bytes, str | None]:
        if rng == "bytes=0-0":
            return OLD, None
        if rng is None:
            return NEWER, V2
        return (OLD, None) if rng.startswith("bytes=0-") else (NEWER, V2)

    with _Server([]) as srv:
        srv.pick = pick
        assert run_parallel(srv, tmp_path, monkeypatch) == NEWER
    assert srv.requests[-1][0] is None, "must fall back instead of mixing an ETag-less part with a strong-ETag part"


def test_download_accepts_a_string_etag(tmp_path):
    with _Server([(OLD, V1)]) as srv:
        target = tmp_path / "out.bin"
        list(dl.download(url=srv.url, save_path=target, session=Session(), etag=V1))
        assert target.read_bytes() == OLD


@pytest.mark.parametrize("tag", [V1, None, 'W/"v1"'], ids=["strong", "no-etag", "weak-only"])
def test_ranged_parts_after_an_etagless_probe_merge_when_they_agree(tmp_path, monkeypatch, tag):
    with _Server([(OLD, tag)]) as srv:
        srv.pick = lambda rng: (OLD, None if rng == "bytes=0-0" else tag)
        assert run_parallel(srv, tmp_path, monkeypatch) == OLD
    parts = [rng for rng, _ in srv.requests[1:]]
    assert srv.requests[0][0] == "bytes=0-0" and len(parts) >= 2 and None not in parts, "no fallback expected"


def test_ranged_parts_with_two_etags_after_an_etagless_probe_fall_back_instead_of_mixing(tmp_path, monkeypatch):
    # whichever part claims the validator first, the other version's parts fail on every try
    with _Server([]) as srv:
        srv.pick = split_versions
        assert run_parallel(srv, tmp_path, monkeypatch) == NEWER
    assert srv.requests[0][0] == "bytes=0-0"
    assert srv.requests[-1][0] is None, "the ranged download must fall back to one fresh sequential fetch"


def test_dispatch_parts_without_a_probe_etag_rejects_a_part_with_another_etag(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "MAX_ATTEMPTS", 2)
    monkeypatch.setattr(dl, "RANGE_PARALLEL_MIN_PART_SIZE", 1024)  # two parts, one per version
    with _Server([]) as srv:
        srv.pick = split_versions
        gen = dl.dispatch_parts(
            url=srv.url, save_path=tmp_path / "out.bin", session=Session(), total_size=len(OLD), max_workers=2
        )
        with pytest.raises(OSError, match="part got ETag"):
            for _ in gen:
                pass
    assert (tmp_path / "out.bin.!dev").exists(), "the control file must stay, so the file never finalizes"
