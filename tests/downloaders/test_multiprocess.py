"""Multiprocess segment-download invariants.

Pins the spawned-child fan-out path in ``requests()``/``download_multiprocess``:

- Strided assignment plus the ``index_offset``/``index_stride`` filename mapping puts every
  segment's bytes in the correctly named file (a broken stride mapping misfiles content).
- The parent normalizes child progress to segment granularity: it drops child ``advance``
  and ``total``/speed events and emits exactly one ``advance=1`` per ``file_downloaded``, so
  the advances summed by a caller equal the segment count.
- A child that dies (its worker sends ``__mp_error__``) surfaces as a ``RuntimeError`` from
  the generator without hanging.
- A process-global ``DOWNLOAD_CANCELLED`` set mid-batch terminates the spawned children (which
  carry their own fresh flag and can't see it) and the teardown join reaps them promptly.
- A live speed limit set, raised or removed mid-batch reaches the spawned children, which split it.

Children are spawned and re-import the module, so monkeypatched module attributes do NOT reach
them; these tests drive real child processes against a localhost server on 127.0.0.1 (reachable
from the children) and avoid any child-side patching. Segments are a few hundred bytes so the
real spawns stay fast.
"""

import importlib
import multiprocessing
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from requests import Session

from tests.downloaders.test_outage_budget import _FullDisk
from unshackle.core.api.errors import categorize_exception
from unshackle.core.constants import DownloadCancelled
from unshackle.core.remote_protocol import APIErrorCode
from unshackle.core.utils.sslciphers import SSLCiphers

dl = importlib.import_module("unshackle.core.downloaders.requests")

SEG_REPEAT = 32  # 8-digit index * 32 = 256-byte body, distinct per index


def seg_body(index: int, repeat: int = SEG_REPEAT) -> bytes:
    """Segment body that encodes its own index, so misfiled striding is detectable."""
    return (f"{index:08d}" * repeat).encode()


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server = self.server
        delay = getattr(server, "delay", 0.0)
        if delay:
            time.sleep(delay)
        path, _, query = self.path.partition("?")
        required = getattr(server, "require_query", "")
        if required and query != required:
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        try:
            index = int(path.rsplit("/", 1)[1].split(".")[0])
        except ValueError:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if server.gate is not None and index not in server.ungated:
            server.gate.wait(30)
        body = seg_body(index, server.repeat)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the test output quiet
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a cancelled child closes its socket mid-write
        pass


@pytest.fixture
def server():
    srv = _Server(("127.0.0.1", 0), _Handler)
    srv.delay = 0.0
    srv.require_query = ""
    srv.repeat = SEG_REPEAT
    srv.gate = None  # an Event that holds every segment outside ``ungated`` until it is set
    srv.ungated = frozenset()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    if srv.gate is not None:
        srv.gate.set()
    srv.shutdown()
    thread.join(timeout=5)


@pytest.fixture(autouse=True)
def clear_cancel():
    # spawned children carry their own flag, but the parent loop reads this process's flag;
    # keep it clean so cancel state never leaks between tests
    dl.DOWNLOAD_CANCELLED.clear()
    yield
    dl.DOWNLOAD_CANCELLED.clear()


def die_without_result(queue, kwargs):
    os._exit(3)


def full_disk_worker(queue, kwargs):
    dl.open = _FullDisk
    dl.mp_worker(queue, kwargs)


def run_mp(urls, tmp_path):
    for _ in dl.download_multiprocess(
        urls=urls,
        output_dir=tmp_path,
        filename="seg_{i:04}.bin",
        headers=None,
        cookies=None,
        proxy=None,
        max_workers=2,
        adaptive=False,
        spec={"kind": "none"},
        processes=2,
        debug_logger=None,
    ):
        pass


def url(srv, path):
    return f"http://127.0.0.1:{srv.server_address[1]}{path}"


def test_multiprocess_stride_downloads_all_segments_correctly(server, tmp_path):
    # >= MP_MIN_SEGMENTS with processes=2 engages the fan-out via the public entry point
    n = dl.MP_MIN_SEGMENTS
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]

    total_advance = 0
    for event in dl.requests(urls, output_dir=tmp_path, filename="seg_{i:04}.bin", max_workers=4, processes=2):
        total_advance += event.get("advance", 0)

    files = sorted(tmp_path.glob("seg_*.bin"))
    assert len(files) == n
    for f in files:
        index = int(f.stem.split("_")[1])
        assert f.read_bytes() == seg_body(index), f"segment {index} holds another index's bytes (stride mapping bug)"
    # parent drops child advances and emits one advance=1 per file_downloaded
    assert total_advance == n


def test_multiprocess_child_crash_raises(server, tmp_path):
    # download_multiprocess has no MP_MIN_SEGMENTS gate, so drive it directly with 2 urls.
    # a dict url without "url" raises KeyError while requests() builds the save path (before
    # any retry loop), so the child sends __mp_error__ fast; the sibling downloads normally.
    good = {"url": url(server, "/seg/0.bin")}
    bad = {"nourl": True}
    with pytest.raises(RuntimeError) as raised:
        run_mp([good, bad], tmp_path)

    assert not hasattr(raised.value, "error_code")


def test_a_full_disk_in_a_child_keeps_its_download_error_code(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "mp_worker", full_disk_worker)
    with pytest.raises(RuntimeError) as raised:
        run_mp([{"url": url(server, "/seg/0.bin")}, {"url": url(server, "/seg/1.bin")}], tmp_path)

    assert dl.retries_exhausted(raised.value)
    assert categorize_exception(raised.value).error_code == APIErrorCode.DOWNLOAD_ERROR


def test_multiprocess_child_death_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "mp_worker", die_without_result)
    raised: list[BaseException] = []

    def drive():
        try:
            run_mp([{"url": "http://127.0.0.1:1/a"}, {"url": "http://127.0.0.1:1/b"}], tmp_path)
        except BaseException as exc:
            raised.append(exc)

    thread = threading.Thread(target=drive, daemon=True)
    thread.start()
    thread.join(timeout=30)

    assert not thread.is_alive()
    assert len(raised) == 1 and isinstance(raised[0], RuntimeError)
    assert "died without result" in str(raised[0])


def test_multiprocess_cancel_terminates_children(server, tmp_path):
    server.delay = 0.5  # slow segments so cancel lands well before the batch could finish
    n = dl.MP_MIN_SEGMENTS
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]

    baseline = len(multiprocessing.active_children())
    start = time.time()
    progressed = 0
    with pytest.raises(DownloadCancelled):
        for event in dl.requests(urls, output_dir=tmp_path, filename="seg_{i:04}.bin", max_workers=4, processes=2):
            if event.get("advance") or event.get("written"):
                progressed += 1
                if progressed >= 2:
                    dl.DOWNLOAD_CANCELLED.set()  # sibling-track cancel: parent must tear the children down
    elapsed = time.time() - start

    # cancel stopped the work: nowhere near all segments finished, and no hang
    assert len(list(tmp_path.glob("seg_*.bin"))) < n
    assert elapsed < 15
    # the finally-block join reaps the spawned children promptly
    deadline = time.time() + 5
    while time.time() < deadline and len(multiprocessing.active_children()) > baseline:
        time.sleep(0.05)
    assert len(multiprocessing.active_children()) <= baseline


def test_speed_limit_forces_single_process(server, tmp_path, monkeypatch):
    """A set speed limit must keep the batch in-process: spawned children re-import the
    module and would run with no TokenBucket, silently ignoring the configured cap."""

    def no_mp(**kwargs):
        raise AssertionError("multiprocess fan-out engaged despite a speed limit")

    monkeypatch.setattr(dl, "download_multiprocess", no_mp)
    n = dl.MP_MIN_SEGMENTS
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]
    dl.set_speed_limit(1_000_000_000)  # far above the tiny batch, so the test is not slowed
    for _ in dl.requests(urls, output_dir=tmp_path, filename="seg_{i:04}.bin", max_workers=4, processes=2):
        pass

    files = sorted(tmp_path.glob("seg_*.bin"))
    assert len(files) == n
    for f in files:
        assert f.read_bytes() == seg_body(int(f.stem.split("_")[1]))


def test_an_uncapped_bucket_lets_the_batch_fan_out(server, tmp_path, monkeypatch):
    """An uncap keeps the bucket for the transfers that hold it, but must not keep the fan-out off."""
    fanned = []

    def mp(**kwargs):
        fanned.append(len(kwargs["urls"]))
        return iter(())

    monkeypatch.setattr(dl, "download_multiprocess", mp)
    n = dl.MP_MIN_SEGMENTS
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]
    dl.set_speed_limit(1_000_000_000)
    dl.set_speed_limit(None)
    for _ in dl.requests(urls, output_dir=tmp_path, filename="seg_{i:04}.bin", max_workers=4, processes=2):
        pass
    assert fanned == [n]


def test_an_uncap_between_two_rate_reads_does_not_fail_the_download(server, tmp_path, monkeypatch):
    """A live uncap can clear the rate between two reads of it; the chunk size must use one read."""

    class Uncapped:
        reads = 0

        @property
        def rate(self):
            self.reads += 1
            return 1_000_000_000 if self.reads % 2 else None  # every second read sees the uncap

        def consume(self, n):
            pass

    monkeypatch.setattr(dl, "speed_limiter", Uncapped())
    for _ in dl.requests([{"url": url(server, "/seg/0.bin")}], output_dir=tmp_path, filename="seg.bin", max_workers=1):
        pass
    assert (tmp_path / "seg.bin").read_bytes() == seg_body(0)


def test_children_carry_session_params(server, tmp_path):
    """Services keep their access token in session.params. A child that loses it gets a 403 per segment."""
    server.require_query = "at=auth-token"
    session = Session()
    session.params = {"at": "auth-token"}
    n = dl.MP_MIN_SEGMENTS
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]

    for _ in dl.requests(
        urls, output_dir=tmp_path, filename="seg_{i:04}.bin", session=session, max_workers=4, processes=2
    ):
        pass

    files = sorted(tmp_path.glob("seg_*.bin"))
    assert len(files) == n
    for f in files:
        assert f.read_bytes() == seg_body(int(f.stem.split("_")[1]))


def test_service_mounted_adapter_forces_single_process(server, tmp_path, monkeypatch):
    """A child mounts a plain adapter, so a session carrying SSLCiphers has to stay in this process."""

    def no_mp(**kwargs):
        raise AssertionError("multiprocess fan-out engaged for a session with a service-mounted adapter")

    monkeypatch.setattr(dl, "download_multiprocess", no_mp)
    session = Session()
    session.mount("https://", SSLCiphers(security_level=2))
    n = dl.MP_MIN_SEGMENTS
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]

    for _ in dl.requests(
        urls, output_dir=tmp_path, filename="seg_{i:04}.bin", session=session, max_workers=4, processes=2
    ):
        pass

    assert len(list(tmp_path.glob("seg_*.bin"))) == n


def test_multiprocess_skips_the_held_indices_and_counts_them_done(server, tmp_path):
    n = dl.MP_MIN_SEGMENTS
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]
    skip = frozenset(range(0, n, 3))

    events = list(
        dl.requests(urls, tmp_path, "seg_{i:04}.bin", session=Session(), max_workers=4, processes=2, skip=skip)
    )

    assert sum(e.get("advance", 0) for e in events) == n
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"seg_{i:04}.bin" for i in range(n) if i not in skip]


def test_child_rate_share_splits_the_cap_between_running_children():
    assert dl.child_rate_share(2) == 0.0  # no limiter: nothing to split
    dl.set_speed_limit(None, live=True)
    assert dl.child_rate_share(2) == 0.0  # a live limiter with no cap
    dl.set_speed_limit(1_000_000, live=True)
    assert dl.child_rate_share(4) == 250_000.0
    assert dl.child_rate_share(1) == 1_000_000.0
    assert dl.child_rate_share(0) == 0.0


def test_a_child_follows_each_share_its_parent_writes():
    share = SimpleNamespace(value=0.0)
    stop = threading.Event()
    dl.follow_rate_share(share, stop)
    try:
        limiter = dl.speed_limiter
        assert limiter is not None and limiter.rate is None  # live and uncapped: a later cap reaches it
        for wanted, rate in [(500_000.0, 500_000.0), (100_000.0, 100_000.0), (2_000_000.0, 2_000_000.0), (0.0, None)]:
            share.value = wanted
            deadline = time.monotonic() + 2
            while limiter.rate != rate and time.monotonic() < deadline:
                time.sleep(0.01)
            assert dl.speed_limiter is limiter and limiter.rate == rate
    finally:
        stop.set()


@pytest.mark.parametrize("final", [None, 1_000_000_000.0], ids=["uncap", "raise"])
def test_a_live_cap_sent_mid_batch_throttles_the_spawned_children(server, tmp_path, final):
    """The serve worker starts uncapped and fans out; a cap sent mid-batch must slow the children, and a later
    uncap or raise must free them at once instead of leaving them on the stale low rate."""
    n = dl.MP_MIN_SEGMENTS
    seg_size = len(seg_body(0, 32 * 1024))  # 256 KiB
    cap = 256_000.0  # 128 kB/s per child: about two seconds per segment
    server.repeat = 32 * 1024
    server.gate = threading.Event()
    server.ungated = frozenset({0, 1})  # one segment per child finishes, then the rest wait on the gate
    urls = [{"url": url(server, f"/seg/{i}.bin")} for i in range(n)]
    dl.set_speed_limit(None, live=True)  # what the serve job worker does at start

    baseline = len(multiprocessing.active_children())
    marks: dict[str, float] = {}
    done_at: list[float] = []

    def control() -> None:
        time.sleep(0.5)  # the parent loop and the children's poll each take at most 0.1s to pass the cap on
        marks["release"] = time.monotonic()
        server.gate.set()
        time.sleep(1.5)
        marks["final"] = time.monotonic()
        dl.set_speed_limit(final, live=True)

    controller = threading.Thread(target=control, daemon=True)
    start = time.monotonic()
    for event in dl.requests(urls, output_dir=tmp_path, filename="seg_{i:04}.bin", max_workers=4, processes=2):
        if "file_downloaded" in event:
            done_at.append(time.monotonic())
            if not controller.is_alive() and "release" not in marks:
                dl.set_speed_limit(cap, live=True)
                controller.start()
        assert time.monotonic() - start < 60, "the fan-out hung"
    controller.join(timeout=5)

    assert sorted(p.name for p in tmp_path.iterdir()) == [f"seg_{i:04}.bin" for i in range(n)]
    for f in tmp_path.iterdir():
        assert f.read_bytes() == seg_body(int(f.stem.split("_")[1]), server.repeat)
    capped = [t for t in done_at if marks["release"] <= t < marks["final"]]
    # under the cap each child holds one second of tokens at most plus 1.5s of rate: about one segment each.
    # Uncapped, all 22 held segments land within a few milliseconds of the release.
    assert len(capped) <= 6, f"{len(capped)} segments of {seg_size} bytes finished in 1.5s under a {cap} B/s cap"
    # the stale cap would need about (n - 2 - len(capped)) * 2s to finish the rest
    assert done_at[-1] - marks["final"] < 5
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(multiprocessing.active_children()) > baseline:
        time.sleep(0.05)
    assert len(multiprocessing.active_children()) <= baseline
