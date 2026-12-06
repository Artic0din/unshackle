"""Processing limits: decryptions at once, merges at once, and the download part timeout.

decryption.concurrency and muxing.concurrency cap their work across every thread and process that
shares one temp root, so concurrent serve jobs count against the same limit. network.connect_timeout
and network.read_timeout reach the requests.Session paths as well as rnet.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import logging
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest
import requests
from aiohttp import web
from requests.adapters import HTTPAdapter

from unshackle.commands import serve as serve_cmd
from unshackle.commands.dl import dl as DL
from unshackle.core import binaries
from unshackle.core import config as config_module
from unshackle.core.api import job_channel
from unshackle.core.api.download_manager import DownloadQueueManager, JobStatus
from unshackle.core.config import Config, config
from unshackle.core.drm import decrypters
from unshackle.core.drm.segment_decrypt import SegmentDecrypter
from unshackle.core.service import Service, TimeoutHTTPAdapter
from unshackle.core.temp import processing_slot, task_temp_dir
from unshackle.core.tracks import Tracks
from unshackle.core.tracks.track import direct_session
from unshackle.core.utils import run_proxy

dl = importlib.import_module("unshackle.core.downloaders.requests")

pytestmark = pytest.mark.unit

HOLD = 0.05


class Gauge:
    """Counts how many callers are inside ``hold()`` at once and keeps the peak."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.now = 0
        self.peak = 0

    @contextmanager
    def hold(self) -> Iterator[None]:
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        try:
            time.sleep(HOLD)
            yield
        finally:
            with self.lock:
                self.now -= 1


def run_threads(count: int, target: Callable[[int], Any]) -> None:
    errors: list[BaseException] = []

    def guarded(i: int) -> None:
        try:
            target(i)
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)

    threads = [threading.Thread(target=guarded, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


@pytest.fixture
def temp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "temp"
    root.mkdir()
    monkeypatch.setattr(config.directories, "temp", root)
    return root


# config


def test_decryption_concurrency_comes_out_of_the_service_map() -> None:
    loaded = Config(decryption={"default": "mp4decrypt", "concurrency": 2, "EXAMPLE": "shaka"})
    assert loaded.decryption_concurrency == 2
    assert loaded.decryption == "mp4decrypt"
    assert loaded.decryption_map == {"DEFAULT": "mp4decrypt", "EXAMPLE": "shaka"}


def test_limits_default_to_the_old_behaviour() -> None:
    loaded = Config()
    assert loaded.decryption_concurrency is None
    assert loaded.mux_concurrency == 4
    assert Config(decryption="mp4decrypt").decryption_concurrency is None


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True])
def test_concurrency_must_be_a_positive_whole_number(value: object) -> None:
    with pytest.raises(SystemExit, match="decryption.concurrency"):
        Config(decryption={"concurrency": value})
    with pytest.raises(SystemExit, match="muxing.concurrency"):
        Config(muxing={"concurrency": value})


@pytest.mark.parametrize("key", ["connect_timeout", "read_timeout"])
@pytest.mark.parametrize("value", [0, -2, "30", False, 2.5, 30.0, float("inf"), float("-inf"), float("nan")])
def test_network_timeouts_must_be_finite_positive_seconds(key: str, value: object) -> None:
    with pytest.raises(SystemExit, match=f"network.{key}"):
        Config(network={key: value})


@pytest.mark.parametrize(
    "bad",
    ["muxing: {concurrency: 0}", "decryption: {concurrency: -1}", "network: {read_timeout: .inf}"],
)
def test_a_reload_with_a_bad_limit_keeps_the_server_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    path = tmp_path / "unshackle.yaml"
    path.write_text(bad, encoding="utf8")
    monkeypatch.setattr(config_module, "config_path", path)
    running = config.mux_concurrency

    assert serve_cmd.reload_config(web.Application(), no_key=True, serve_widevine=False, serve_playready=False) is False
    assert config.mux_concurrency == running


def test_rnet_takes_only_whole_second_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Why the config takes whole seconds: rnet refuses a fractional timeout when it builds its client."""
    import rnet

    from unshackle.core.session import session

    with pytest.raises(TypeError):
        rnet.BlockingClient(connect_timeout=2.5)
    accepted = Config(network={"connect_timeout": 2, "read_timeout": 45}).network
    monkeypatch.setattr(config, "network", accepted)
    session().ensure_client()


def test_a_worker_reads_the_config_serve_runs_after_a_rejected_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "unshackle.yaml"
    path.write_text("decryption: {concurrency: 3}", encoding="utf8")
    monkeypatch.setattr(config_module, "config_path", path)
    monkeypatch.setattr(config, "yaml_text", Config.from_yaml(path).yaml_text)
    path.write_text("decryption: {concurrency: 0}", encoding="utf8")
    assert serve_cmd.reload_config(web.Application(), no_key=True, serve_widevine=False, serve_playready=False) is False

    paths: dict[str, str] = {}
    env = job_channel.worker_env(tmp_path, paths)
    assert env is not None
    try:
        worker = subprocess.run(
            [sys.executable, "-c", "from unshackle.core.config import config; print(config.decryption_concurrency)"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        job_channel.remove_files(paths.values())
    assert (worker.returncode, worker.stdout.strip()) == (0, "3"), worker.stderr


# the shared slot


def test_no_limit_never_waits(temp_root: Path) -> None:
    all_in = threading.Barrier(6, timeout=5)

    def work(_: int) -> None:
        with processing_slot("decrypt", None):
            all_in.wait()  # breaks if any holder waits for another to leave

    run_threads(6, work)


def test_an_unlimited_holder_holds_back_a_new_limit(temp_root: Path) -> None:
    """After a reload sets a limit of 1, a new job waits while a job started with no limit still decrypts."""
    with processing_slot("decrypt", None):
        assert waits_for_slot("decrypt", 1)


def test_a_limited_holder_holds_back_a_new_unlimited_job(temp_root: Path) -> None:
    """After a reload drops the limit of 1, a new job still waits for the job that holds the old slot."""
    with processing_slot("decrypt", 1):
        assert waits_for_slot("decrypt", None)


def test_slots_cap_threads_of_one_process(temp_root: Path) -> None:
    gauge = Gauge()

    def work(_: int) -> None:
        with processing_slot("mux", 2), gauge.hold():
            pass

    run_threads(8, work)
    assert gauge.peak == 2


def test_a_slot_is_released_when_its_block_raises(temp_root: Path) -> None:
    with pytest.raises(RuntimeError), processing_slot("mux", 1):
        raise RuntimeError("mux failed")
    with processing_slot("mux", 1):
        pass


def test_task_dirs_share_the_slots_of_their_temp_root(temp_root: Path) -> None:
    with task_temp_dir("a"):
        with processing_slot("mux", 1):
            config.directories.temp = temp_root / "task_b"
            try:
                held = threading.Event()

                def other_job() -> None:
                    with processing_slot("mux", 1):
                        held.set()

                thread = threading.Thread(target=other_job)
                thread.start()
                assert not held.wait(0.3), "a second job took the only slot"
            finally:
                config.directories.temp = temp_root / "task_a"
        thread.join(5)
        assert held.is_set()


def test_finished_claims_leave_no_waiter_files(temp_root: Path) -> None:
    def take(_: int) -> None:
        with processing_slot("mux", 2):
            pass

    for _ in range(4):
        run_threads(1, take)
    assert list((temp_root / "slots").glob("mux-want-*.lock")) == []


def waits_for_slot(kind: str, limit: int | None) -> bool:
    """Whether a new holder of ``limit`` still waits for a slot after 0.3 seconds; it then takes one and leaves."""
    got = threading.Event()

    def take() -> None:
        with processing_slot(kind, limit):
            got.set()

    thread = threading.Thread(target=take, daemon=True)
    thread.start()
    return not got.wait(0.3)


def test_a_lowered_limit_counts_holders_of_the_old_limit(temp_root: Path) -> None:
    """After a reload drops the limit from 4 to 1, a new job waits while any old job still merges."""
    with ExitStack() as first, ExitStack() as second:
        first.enter_context(processing_slot("mux", 4))
        second.enter_context(processing_slot("mux", 4))
        first.close()  # the old jobs now hold only a later slot
        assert waits_for_slot("mux", 1)


def test_a_holder_of_a_lower_limit_holds_back_the_old_limit(temp_root: Path) -> None:
    with processing_slot("mux", 1):
        assert waits_for_slot("mux", 4)
    with processing_slot("mux", 2):
        assert not waits_for_slot("mux", 4)


def hold_slot_in_job(temp_dir: str, limit: int, log: str) -> None:
    """One serve job process: hold a mux slot from its own task dir and record when."""
    config.directories.temp = Path(temp_dir)
    with processing_slot("mux", limit):
        start = time.time()
        time.sleep(0.3)
        end = time.time()
    Path(log).write_text(f"{start} {end}")


@pytest.mark.skipif(sys.platform == "win32", reason="spawned children re-import the test package")
def test_slots_cap_separate_job_processes(temp_root: Path, tmp_path: Path) -> None:
    limit, jobs = 2, 5
    spawn = multiprocessing.get_context("spawn")
    logs = [tmp_path / f"job{i}.log" for i in range(jobs)]
    processes = [
        spawn.Process(target=hold_slot_in_job, args=(str(temp_root / f"task_job{i}"), limit, str(log)))
        for i, log in enumerate(logs)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(60)
        assert process.exitcode == 0

    spans = [tuple(map(float, log.read_text().split())) for log in logs]
    edges = sorted([(start, 1) for start, _ in spans] + [(end, -1) for _, end in spans])
    running = peak = 0
    for _, step in edges:
        running += step
        peak = max(peak, running)
    assert peak <= limit


@pytest.mark.skipif(sys.platform == "win32", reason="spawned children re-import the test package")
def test_the_next_claim_removes_the_waiter_file_of_a_killed_job(temp_root: Path, tmp_path: Path) -> None:
    slots = temp_root / "slots"
    with processing_slot("mux", 1):
        job = multiprocessing.get_context("spawn").Process(
            target=hold_slot_in_job, args=(str(temp_root / "task_job"), 1, str(tmp_path / "job.log"))
        )
        job.start()
        deadline = time.monotonic() + 30
        while not list(slots.glob(f"mux-want-1-{job.pid}-*.lock")):
            assert time.monotonic() < deadline, "the job never waited for the slot"
            time.sleep(0.05)
        job.kill()
        job.join(10)
    with processing_slot("mux", 1):
        pass
    assert list(slots.glob("mux-want-*.lock")) == []


# decryptions at once


class FakeDRM:
    content_keys: dict = {}
    kids: list = []

    def mp4decrypt_key_args(self, track_ids: object = ()) -> list[str]:
        return ["--key", "1:2"]


def counting_subprocess_run(gauge: Gauge) -> Callable[..., Any]:
    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        with gauge.hold():
            Path(cmd[-1]).write_bytes(b"clear")
        empty = "" if kwargs.get("text") else b""
        return subprocess.CompletedProcess(cmd, 0, empty, empty)

    return run


def test_segment_decryption_honours_decryption_concurrency(
    temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gauge = Gauge()
    monkeypatch.setattr(binaries, "Mp4decrypt", Path("mp4decrypt"))
    monkeypatch.setattr(config, "decryption_concurrency", 2)
    monkeypatch.setattr("subprocess.run", counting_subprocess_run(gauge))

    decrypter = SegmentDecrypter(FakeDRM(), b"init", tmp_path / "work", workers=8)
    for i in range(8):
        segment = tmp_path / f"{i}.mp4"
        segment.write_bytes(b"enc")
        decrypter.submit(segment, tmp_path / f"{i}.clear.mp4")
    decrypter.finish()

    assert gauge.peak == 2


@pytest.mark.parametrize("limit, expected", [(1, 1), (None, 4)])
def test_whole_file_decryption_honours_decryption_concurrency(
    temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int | None, expected: int
) -> None:
    gauge = Gauge()
    monkeypatch.setattr(binaries, "Mp4decrypt", Path("mp4decrypt"))
    monkeypatch.setattr(config, "decryption_concurrency", limit)
    monkeypatch.setattr("subprocess.run", counting_subprocess_run(gauge))

    def decrypt(i: int) -> None:
        track = tmp_path / f"track{i}.mp4"
        track.write_bytes(b"enc")
        decrypters.mp4decrypt(track, lambda kids: [])
        assert track.read_bytes() == b"clear"

    run_threads(4, decrypt)
    assert gauge.peak == expected


# merges at once


def test_muxes_of_one_title_honour_muxing_concurrency(temp_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gauge = Gauge()
    monkeypatch.setattr(config, "muxing", {"concurrency": 2})

    def fake_mux(self: Tracks, title: str, *args: Any, **kwargs: Any) -> tuple[Path, int, list[str]]:
        with gauge.hold():
            return Path(f"{title}.mkv"), 0, []

    monkeypatch.setattr(Tracks, "_mux", fake_mux)
    run_threads(6, lambda i: Tracks().mux(f"title{i}"))
    assert gauge.peak == 2


def start_dl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run dl's setup for EXAMPLE, which merges ``services.EXAMPLE`` into the config."""
    from unshackle.core.services import Services

    monkeypatch.setattr(config, "key_vaults", [])
    monkeypatch.setattr(config, "output_template", {"movies": "{title}"})
    monkeypatch.setattr(DL, "get_cdm", lambda self, *a, **k: None)
    monkeypatch.setattr(Services, "get_path", staticmethod(lambda tag: tmp_path))
    monkeypatch.setattr(DL.cli, "_result_callback", DL.cli._result_callback)
    ctx = click.Context(DL.cli)
    ctx.invoked_subcommand = "EXAMPLE"
    ctx.params["remote"] = False
    DL(ctx=ctx, no_proxy=True, proxy=None, proxy_providers=[])


@pytest.mark.usefixtures("example_service")
def test_a_service_muxing_concurrency_overrides_the_global_one(
    temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "muxing", {"concurrency": 4})
    monkeypatch.setattr(config, "services", {"EXAMPLE": {"muxing": {"concurrency": 1}}})
    start_dl(monkeypatch, tmp_path)
    gauge = Gauge()

    def fake_mux(self: Tracks, title: str, *args: Any, **kwargs: Any) -> tuple[Path, int, list[str]]:
        with gauge.hold():
            return Path(f"{title}.mkv"), 0, []

    monkeypatch.setattr(Tracks, "_mux", fake_mux)
    run_threads(6, lambda i: Tracks().mux(f"title{i}"))
    assert gauge.peak == 1


@pytest.mark.usefixtures("example_service")
def test_a_bad_service_muxing_concurrency_stops_dl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "muxing", {})
    monkeypatch.setattr(config, "services", {"EXAMPLE": {"muxing": {"concurrency": 0}}})
    with pytest.raises(SystemExit, match="muxing.concurrency must be a positive whole number, not 0"):
        start_dl(monkeypatch, tmp_path)


def test_samples_honour_muxing_concurrency(temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gauge = Gauge()
    monkeypatch.setattr(config, "muxing", {"concurrency": 2})
    monkeypatch.setattr(binaries, "MKVToolNix", Path("mkvmerge"))

    def fake_mkvmerge(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        with gauge.hold():
            return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_mkvmerge)
    runner = DL.__new__(DL)
    runner.log = logging.getLogger("download")
    media_info = SimpleNamespace(general_tracks=[SimpleNamespace(duration=600_000)])

    def sample(i: int) -> None:
        folder = tmp_path / f"title{i}"
        folder.mkdir()
        runner.write_sample(folder / "Film.mkv", SimpleNamespace(), media_info)

    run_threads(6, sample)
    assert gauge.peak == 2


# a cancelled worker

CANCELLED_WORKER = """
import subprocess
import sys
from pathlib import Path

from unshackle.core.config import config
from unshackle.core.temp import processing_slot

config.directories.temp = Path({temp!r})
with processing_slot("decrypt", 1):
    tool = subprocess.Popen({tool!r}, **{tool_kwargs})  # stands in for mp4decrypt
    Path({pid_file!r}).write_text(str(tool.pid))
    tool.wait()
"""

TOOLS = [
    pytest.param(["sleep", "60"], "{}", id="holds-the-worker-output"),
    # ignored signals survive exec; its own output lets the worker's pipes close when the worker dies
    pytest.param(["sh", "-c", "trap '' TERM; exec sleep 60"], "dict(stdout=subprocess.DEVNULL)", id="ignores-sigterm"),
]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def start_fake_worker(
    temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: list[str], tool_kwargs: str
) -> tuple[DownloadQueueManager, Any, asyncio.Task[Any], int]:
    """Run a job whose worker holds the decryption slot of 1 while its tool runs; return the tool's pid."""
    pid_file = tmp_path / "tool.pid"
    worker = tmp_path / "worker.py"
    script = CANCELLED_WORKER.format(temp=str(temp_root), pid_file=str(pid_file), tool=tool, tool_kwargs=tool_kwargs)
    worker.write_text(script, encoding="utf-8")
    spawn = asyncio.create_subprocess_exec

    async def spawn_fake_worker(executable: str, *args: str, **kwargs: Any) -> Any:
        return await spawn(executable, str(worker), *args[2:], **kwargs)

    monkeypatch.setattr(job_channel.asyncio, "create_subprocess_exec", spawn_fake_worker)
    manager = DownloadQueueManager(max_concurrent_downloads=1, job_retention_hours=24)
    job = manager.create_job("EXAMPLE", "t")
    job.status = JobStatus.DOWNLOADING
    run = asyncio.create_task(manager.run_download_async(job))
    for _ in range(200):
        if pid_file.exists() and pid_file.read_text():
            break
        await asyncio.sleep(0.05)
    return manager, job, run, int(pid_file.read_text())


@pytest.mark.skipif(sys.platform == "win32", reason="serve job workers are POSIX processes")
@pytest.mark.parametrize("tool, tool_kwargs", TOOLS)
@pytest.mark.parametrize("queued", [True, False], ids=["cancel-cancels-the-run", "run-sees-the-cancel"])
async def test_cancelling_a_worker_stops_its_native_tool_with_its_slot(
    temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: list[str], tool_kwargs: str, queued: bool
) -> None:
    manager, job, run, tool_pid = await start_fake_worker(temp_root, tmp_path, monkeypatch, tool, tool_kwargs)
    if queued:  # as the queue runs it, so cancel_job cancels the run as well as signalling the worker
        manager._active_downloads[job.job_id] = run
    try:
        assert manager.cancel_job(job.job_id)
        # the worker either dies first or sees the cancel first, and the run fails either way
        done, _ = await asyncio.wait({run}, timeout=20)
        assert run in done and (run.cancelled() or run.exception() is not None)
        with processing_slot("decrypt", 1):
            assert await dies(tool_pid), "mp4decrypt outlived the worker and its decryption slot"
    finally:
        with suppress(ProcessLookupError):
            os.kill(tool_pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform == "win32", reason="serve job workers are POSIX processes")
@pytest.mark.parametrize("queued", [True, False], ids=["cancel-cancels-the-run", "run-sees-the-cancel"])
async def test_no_job_takes_a_cancelled_workers_slot_while_its_native_tool_runs(
    temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queued: bool
) -> None:
    """A tool that ignores SIGTERM and holds the worker's output open dies as soon as the worker frees its slot."""
    tool = ["sh", "-c", "trap '' TERM; exec sleep 60"]
    manager, job, run, tool_pid = await start_fake_worker(temp_root, tmp_path, monkeypatch, tool, "{}")
    if queued:
        manager._active_downloads[job.job_id] = run

    def next_job_runs_alone() -> bool:
        with processing_slot("decrypt", 1):
            deadline = time.monotonic() + 0.5  # the kill, and the reap of the orphaned tool
            while alive(tool_pid):
                if time.monotonic() > deadline:
                    return False
                time.sleep(0.01)
            return True

    try:
        assert manager.cancel_job(job.job_id)
        assert await asyncio.to_thread(next_job_runs_alone), "a second job took the slot while mp4decrypt ran"
        done, _ = await asyncio.wait({run}, timeout=20)
        assert run in done
    finally:
        with suppress(ProcessLookupError):
            os.kill(tool_pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform == "win32", reason="serve job workers are POSIX processes")
async def test_shutdown_stops_a_native_tool_that_ignores_sigterm(
    temp_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, _, run, tool_pid = await start_fake_worker(temp_root, tmp_path, monkeypatch, *TOOLS[1].values)
    try:
        await asyncio.wait_for(manager.shutdown(), timeout=20)
        assert await dies(tool_pid), "mp4decrypt outlived the server shutdown"
    finally:
        with suppress(BaseException):
            await asyncio.wait_for(run, timeout=10)
        with suppress(ProcessLookupError):
            os.kill(tool_pid, signal.SIGKILL)


async def dies(pid: int) -> bool:
    for _ in range(40):
        if not alive(pid):
            return True
        await asyncio.sleep(0.05)
    return False


# download part timeout


class Stop(Exception):
    """Ends a request once its timeout is recorded."""


class RecordingSession(requests.Session):
    """A requests.Session that records each GET's kwargs and serves a short 200.

    The record is on the class: no_retry_session copies the session, and a copy keeps only __attrs__.
    """

    calls: list[dict[str, Any]] = []

    def get(self, url: str | bytes, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        self.calls.append(kwargs)
        response = requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO(b"body")
        response.headers["Content-Length"] = "4"
        return response


@pytest.mark.parametrize(
    "network, expected",
    [
        pytest.param({"connect_timeout": 3, "read_timeout": 7}, (3, 7), id="configured"),
        pytest.param({}, (dl.CONNECT_TIMEOUT, dl.READ_TIMEOUT), id="unset"),
    ],
)
def test_requests_segment_download_uses_the_network_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, network: dict, expected: tuple[float, float]
) -> None:
    monkeypatch.setattr(config, "network", network)
    monkeypatch.setattr(RecordingSession, "calls", [])
    session = RecordingSession()
    list(dl.download(url="http://127.0.0.1:1/a", save_path=tmp_path / "a.bin", session=session))
    dl.probe_ranged("http://127.0.0.1:1/a", session)
    assert [call["timeout"] for call in session.calls] == [expected, expected]


def test_service_session_uses_the_network_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "network", {"connect_timeout": 4, "read_timeout": 90})
    seen: list[Any] = []

    def record(self: HTTPAdapter, request: object, **kwargs: Any) -> None:
        seen.append(kwargs["timeout"])
        raise Stop

    monkeypatch.setattr(HTTPAdapter, "send", record)
    session = Service.get_session()
    with pytest.raises(Stop):
        session.get("https://example.invalid/")
    with pytest.raises(Stop):
        session.send(session.prepare_request(requests.Request("GET", "https://example.invalid/")))
    assert seen == [(4, 90), (4, 90)]


def test_service_session_timeout_defaults_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.session import CONNECT_TIMEOUT, READ_TIMEOUT

    monkeypatch.setattr(config, "network", {})
    seen: list[Any] = []

    def record(self: HTTPAdapter, request: object, **kwargs: Any) -> None:
        seen.append(kwargs["timeout"])
        raise Stop

    monkeypatch.setattr(HTTPAdapter, "send", record)
    with pytest.raises(Stop):
        TimeoutHTTPAdapter().send(requests.Request("GET", "https://example.invalid/").prepare())
    assert seen == [(CONNECT_TIMEOUT, READ_TIMEOUT)]


@pytest.mark.parametrize("make", [lambda: direct_session(requests.Session()), run_proxy.fallback_session])
def test_core_requests_sessions_use_the_network_timeouts(
    monkeypatch: pytest.MonkeyPatch, make: Callable[[], requests.Session]
) -> None:
    monkeypatch.setattr(config, "network", {"connect_timeout": 4, "read_timeout": 90})
    seen: list[Any] = []

    def record(self: HTTPAdapter, request: object, **kwargs: Any) -> None:
        seen.append(kwargs["timeout"])
        raise Stop

    monkeypatch.setattr(HTTPAdapter, "send", record)
    session = make()
    for url in ("https://example.invalid/", "http://example.invalid/"):
        with pytest.raises(Stop):
            session.get(url)
    with pytest.raises(Stop):
        session.head("https://example.invalid/", timeout=7)
    assert seen == [(4, 90), (4, 90), 7]
