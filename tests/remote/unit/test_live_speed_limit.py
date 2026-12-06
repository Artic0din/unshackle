"""Live speed-limit changes in serve: the REST routes, the queue manager and the worker's stdin channel."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import os
import sys
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web

from unshackle.core.api import download_manager, download_worker
from unshackle.core.api.download_manager import DownloadJob, DownloadQueueManager, JobStatus
from unshackle.core.api.job_channel import WorkerProcess
from unshackle.core.api.routes import setup_routes
from unshackle.core.config import config
from unshackle.core.console import set_prompt_handler

requests_downloader = importlib.import_module("unshackle.core.downloaders.requests")

pytestmark = pytest.mark.unit

ADMIN = {"X-Secret-Key": "admin"}
BOSS = {"X-Secret-Key": "boss"}
USER = {"X-Secret-Key": "user"}


class FakeWorker:
    """Records each live speed limit the manager sends a running job."""

    def __init__(self) -> None:
        self.sent: list[float | None] = []

    def set_speed_limit(self, rate: float | None) -> bool:
        self.sent.append(rate)
        return True


def add_job(manager: DownloadQueueManager, job_id: str, status: JobStatus, worker: FakeWorker | None = None):
    job = DownloadJob(
        job_id=job_id,
        status=status,
        created_time=datetime.now(),
        service="EXAMPLE",
        title_id="t1",
        parameters={},
    )
    manager._jobs[job_id] = job
    if worker is not None:
        manager._workers[job_id] = worker  # type: ignore[assignment]
    return job


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> DownloadQueueManager:
    monkeypatch.setattr(
        config,
        "serve",
        {"api_secret": "admin", "users": {"user": {}, "boss": {"admin": True}}, "global_speed_limit": "8M"},
    )
    queue_manager = DownloadQueueManager(max_concurrent_downloads=4)
    monkeypatch.setattr(download_manager, "download_manager", queue_manager)
    return queue_manager


@pytest.fixture
async def client(aiohttp_client, manager):
    app = web.Application()
    app["config"] = {"users": {}}
    app["debug_api"] = False
    setup_routes(app)
    yield await aiohttp_client(app)
    manager._workers.clear()  # the app's shutdown would stop them: no process runs behind a FakeWorker


async def test_any_key_reads_the_global_limit_and_its_share(client) -> None:
    resp = await client.get("/api/speed-limit", headers=USER)
    assert resp.status == 200
    assert await resp.json() == {"global_speed_limit": 8_000_000.0, "job_speed_limit": 2_000_000.0}


@pytest.mark.parametrize(
    ("path", "body"),
    [("/api/speed-limit", {"speed_limit": "1M"}), ("/api/download/jobs/j1/speed-limit", {"speed_limit": "1M"})],
)
async def test_changing_a_limit_needs_an_admin_key(client, manager, path, body) -> None:
    worker = FakeWorker()
    add_job(manager, "j1", JobStatus.DOWNLOADING, worker)
    resp = await client.post(path, json=body, headers=USER)
    assert resp.status == 403
    assert (await resp.json())["error_code"] == "FORBIDDEN"
    assert worker.sent == []
    assert config.serve["global_speed_limit"] == "8M"
    for headers in (ADMIN, BOSS):
        assert (await client.post(path, json=body, headers=headers)).status == 200


@pytest.mark.parametrize(
    "raw",
    [
        '{"speed_limit": -1}',
        '{"speed_limit": -0.5}',
        '{"speed_limit": NaN}',
        '{"speed_limit": Infinity}',
        '{"speed_limit": -Infinity}',
        '{"speed_limit": 1e400}',
        '{"speed_limit": "fast"}',
        '{"speed_limit": "-5M"}',
        '{"speed_limit": "nan"}',
        '{"speed_limit": "inf"}',
        '{"speed_limit": true}',
        '{"speed_limit": [1]}',
        '{"speed_limit": {"rate": 1}}',
        "{}",
        "{not json",
        "[1]",
    ],
)
@pytest.mark.parametrize("path", ["/api/speed-limit", "/api/download/jobs/j1/speed-limit"])
async def test_an_invalid_limit_is_refused_with_400(client, manager, path, raw) -> None:
    worker = FakeWorker()
    job = add_job(manager, "j1", JobStatus.DOWNLOADING, worker)
    resp = await client.post(path, data=raw, headers={**ADMIN, "Content-Type": "application/json"})
    assert resp.status == 400, await resp.text()
    assert (await resp.json())["error_code"] in ("INVALID_INPUT", "INVALID_PARAMETERS")
    assert worker.sent == []
    assert job.own_speed_limit is False
    assert config.serve["global_speed_limit"] == "8M"


async def test_global_change_reaches_every_running_job_without_its_own_limit(client, manager) -> None:
    following, pinned, idle = FakeWorker(), FakeWorker(), FakeWorker()
    follow_job = add_job(manager, "follow", JobStatus.DOWNLOADING, following)
    pinned_job = add_job(manager, "pinned", JobStatus.DOWNLOADING, pinned)
    queued_job = add_job(manager, "queued", JobStatus.QUEUED)
    manager.set_job_speed_limit(pinned_job, 300_000.0)
    pinned.sent.clear()

    resp = await client.post("/api/speed-limit", json={"speed_limit": "20M"}, headers=ADMIN)
    assert resp.status == 200
    assert await resp.json() == {"global_speed_limit": 20_000_000.0, "job_speed_limit": 5_000_000.0}
    assert following.sent == [5_000_000.0]
    assert follow_job.speed_limit == 5_000_000.0
    assert pinned.sent == [] and pinned_job.speed_limit == 300_000.0
    assert queued_job.speed_limit is None and idle.sent == []

    detail = await (await client.get("/api/download/jobs/follow", headers=ADMIN)).json()
    assert detail["speed_limit"] == 5_000_000.0
    assert (await (await client.get("/api/speed-limit", headers=USER)).json())["global_speed_limit"] == 20_000_000.0
    assert manager.worker_speed_limit() == 5_000_000.0


@pytest.mark.parametrize("uncap", [0, None, "0", "off"])
async def test_global_uncap_sends_none(client, manager, uncap) -> None:
    worker = FakeWorker()
    job = add_job(manager, "j1", JobStatus.DOWNLOADING, worker)
    resp = await client.post("/api/speed-limit", json={"speed_limit": uncap}, headers=ADMIN)
    assert await resp.json() == {"global_speed_limit": None, "job_speed_limit": None}
    assert worker.sent == [None]
    assert job.speed_limit is None


async def test_job_limit_reaches_the_running_worker_and_is_kept(client, manager) -> None:
    worker = FakeWorker()
    job = add_job(manager, "j1", JobStatus.DOWNLOADING, worker)
    resp = await client.post("/api/download/jobs/j1/speed-limit", json={"speed_limit": 750_000}, headers=ADMIN)
    assert resp.status == 200
    assert await resp.json() == {"job_id": "j1", "speed_limit": 750_000.0}
    assert worker.sent == [750_000.0]
    assert job.own_speed_limit is True
    assert (await (await client.get("/api/download/jobs/j1", headers=ADMIN)).json())["speed_limit"] == 750_000.0

    await client.post("/api/speed-limit", json={"speed_limit": "40M"}, headers=ADMIN)
    assert worker.sent == [750_000.0]

    resp = await client.post("/api/download/jobs/j1/speed-limit", json={"speed_limit": None}, headers=ADMIN)
    assert await resp.json() == {"job_id": "j1", "speed_limit": None}
    assert worker.sent == [750_000.0, None]


async def test_job_limit_on_a_queued_job_is_used_at_spawn(client, manager) -> None:
    job = add_job(manager, "j1", JobStatus.QUEUED)
    resp = await client.post("/api/download/jobs/j1/speed-limit", json={"speed_limit": "3M"}, headers=ADMIN)
    assert resp.status == 200
    assert job.speed_limit == 3_000_000.0 and job.own_speed_limit


@pytest.mark.parametrize("status", [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED])
async def test_job_limit_on_a_finished_job_is_a_conflict(client, manager, status) -> None:
    add_job(manager, "j1", status)
    resp = await client.post("/api/download/jobs/j1/speed-limit", json={"speed_limit": "3M"}, headers=ADMIN)
    assert resp.status == 409
    assert (await resp.json())["error_code"] == "CONFLICT"


async def test_job_limit_on_an_unknown_job_is_404(client) -> None:
    resp = await client.post("/api/download/jobs/nope/speed-limit", json={"speed_limit": "3M"}, headers=ADMIN)
    assert resp.status == 404
    assert (await resp.json())["error_code"] == "JOB_NOT_FOUND"


async def test_the_downloading_event_carries_the_job_share(manager, monkeypatch: pytest.MonkeyPatch) -> None:
    """An SSE client reads the job's limit from the event that says it started, not from a later one."""
    events: list[tuple[str, JobStatus, float | None]] = []
    started = asyncio.Event()

    async def block(job: DownloadJob) -> None:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(manager, "publish", lambda job, event: events.append((event, job.status, job.speed_limit)))
    monkeypatch.setattr(manager, "execute_download", block)
    monkeypatch.setattr(download_manager, "record_job_history", lambda job: None)
    worker = asyncio.create_task(manager.download_worker("w"))
    try:
        manager.create_job("EXAMPLE", "t1")
        await asyncio.wait_for(started.wait(), timeout=10)
        assert ("status", JobStatus.DOWNLOADING, 2_000_000.0) in events
    finally:
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker


def test_dashboard_status_shows_the_limits(manager, monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.api import handlers

    status = handlers.dashboard_status()
    assert status["global_speed_limit"] == 8_000_000.0
    assert status["job_speed_limit"] == 2_000_000.0


def test_a_change_during_spawn_reaches_the_new_worker(manager, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker is not in _workers until its spawn returns; a change in that window must still reach it."""

    class Stop(Exception):
        pass

    worker = FakeWorker()

    async def wait(timeout: float) -> bool:
        raise Stop

    async def nothing() -> None:
        return None

    worker.wait = wait  # type: ignore[attr-defined]
    worker.close = nothing  # type: ignore[attr-defined]
    seen: dict[str, Any] = {}

    async def spawn(payload: Any) -> FakeWorker:
        seen["payload"] = payload.speed_limit
        manager.set_global_speed_limit(40_000_000.0)
        return worker

    monkeypatch.setattr(WorkerProcess, "spawn", spawn)
    job = add_job(manager, "j1", JobStatus.DOWNLOADING)
    with pytest.raises(Stop):
        asyncio.run(manager.run_download_async(job))
    assert seen["payload"] == 2_000_000.0
    assert worker.sent == [10_000_000.0]
    assert job.speed_limit == 10_000_000.0


def test_worker_process_writes_a_limit_line_the_worker_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parent to worker, end to end: WorkerProcess writes the line, relay_prompts' reader changes the live bucket."""
    written: list[bytes] = []
    stdin = SimpleNamespace(write=written.append, is_closing=lambda: False)
    parent = WorkerProcess("j1", SimpleNamespace(stdin=stdin), {})  # type: ignore[arg-type]

    requests_downloader.set_speed_limit(1_000_000.0)  # the job's startup share
    bucket = requests_downloader.speed_limiter
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: read_fd))
    download_worker.relay_prompts(lambda update: None)
    try:
        for rate in (250_000.0, None, 4_000_000.0):
            assert parent.set_speed_limit(rate)
            os.write(write_fd, written[-1])
            deadline = time.monotonic() + 2
            while bucket.rate != rate and time.monotonic() < deadline:
                time.sleep(0.01)
            assert bucket.rate == rate
        assert requests_downloader.speed_limiter is bucket
        requests_downloader.set_speed_limit(1_000_000.0)  # dl.result's startup call must not undo a live change
        assert bucket.rate == 4_000_000.0
    finally:
        set_prompt_handler(None)
        os.close(write_fd)


def test_worker_process_without_stdin_reports_false() -> None:
    assert not WorkerProcess("j1", SimpleNamespace(stdin=None), {}).set_speed_limit(1.0)  # type: ignore[arg-type]
