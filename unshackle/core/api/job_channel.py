"""The edge between a REST download job and its worker process: payload, progress, prompt answers and result.

The parent spawns the worker with a payload file, a result file and a progress file, and writes prompt
answers to the worker's stdin. Both sides read and write these channels only through this module.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from filelock import FileLock

from unshackle.core import process_exit
from unshackle.core.approval import ApprovalNotice
from unshackle.core.authentication import AuthenticationObservation
from unshackle.core.config import WORKER_CONFIG_ENV, config
from unshackle.core.temp import LOCK_NAME, claim

log = logging.getLogger("job_channel")

ProgressSink = Callable[[dict[str, Any]], None]
JOB_DIR_PREFIX = "unshackle_api_job_"
EXIT_POLL = 0.005
"""How often ``WorkerProcess.reap`` looks for the worker's exit: the longest a tool can outlive the worker's slot."""
WORKER_STDERR_LIMIT = 64 * 1024
"""The bytes of each output stream of a worker that the server keeps: the end, where the error is."""


@dataclass(kw_only=True)
class JobProgress:
    """The progress a worker reports and a job shows; ``DownloadJob`` holds the same fields.

    One presence rule for each field: a field in an update replaces the value, ``0`` too, so a ``total_tracks``
    of 0 lands, and ``None`` too for a field that is not a number. A field not in the update keeps its value.
    """

    progress: float = 0.0
    phase: str | None = None
    title: str | None = None
    current_title: str | None = None
    completed_tracks: int = 0
    total_tracks: int = 0
    active_tracks: list[str] = field(default_factory=list)
    track_progress: list[dict[str, Any]] = field(default_factory=list)
    segments_done: float = 0.0
    segments_total: float = 0.0
    speed: str | None = None
    input_prompt: str | None = None
    notice: str | None = None
    qr: str | None = None
    # the device approval the worker waits on (ApprovalNotice.to_dict()); only the job's owner sees it
    approval: dict[str, str] | None = None
    # the redacted login lifecycle state (AuthenticationObservation.to_dict()); only the job's owner sees it
    authentication: dict[str, Any] | None = None
    skipped_subtitles: list[dict[str, Any]] = field(default_factory=list)
    skipped_titles: list[dict[str, Any]] = field(default_factory=list)
    already_present: list[dict[str, Any]] = field(default_factory=list)
    output_files: list[str] = field(default_factory=list)


PROGRESS_FIELDS = tuple(f.name for f in fields(JobProgress))
_FIELD_SET = frozenset(PROGRESS_FIELDS)
_NUMBER_FIELDS: dict[str, Callable[[Any], Any]] = {
    f.name: type(f.default) for f in fields(JobProgress) if type(f.default) in (int, float)
}


def apply_progress(target: JobProgress, update: dict[str, Any]) -> bool:
    """Apply ``update`` to ``target`` and tell whether a field changed.

    A name that is not a ``JobProgress`` field or a number field with a bad value raises ``ValueError`` and
    changes nothing.
    """
    if not isinstance(update, dict):
        raise ValueError(f"Job progress update is a {type(update).__name__}, not an object")
    unknown = update.keys() - _FIELD_SET
    if unknown:
        raise ValueError(f"Unknown job progress key(s): {', '.join(sorted(unknown))}")
    values = dict(update)
    if values.get("approval") is not None:
        try:
            values["approval"] = ApprovalNotice.from_dict(values["approval"]).to_dict()
        except (TypeError, ValueError):
            # never echo the value: it is the approval
            raise ValueError("Bad job progress value for approval") from None
    if values.get("authentication") is not None:
        try:
            values["authentication"] = AuthenticationObservation.from_dict(values["authentication"]).to_dict()
        except (TypeError, ValueError):
            raise ValueError("Bad job progress value for authentication") from None
    for name, cast in _NUMBER_FIELDS.items():
        if name in values:
            try:
                values[name] = cast(values[name])
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"Bad job progress value for {name}: {values[name]!r}") from None
    changed = False
    for name, value in values.items():
        if value != getattr(target, name):
            setattr(target, name, value)
            changed = True
    return changed


_replace_lock = threading.Lock()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write the payload with an atomic replace, because the other process reads this file during the write.

    Each call gets its own temp name, so two threads writing this destination cannot replace away
    the temp file the other is about to move.

    Windows denies the replace while another thread or the parent holds the destination open. The
    lock removes the in-process contention; the retry covers the parent process.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        # owner-only: a progress record can hold a device approval
        with open(tmp, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as handle:
            json.dump(payload, handle)
        with _replace_lock:
            for attempt in range(10):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.02 * (attempt + 1))
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


class ProgressFile:
    """The worker's progress sink: it merges each update into one ``JobProgress`` and writes the whole record."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.state = JobProgress()
        self._lock = threading.Lock()
        self._discarded = False

    def __call__(self, update: dict[str, Any]) -> None:
        """Write the record with ``update`` applied; it logs and drops a bad update and never raises.

        A worker that stops writes nothing: the parent has removed the file of a cancelled job.
        """
        if process_exit.stopping():
            return
        try:
            with self._lock:
                if self._discarded:
                    return
                state = replace(self.state)
                if apply_progress(state, update):
                    write_json(self.path, vars(state))
                    self.state = state
        except Exception as e:  # noqa: BLE001 - a progress write must never fail the download
            log.error(f"Failed to write progress update: {e}")

    def discard(self) -> None:
        """Remove the record and the job dir it is in, after a write in flight, and write nothing more.

        A worker that outlives its parent calls it, so the job leaves no device approval behind.
        """
        with self._lock:
            self._discarded = True
            if self.path.parent.name.startswith(JOB_DIR_PREFIX):
                shutil.rmtree(self.path.parent, ignore_errors=True)
            else:
                remove_files([str(self.path)])


@dataclass
class JobPayload:
    """What the parent gives a worker to start a job."""

    job_id: str
    service: str
    title_id: str
    parameters: dict[str, Any] = field(default_factory=dict)
    speed_limit: float | None = None
    archive_scope: str = "api-unowned"

    @classmethod
    def read(cls, path: Path) -> JobPayload:
        return _load(cls, json.loads(path.read_text(encoding="utf-8")))


@dataclass
class WorkerResult:
    """What a worker reports when it ends; ``status`` is ``success`` or ``error``."""

    status: str
    output_files: list[str] = field(default_factory=list)
    message: str | None = None
    error_details: str | None = None
    error_code: str | None = None
    traceback: str | None = None


_Record = TypeVar("_Record", "JobPayload", "WorkerResult")


def _load(cls: type[_Record], data: dict[str, Any]) -> _Record:
    """A record from its JSON object; it ignores the keys that are not fields."""
    return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


def write_result(path: Path, result: WorkerResult) -> None:
    write_json(path, asdict(result))


def encode_answer(text: str) -> bytes:
    """One prompt answer as one JSON line, so an answer can hold a newline."""
    return (json.dumps(text) + "\n").encode("utf-8")


def encode_speed_limit(rate: float | None) -> bytes:
    """A live speed limit for the worker, as one JSON object line; an answer line is always a JSON string."""
    return (json.dumps({"speed_limit": rate}) + "\n").encode("utf-8")


def decode_answer(line: bytes) -> Any:
    """A prompt answer (a string) or a live speed limit (an object) that the parent wrote to the worker's stdin."""
    return json.loads(line.decode("utf-8", errors="replace"))


def job_temp_root() -> Path:
    """The owner-only dir that holds each job's private dir."""
    from unshackle.core.config import config

    root = config.directories.temp / "api_jobs"
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"Job temp path must be a private directory: {root}")
    root.chmod(0o700)
    return root


def _setup_lock() -> FileLock:
    """Held while a job dir is made or swept, so a sweep never takes a job dir before its lock is held."""
    return FileLock(job_temp_root() / ".setup.lock")


def create_job_dir(job_id: str) -> tuple[Path, int]:
    """Make a job's owner-only dir and hold its lock; the worker gets the lock's fd too, so a sweep keeps the
    dir while either process lives."""
    with _setup_lock():
        directory = Path(tempfile.mkdtemp(prefix=f"{JOB_DIR_PREFIX}{job_id}_", dir=job_temp_root()))
        lock_fd = os.open(directory / LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
    return directory, lock_fd


def sweep_job_dirs() -> None:
    """Remove the job dirs whose parent and worker are both gone: their files can hold a device approval."""
    with _setup_lock():
        for directory in job_temp_root().glob(f"{JOB_DIR_PREFIX}*"):
            if directory.is_symlink() or not directory.is_dir():
                continue
            with claim(directory) as free:
                if free:
                    shutil.rmtree(directory, ignore_errors=True)


class WorkerProcess:
    """One job's worker subprocess: its files, its answer pipe and its exit."""

    def __init__(
        self,
        job_id: str,
        process: asyncio.subprocess.Process,
        paths: dict[str, str],
        directory: Path | None = None,
        lock_fd: int = -1,
    ) -> None:
        self.job_id = job_id
        self.process = process
        self.paths = paths
        self.directory = directory
        self.lock_fd = lock_fd
        self._output: asyncio.Task[tuple[bytes, bytes]] | None = None
        self._progress_stat: tuple[int, int] | None = None

    @classmethod
    async def spawn(cls, payload: JobPayload) -> WorkerProcess:
        """Write the payload and start ``python -m unshackle.core.api.download_worker`` on it."""
        paths: dict[str, str] = {}
        # another serve's sweep can hold the setup lock: wait for it in a thread, not on the event loop
        setup = asyncio.ensure_future(asyncio.to_thread(create_job_dir, payload.job_id))
        try:
            directory, lock_fd = await asyncio.shield(setup)
        except asyncio.CancelledError:
            # the thread still makes the dir, which would stay locked until serve exits
            setup.add_done_callback(_remove_made_job_dir)
            raise
        try:
            for name in ("payload", "result", "progress"):
                fd, paths[name] = tempfile.mkstemp(dir=directory, suffix=f"_{name}.json")
                os.close(fd)
            Path(paths["payload"]).write_text(json.dumps(asdict(payload)), encoding="utf-8")
            env = worker_env(directory, paths)
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "unshackle.core.api.download_worker",
                paths["payload"],
                paths["result"],
                paths["progress"],
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                pass_fds=(lock_fd,),
                env=env,
                start_new_session=True,  # its own process group, which terminate() and kill() stop as one
            )
        except BaseException:
            remove_job_dir(directory, lock_fd)
            raise
        worker = cls(payload.job_id, process, paths, directory, lock_fd)
        worker._output = asyncio.create_task(worker._collect())
        return worker

    async def _collect(self) -> tuple[bytes, bytes]:
        """Collect the tail of the worker's output; unlike communicate(), leave stdin open for prompt answers."""
        assert self.process.stdout is not None and self.process.stderr is not None
        out, err, _ = await asyncio.gather(tail(self.process.stdout), tail(self.process.stderr), self.process.wait())
        return out, err

    async def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the worker to exit; True when it has exited."""
        assert self._output is not None
        done, _ = await asyncio.wait({self._output}, timeout=timeout)
        return bool(done)

    @property
    def returncode(self) -> int | None:
        return self.process.returncode

    def output(self) -> tuple[str, str]:
        """The stdout and stderr of a worker that has exited."""
        assert self._output is not None
        out, err = self._output.result()
        return out.decode("utf-8", errors="ignore"), err.decode("utf-8", errors="ignore")

    def read_progress(self) -> dict[str, Any] | None:
        """The progress record the worker wrote since the last read; None when the file did not change."""
        path = self.paths["progress"]
        stat = os.stat(path)
        key = (stat.st_mtime_ns, stat.st_size)
        if key == self._progress_stat:
            return None
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        self._progress_stat = key
        return data

    def answer(self, text: str) -> bool:
        """Write one prompt answer to the worker's stdin; False when the worker has no stdin."""
        if self.process.stdin is None:
            return False
        self.process.stdin.write(encode_answer(text))
        return True

    def set_speed_limit(self, rate: float | None) -> bool:
        """Send the worker a new speed limit in bytes/sec, ``None`` to uncap; False when the worker has no stdin."""
        if self.process.stdin is None or self.process.stdin.is_closing():
            return False
        self.process.stdin.write(encode_speed_limit(rate))
        return True

    def terminate(self) -> bool:
        """Ask the worker and the tools it runs to stop; False when none of them is left."""
        return self._signal(signal.SIGTERM)

    def kill(self) -> None:
        """Kill the worker and the tools it runs, a tool that ignored SIGTERM too."""
        self._signal(getattr(signal, "SIGKILL", signal.SIGTERM))

    def _signal(self, sig: int) -> bool:
        """Send ``sig`` to the worker and the native tools it runs, such as mp4decrypt and mkvmerge.

        The worker leads its own process group, so a tool dies with the worker instead of running on past
        the processing slot that the worker's death frees. The OS keeps the group id from reuse until its
        last member exits, so this reaches a tool that ignored SIGTERM after the worker is reaped.
        """
        try:
            if sys.platform == "win32":
                self.process.send_signal(sig)
            else:
                os.killpg(self.process.pid, sig)
        except (ProcessLookupError, PermissionError):  # the group is gone, or only zombies are left
            return False
        return True

    async def stop(self, grace: float = 5) -> None:
        """Terminate the worker, wait up to ``grace`` seconds for it, then kill what is left of its group."""
        self.terminate()
        await self.reap(grace)

    async def reap(self, grace: float = 5) -> None:
        """Wait up to ``grace`` seconds for a signalled worker to finish its cleanup, then kill what is left of its
        group."""
        # not process.wait(): before Python 3.14 a wait begun before the exit also waits for the worker's pipes,
        # which a tool that ignored SIGTERM holds open after the worker's exit has freed its slot
        deadline = time.monotonic() + grace
        while self.process.returncode is None and time.monotonic() < deadline:
            await asyncio.sleep(EXIT_POLL)
        if self.process.returncode is None:
            log.warning(f"Worker process for job {self.job_id} did not exit, killing")
        self.kill()
        await self.process.wait()

    async def result(self) -> WorkerResult | None:
        """The result the worker wrote; None when the file is missing, empty or not a result."""
        for attempt in range(5):
            try:
                with open(self.paths["result"], encoding="utf-8") as handle:
                    text = handle.read()
                # mkstemp makes the file empty; a worker that dies before its result leaves it so.
                data = json.loads(text) if text.strip() else None
            except FileNotFoundError:
                log.error(f"Result file missing for job {self.job_id}")
            except PermissionError as exc:
                log.debug(f"Result file for job {self.job_id} denied, retrying: {exc}")
                await asyncio.sleep(0.02 * (attempt + 1))
                continue
            except json.JSONDecodeError as exc:
                log.error(f"Failed to parse worker result for job {self.job_id}: {exc}")
            else:
                if isinstance(data, dict) and "status" in data:
                    return _load(WorkerResult, data)
            return None
        return None

    async def close(self) -> None:
        """Stop collecting the worker's output and remove its files."""
        if self._output is not None and not self._output.done():
            self._output.cancel()
            with suppress(asyncio.CancelledError):
                await self._output
        remove_files(self.paths.values())
        if self.directory is not None:
            remove_job_dir(self.directory, self.lock_fd)
            self.directory, self.lock_fd = None, -1


async def tail(stream: asyncio.StreamReader, limit: int = WORKER_STDERR_LIMIT) -> bytes:
    """Read *stream* to its end as it comes, and keep only its last *limit* bytes, however much the worker writes."""
    kept = bytearray()
    while chunk := await stream.read(limit):
        kept += chunk
        del kept[:-limit]
    return bytes(kept)


def worker_env(directory: Path, paths: dict[str, str]) -> dict[str, str] | None:
    """The environment for a job worker: the config serve runs, copied to ``paths["config"]``, or None to inherit.

    A worker reads its config when it starts, so it would otherwise read a file that a reload rejected.
    """
    if config.yaml_text is None:
        return None
    # mkstemp makes the file 0600 and the job dir is swept after a crash: it holds credentials
    fd, paths["config"] = tempfile.mkstemp(dir=directory, suffix="_config.yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(config.yaml_text)
    return {**os.environ, WORKER_CONFIG_ENV: paths["config"]}


def remove_files(paths: Iterable[str]) -> None:
    """Remove each file and the temp files an atomic write left beside it."""
    for raw in paths:
        path = Path(raw)
        for candidate in (path, *path.parent.glob(f"{path.name}.*.tmp")):
            with suppress(OSError):
                candidate.unlink()


def remove_job_dir(directory: Path, lock_fd: int) -> None:
    with _setup_lock():
        if lock_fd >= 0:
            os.close(lock_fd)
        shutil.rmtree(directory, ignore_errors=True)


def _remove_made_job_dir(made: asyncio.Future[tuple[Path, int]]) -> None:
    if not made.cancelled() and made.exception() is None:
        remove_job_dir(*made.result())
