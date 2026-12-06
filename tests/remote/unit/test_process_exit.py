"""The end of a download worker whose parent is gone."""

from __future__ import annotations

import json
import signal
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from tests.remote.process import posix, run, wait_line  # noqa: F401
from tests.remote.unit.test_session_lifetime import DEADLINE
from unshackle.core.api.job_channel import JobPayload

pytestmark = [pytest.mark.unit, pytest.mark.process]


@posix
def test_a_worker_whose_parent_is_gone_ends_its_remote_sessions_and_exits(
    run: Callable[..., Any],  # noqa: F811
    tmp_path: Path,
) -> None:
    """The parent's end closes the worker's stdin. The worker stops as on SIGTERM: it does not linger, nor skip the end."""
    script = """
import sys, time
from unshackle.core import process_exit
from unshackle.core.api import download_worker

def perform(*args, progress_callback, **kwargs):
    process_exit.ends.add(lambda: print("session ended", flush=True))
    print("ready", flush=True)
    time.sleep(120)

download_worker.perform_download = perform
sys.exit(download_worker.main(sys.argv))
"""
    files = [tmp_path / name for name in ("payload", "result", "progress")]
    payload = JobPayload("job", "EXAMPLE", "example-1", {"remote": "test"})
    files[0].write_text(json.dumps(asdict(payload)), encoding="utf-8")
    process = run("-c", script, *map(str, files), stdin=subprocess.PIPE)
    wait_line(process, "ready")
    assert process.stdin is not None and process.stdout is not None
    process.stdin.close()
    # not communicate(): before Python 3.13 it flushes the stdin this closed and raises ValueError
    returncode = process.wait(DEADLINE)  # the few lines it prints fit the pipe
    output = process.stdout.read()
    assert returncode == 128 + signal.SIGTERM, output
    assert "session ended" in output
