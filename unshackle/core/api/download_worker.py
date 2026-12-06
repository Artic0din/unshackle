"""Standalone job worker process entry point for executing download jobs."""

from __future__ import annotations

import io
import logging
import os
import queue
import signal
import sys
import threading
import traceback
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

from unshackle.core import process_exit
from unshackle.core import session as http_session
from unshackle.core.api.input_bridge import AUTH_INPUT_TIMEOUT
from unshackle.core.api.job_channel import (
    JobPayload,
    ProgressFile,
    ProgressSink,
    WorkerResult,
    decode_answer,
    write_result,
)
from unshackle.core.authentication import AuthenticationObservation, AuthenticationState
from unshackle.core.console import (
    set_approval_handler,
    set_authentication_handler,
    set_notice_handler,
    set_prompt_handler,
)
from unshackle.core.downloaders import format_speed, set_speed_limit
from unshackle.core.remote_protocol import APIErrorCode, coded

from .download_manager import perform_download

log = logging.getLogger("download_worker")

STOP_DEADLINE = 4.0
"""Shorter than the grace of ``WorkerProcess.stop``."""


def relay_prompts(progress_callback: ProgressSink, on_parent_close: Callable[[], None] | None = None) -> None:
    """Send each prompt_user() prompt to the parent as ``input_prompt`` progress, and read the answer from stdin.

    The reader uses unbuffered stdin: a daemon thread blocked in ``sys.stdin.buffer`` aborts the interpreter at
    shutdown. A JSON object line on stdin is a live speed limit from the parent, not an answer. Prompts go out one
    at a time, and a prompt discards answers that arrived before it, such as a late answer to a prompt that timed
    out. A show_notice() message goes out as ``notice`` progress and needs no answer.
    The QR code text of a prompt or notice goes out with it as ``qr``. A show_approval() device approval goes out as
    ``approval`` progress, and a publish_authentication() login state as ``authentication`` progress; a prompt
    nobody answers ends that state as timed out. ``on_parent_close`` runs when stdin ends: the parent is gone.
    """
    answers: queue.Queue[str] = queue.Queue()
    one_prompt = threading.Lock()
    observation: AuthenticationObservation | None = None

    def report_authentication(update: AuthenticationObservation | None) -> None:
        nonlocal observation
        observation = update
        progress_callback({"authentication": update.to_dict() if update is not None else None})

    def read_answers() -> None:
        for line in io.FileIO(sys.stdin.fileno(), "rb", closefd=False):
            message = decode_answer(line)
            if isinstance(message, dict):
                rate = message.get("speed_limit")
                set_speed_limit(rate, live=True)
                log.info(f"Job speed limit changed: {format_speed(rate) if rate else 'unlimited'}")
                continue
            answers.put(message)
        if on_parent_close is not None:
            on_parent_close()

    threading.Thread(target=read_answers, name="prompt-answers", daemon=True).start()

    def ask(prompt: str, qr: str | None) -> str:
        with one_prompt:
            while not answers.empty():
                answers.get_nowait()
            progress_callback({"input_prompt": prompt, "qr": qr})
            try:
                return answers.get(timeout=AUTH_INPUT_TIMEOUT)
            except queue.Empty:
                method = observation.active_method if observation is not None else None
                report_authentication(AuthenticationObservation(AuthenticationState.TIMED_OUT, method=method))
                # not a retryable NETWORK_ERROR: a retry only waits on another prompt
                raise coded(
                    TimeoutError(f"No client answer to the authentication prompt within {AUTH_INPUT_TIMEOUT:.0f}s"),
                    APIErrorCode.AUTH_FAILED,
                ) from None
            finally:
                progress_callback({"input_prompt": None, "qr": None})

    set_prompt_handler(ask)
    set_notice_handler(lambda message, qr: progress_callback({"notice": message, "qr": qr}))
    set_approval_handler(
        lambda approval: progress_callback({"approval": approval.to_dict() if approval is not None else None})
    )
    set_authentication_handler(report_authentication)


def main(argv: list[str]) -> int:
    if len(argv) not in [3, 4]:
        print(
            "Usage: python -m unshackle.core.api.download_worker <payload_path> <result_path> [progress_path]",
            file=sys.stderr,
        )
        return 2

    http_session.record_bodies = False
    result_path = Path(argv[2])
    progress: ProgressSink = ProgressFile(Path(argv[3])) if len(argv) > 3 else (lambda update: None)

    payload: JobPayload | None = None
    result: WorkerResult | None = None
    exit_code = 0

    try:
        payload = JobPayload.read(Path(argv[1]))
        set_speed_limit(payload.speed_limit, live=True)
        if payload.speed_limit:
            log.info(f"Job speed limit: {format_speed(payload.speed_limit)} (share of the global speed limit)")

        log.info(f"Worker starting job {payload.job_id} ({payload.service}:{payload.title_id})")

        def parent_closed() -> None:
            # nobody reads this job any more: drop its files, which can hold an approval, and stop as on a cancel,
            # which also lets a stop already under way end the job's remote sessions
            if isinstance(progress, ProgressFile):
                progress.discard()
            os.kill(os.getpid(), signal.SIGTERM)

        relay_prompts(progress, on_parent_close=parent_closed)
        remote = payload.parameters.get("remote")
        with process_exit.unwinding(STOP_DEADLINE, linger=False) if remote else nullcontext():
            output_files = perform_download(
                payload.job_id,
                payload.service,
                payload.title_id,
                payload.parameters,
                progress_callback=progress,
                archive_scope=payload.archive_scope,
                speed_limit=payload.speed_limit,
            )

        result = WorkerResult(status="success", output_files=output_files)

    except Exception as exc:  # noqa: BLE001 - capture for parent process
        from unshackle.core.api.errors import categorize_exception

        exit_code = 1
        tb = traceback.format_exc()
        log.error(f"Worker failed with error: {exc}")

        api_error = categorize_exception(
            exc,
            context={
                "service": payload.service if payload else None,
                "title_id": payload.title_id if payload else None,
                "job_id": payload.job_id if payload else None,
            },
        )

        result = WorkerResult(
            status="error",
            message=str(exc),
            error_details=api_error.message,
            error_code=api_error.error_code.value,
            traceback=tb,
        )

    finally:
        try:
            if result is not None and not process_exit.stopping():
                write_result(result_path, result)
        except Exception as exc:  # noqa: BLE001 - last resort logging
            log.error(f"Failed to write worker result file: {exc}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
