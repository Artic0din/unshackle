import importlib
import inspect
import threading
import time
from types import SimpleNamespace

import pytest

from unshackle.core.constants import DOWNLOAD_CANCELLED
from unshackle.core.downloaders.requests import TokenBucket, format_speed, parse_speed_limit

requests_downloader = importlib.import_module("unshackle.core.downloaders.requests")


@pytest.fixture(autouse=True)
def clean_cancel():
    # a failing batch sets the process-global cancel, which TokenBucket.consume waits on;
    # keep tests independent
    DOWNLOAD_CANCELLED.clear()
    yield
    DOWNLOAD_CANCELLED.clear()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("500k", 500_000),
        ("5M", 5_000_000),
        ("10MB", 10_000_000),
        ("10mb/s", 10_000_000),
        ("1.5G", 1_500_000_000),
        ("1048576", 1_048_576),
        (5_000_000, 5_000_000.0),
        (None, None),
        ("off", None),
        ("none", None),
        ("unlimited", None),
        ("0", None),
        (0, None),
        ("0.0", None),
        ("0B", None),
    ],
)
def test_parse_speed_limit(value, expected):
    assert parse_speed_limit(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "fast",
        "10TB",
        "10MiB",
        "-5M",
        "M",
        "1..5M",
        ".",
        "1.2.3",
        float("inf"),
        float("nan"),
        -5,
        -1.5,
        pytest.param("9" * 400 + "k", id="400-digits-k"),
        pytest.param("9" * 400, id="400-digits"),
        pytest.param("9" * 308 + "g", id="308-digits-g"),
        pytest.param(10**400, id="int-10e400"),
    ],
)
def test_parse_speed_limit_rejects(value):
    with pytest.raises(ValueError):
        parse_speed_limit(value)


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (500, "500 bytes/s"),
        (999.2, "1.0 kB/s"),
        (512_000, "512.0 kB/s"),
        (39 * 1024**2, "40.9 MB/s"),
        (1.5 * 1024**3, "1.6 GB/s"),
    ],
)
def test_format_speed(rate, expected):
    assert format_speed(rate) == expected


def test_result_accepts_a_missing_speed_limit():
    """The API/serve path calls dl.result() by keyword without speed_limit."""
    from unshackle.commands.dl import dl

    assert inspect.signature(dl.result).parameters["speed_limit"].default is None


def test_bucket_holds_aggregate_rate_across_threads():
    rate = 10_000_000
    bucket = TokenBucket(rate)
    chunk = 100_000
    totals = [0, 0, 0, 0]
    start = time.monotonic()
    stop = start + 1.0

    def worker(i: int) -> None:
        while time.monotonic() < stop:
            bucket.consume(chunk)
            totals[i] += chunk

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    achieved = sum(totals) / (time.monotonic() - start)
    # exceeding the limit is a real failure; undershoot is scheduler noise on a loaded box, so no lower bound
    assert achieved <= rate * 1.1


def simulated(monkeypatch, bucket: TokenBucket) -> list[float]:
    """Run *bucket* on a simulated clock: each debt sleep moves the clock on, so timings are exact.

    Event.wait can wake early spuriously, so a wall-clock bound flakes. Returns the list of sleeps.
    """
    clock = [bucket.ts]
    sleeps: list[float] = []
    monkeypatch.setattr(requests_downloader, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def sleep(timeout: float) -> bool:
        sleeps.append(timeout)
        clock[0] += timeout
        return False

    monkeypatch.setattr(bucket.changed, "wait", sleep)
    return sleeps


def test_bucket_refills_at_the_rate(monkeypatch):
    """On a simulated clock the throughput is exact, so a slow refill fails like a fast one."""
    bucket = TokenBucket(1_000)
    sleeps = simulated(monkeypatch, bucket)
    for _ in range(50):
        bucket.consume(100)
    assert sum(sleeps) == pytest.approx(5.0)


def test_bucket_chunk_larger_than_capacity_does_not_deadlock(monkeypatch):
    bucket = TokenBucket(1_000_000)
    sleeps = simulated(monkeypatch, bucket)
    bucket.consume(1_100_000)
    assert sum(sleeps) == pytest.approx(1.1)
    assert max(sleeps) <= requests_downloader.CANCEL_POLL


def test_set_rate_down_slows_the_next_consume(monkeypatch):
    bucket = TokenBucket(1_000)
    sleeps = simulated(monkeypatch, bucket)
    bucket.consume(1_000)
    assert sum(sleeps) == pytest.approx(1.0)
    bucket.set_rate(100)
    sleeps.clear()
    bucket.consume(100)
    assert sum(sleeps) == pytest.approx(1.0)
    assert bucket.capacity == 100


def test_set_rate_down_caps_saved_tokens(monkeypatch):
    """Tokens saved at the old rate must not let a burst through above the new capacity."""
    bucket = TokenBucket(1_000)
    clock = [bucket.ts]
    monkeypatch.setattr(requests_downloader, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    clock[0] += 10.0  # idle: the bucket fills to its capacity, 1_000
    bucket.set_rate(10)
    assert bucket.tokens == 10


def test_set_rate_up_retimes_a_pending_debt(monkeypatch):
    """Half of a 1s debt left at 1_000 B/s is 500 bytes, which takes 0.05s at 10_000 B/s."""
    bucket = TokenBucket(1_000)
    clock = [bucket.ts]
    monkeypatch.setattr(requests_downloader, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sleeps: list[float] = []

    def sleep(timeout: float) -> bool:
        sleeps.append(timeout)
        if len(sleeps) == 1:
            clock[0] += 0.5
            bucket.refill(clock[0])  # what set_rate does, without re-entering the lock
            bucket.rate, bucket.capacity = 10_000, 10_000
            return True
        clock[0] += timeout
        return False

    monkeypatch.setattr(bucket.changed, "wait", sleep)
    bucket.consume(1_000)
    assert sleeps[1:] == [pytest.approx(0.05)]


def test_set_rate_up_wakes_a_waiting_consumer_at_once():
    """A consumer in a long debt sleep returns as soon as the rate rises, not when the old sleep ends."""
    bucket = TokenBucket(100)
    done = threading.Event()

    def consume() -> None:
        bucket.consume(100_000)  # 1_000s at the old rate
        done.set()

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    time.sleep(0.05)
    assert not done.is_set()
    start = time.monotonic()
    bucket.set_rate(100_000_000)
    assert done.wait(1.0)
    assert time.monotonic() - start < 0.2  # well under CANCEL_POLL: the notify woke it, not a poll


@pytest.mark.parametrize("uncapped", [0, None])
def test_set_rate_uncap_releases_waiting_consumers_at_once(uncapped):
    bucket = TokenBucket(100)
    done = threading.Barrier(4)

    def consume() -> None:
        bucket.consume(100_000)
        done.wait(5)

    threads = [threading.Thread(target=consume, daemon=True) for _ in range(3)]
    for thread in threads:
        thread.start()
    time.sleep(0.05)
    start = time.monotonic()
    bucket.set_rate(uncapped)
    done.wait(1.0)
    assert time.monotonic() - start < 0.2
    assert bucket.rate is None
    start = time.monotonic()
    bucket.consume(10**12)  # an uncapped bucket never waits
    assert time.monotonic() - start < 0.1


def test_set_rate_recap_after_uncap_forgives_old_debt(monkeypatch):
    """A debt from before an uncap stays forgiven even when a re-cap lands before its waiter wakes."""
    bucket = TokenBucket(100)
    clock = [bucket.ts]
    monkeypatch.setattr(requests_downloader, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sleeps: list[float] = []

    def sleep(timeout: float) -> bool:
        sleeps.append(timeout)
        bucket.epoch += 1  # what set_rate(None) then set_rate(100) leave: the same rate, a new epoch
        return True

    monkeypatch.setattr(bucket.changed, "wait", sleep)
    bucket.consume(100_000)
    assert len(sleeps) == 1


def test_set_rate_from_uncapped_starts_throttling(monkeypatch):
    bucket = TokenBucket(None)
    sleeps = simulated(monkeypatch, bucket)
    bucket.consume(10**9)
    assert sleeps == []
    bucket.set_rate(1_000)
    bucket.consume(500)
    assert sum(sleeps) == pytest.approx(0.5)


@pytest.mark.parametrize("rate", [-1, float("nan"), float("inf"), -float("inf")])
def test_set_rate_rejects_invalid_rates(rate):
    bucket = TokenBucket(1_000)
    with pytest.raises(ValueError):
        bucket.set_rate(rate)
    assert bucket.rate == 1_000


def test_set_rate_is_thread_safe_under_concurrent_consumers():
    """Rate changes racing many consumers never corrupt the bucket or strand a thread."""
    bucket = TokenBucket(50_000_000)
    stop = time.monotonic() + 0.5
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            while time.monotonic() < stop:
                bucket.consume(10_000)
        except BaseException as e:  # noqa: BLE001 - surfaced by the assert below
            errors.append(e)

    threads = [threading.Thread(target=consume, daemon=True) for _ in range(8)]
    for thread in threads:
        thread.start()
    rates = [10_000_000, None, 100_000_000, 0, 1_000_000, 200_000_000]
    while time.monotonic() < stop:
        for rate in rates:
            bucket.set_rate(rate)
    bucket.set_rate(None)
    for thread in threads:
        thread.join(2.0)
    assert not errors
    assert not any(thread.is_alive() for thread in threads)


def test_set_speed_limit_changes_the_live_bucket_in_place():
    """Transfers hold the bucket object, so a change must reach that object, not replace it."""
    requests_downloader.set_speed_limit(1_000)
    bucket = requests_downloader.speed_limiter
    requests_downloader.set_speed_limit(5_000)
    assert requests_downloader.speed_limiter is bucket and bucket.rate == 5_000
    requests_downloader.set_speed_limit(None)
    assert requests_downloader.speed_limiter is bucket and bucket.rate is None


def test_set_speed_limit_with_no_limit_and_no_bucket_makes_none():
    requests_downloader.set_speed_limit(None)
    assert requests_downloader.speed_limiter is None


def test_a_live_limit_makes_a_bucket_even_uncapped():
    """A serve worker's transfers must hold the bucket from the start, so a cap sent later reaches them."""
    requests_downloader.set_speed_limit(None, live=True)
    bucket = requests_downloader.speed_limiter
    assert bucket is not None and bucket.rate is None
    requests_downloader.set_speed_limit(3_000, live=True)
    assert requests_downloader.speed_limiter is bucket and bucket.rate == 3_000


def test_live_speed_limit_outranks_a_later_startup_call():
    """A job's dl.result sets its startup share after its worker may already have taken a live change."""
    requests_downloader.set_speed_limit(2_000, live=True)
    requests_downloader.set_speed_limit(9_000)
    assert requests_downloader.speed_limiter.rate == 2_000
    requests_downloader.set_speed_limit(None, live=True)
    assert requests_downloader.speed_limiter.rate is None


def test_bucket_wait_aborts_on_cancellation():
    """Debt sleeps grow with thread count; cancelling must not wait them out."""
    bucket = TokenBucket(1_000)
    DOWNLOAD_CANCELLED.set()
    try:
        start = time.monotonic()
        bucket.consume(1_000_000)
        assert time.monotonic() - start < 1.0
    finally:
        DOWNLOAD_CANCELLED.clear()
