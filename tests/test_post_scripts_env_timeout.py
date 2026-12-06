"""Post-scripts run with a scrubbed environment, and a waited script cannot hang the run."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import unshackle.core.utils.post_scripts as ps
from unshackle.core.config import config
from unshackle.core.utils.post_scripts import DEFAULT_TIMEOUT, SAFE_ENV, _entries, dispatch

SECRETS = {
    "API_TOKEN": "tok-123",
    "VAULT_PASSWORD": "hunter2",
    "HTTPS_PROXY": "http://user:pw@proxy:8080",
    "AWS_SECRET_ACCESS_KEY": "aws-secret",
    "UNSHACKLE_API_KEY": "parent-unshackle-key",
}

posix_only = pytest.mark.skipif(os.name == "nt", reason="process groups and signals are POSIX")


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr(ps, "_warned_entries", set())


@pytest.fixture
def events(monkeypatch) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(ps, "log_event", lambda name, message="", context=None, **kw: seen.append((name, context)))
    return seen


def _py(tmp_path: Path, name: str, source: str, *args: str) -> str:
    script = tmp_path / f"{name}.py"
    script.write_text(source, encoding="utf-8")
    return " ".join(f'"{part}"' for part in (sys.executable, script, *args))


def _child_environ(monkeypatch, tmp_path: Path, entry: dict, overrides: tuple[str, ...] = ()) -> dict[str, str]:
    out = tmp_path / "env.json"
    command = _py(
        tmp_path, "dump", "import json, os, sys\nopen(sys.argv[1], 'w').write(json.dumps(dict(os.environ)))\n", str(out)
    )
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MY_VAR", "forwarded")
    # With overrides the configured entry must not run: it cannot start, so only the override writes `out`.
    configured = "unshackle-configured-entry-must-not-run" if overrides else command
    monkeypatch.setattr(config, "post_scripts", [{"command": configured, "wait": True, **entry}])
    context = {"title": "Show", "season": "1", "filepath": "/out/Show.mkv"}
    dispatch("success", "file", context, (command,) if overrides else ())
    for _ in range(100):  # --postscript entries never wait, so give the child a moment to write
        if out.exists() and out.stat().st_size:
            break
        time.sleep(0.05)
    return json.loads(out.read_text(encoding="utf-8"))


def test_parent_secrets_never_reach_a_post_script(monkeypatch, tmp_path):
    env = _child_environ(monkeypatch, tmp_path, {})
    for name in (*SECRETS, "MY_VAR"):
        assert name not in env, name
    assert "parent-unshackle-key" not in env.values()


def test_safe_variables_and_unshackle_metadata_are_passed(monkeypatch, tmp_path):
    monkeypatch.setenv("TZ", "Australia/Melbourne")
    env = _child_environ(monkeypatch, tmp_path, {})
    assert env["PATH"] == os.environ["PATH"]
    assert env["TZ"] == "Australia/Melbourne"
    assert env["UNSHACKLE_TITLE"] == "Show"
    assert env["UNSHACKLE_SEASON"] == "1"
    assert env["UNSHACKLE_FILEPATH"] == "/out/Show.mkv"
    assert env["UNSHACKLE_EVENT"] == "success"
    assert env["UNSHACKLE_MODE"] == "file"
    # macOS adds __CF_USER_TEXT_ENCODING to every process it starts; nothing else may appear.
    extra = {n for n in env if n not in SAFE_ENV and not n.startswith("UNSHACKLE_")} - {"__CF_USER_TEXT_ENCODING"}
    assert extra == set(), extra


def test_pass_env_forwards_only_the_named_variables(monkeypatch, tmp_path):
    env = _child_environ(monkeypatch, tmp_path, {"pass_env": ["MY_VAR", "NOT_SET_ANYWHERE"]})
    assert env["MY_VAR"] == "forwarded"
    assert "NOT_SET_ANYWHERE" not in env
    for name in SECRETS:
        assert name not in env, name


def test_postscript_override_commands_are_scrubbed_too(monkeypatch, tmp_path):
    env = _child_environ(monkeypatch, tmp_path, {}, overrides=("placeholder",))
    for name in (*SECRETS, "MY_VAR"):
        assert name not in env, name
    assert env["UNSHACKLE_TITLE"] == "Show"


def test_child_env_drops_nul_and_parent_unshackle_variables(monkeypatch):
    monkeypatch.setenv("UNSHACKLE_API_KEY", "parent")
    env = ps.child_env({"title": "a\0b", "bad key": "x"}, "failure", "file")
    assert env["UNSHACKLE_TITLE"] == "ab"
    assert "UNSHACKLE_API_KEY" not in env
    assert not any(" " in name for name in env)


@pytest.mark.parametrize(
    "entry,timeout",
    [
        ({}, DEFAULT_TIMEOUT),
        ({"timeout": 30}, 30.0),
        ({"timeout": 0.5}, 0.5),
        ({"timeout": 0}, None),
        ({"timeout": None}, None),
    ],
)
def test_timeout_config(monkeypatch, entry, timeout):
    monkeypatch.setattr(config, "post_scripts", [{"command": "x.py", **entry}])
    assert [e.timeout for e in _entries("success", "file")] == [timeout]


@pytest.mark.parametrize(
    "bad", ["soon", True, -5, [1], float("inf"), float("nan"), 10**400], ids=lambda value: repr(value)[:12]
)
def test_invalid_timeout_falls_back_to_the_default_and_warns_once(monkeypatch, caplog, bad):
    monkeypatch.setattr(config, "post_scripts", [{"command": "x.py", "timeout": bad}])
    for _ in range(3):
        assert [e.timeout for e in _entries("success", "file")] == [DEFAULT_TIMEOUT]
    assert caplog.text.count("invalid post_scripts timeout") == 1


@pytest.mark.parametrize(
    "raw,expected,warns",
    [
        (None, (), False),
        (["A", "B"], ("A", "B"), False),
        ("A", ("A",), False),
        (42, (), True),
        (False, (), True),
        (0, (), True),
        ("", (), True),
        (["A", 3], (), True),
    ],
)
def test_pass_env_config(monkeypatch, caplog, raw, expected, warns):
    monkeypatch.setattr(config, "post_scripts", [{"command": "x.py", "pass_env": raw}])
    assert [e.pass_env for e in _entries("success", "file")] == [expected]
    assert ("malformed post_scripts pass_env" in caplog.text) is warns


def test_hanging_waited_script_is_stopped_and_the_run_continues(monkeypatch, tmp_path, caplog, events):
    command = _py(tmp_path, "hang", "import time\ntime.sleep(60)\n") + " --token=SECRET-IN-ARGS"
    monkeypatch.setattr(config, "post_scripts", [{"command": command, "wait": True, "timeout": 0.5}])
    start = time.monotonic()
    dispatch("success", "file", {})  # must not raise
    elapsed = time.monotonic() - start
    assert 0.5 <= elapsed < 10
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("exceeded its 0.5s timeout" in message for message in warnings), warnings
    assert not any("SECRET-IN-ARGS" in message for message in warnings)
    assert [name for name, _ in events] == ["post_script_dispatch", "post_script_timeout"]
    assert events[1][1]["timeout"] == 0.5


@posix_only
@pytest.mark.parametrize("ignores_sigterm", [False, True])
def test_timeout_kills_the_whole_process_group(monkeypatch, tmp_path, ignores_sigterm):
    monkeypatch.setattr(ps, "KILL_GRACE", 0.3)
    ready, survived = tmp_path / "ready", tmp_path / "survived"
    lifetime = 4  # seconds the grandchild lives past `ready`: longer than the timeout, so only a kill stops it
    ignore = "signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignores_sigterm else ""
    grandchild = (
        f"import signal, time; {ignore}open({str(ready)!r}, 'w').close(); "
        f"time.sleep({lifetime}); open({str(survived)!r}, 'w').close()"
    )
    parent = f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {grandchild!r}])\ntime.sleep(60)\n"
    monkeypatch.setattr(
        config, "post_scripts", [{"command": _py(tmp_path, "parent", parent), "wait": True, "timeout": 3}]
    )
    dispatch("success", "file", {})
    assert ready.exists(), "the grandchild never started, so the test proves nothing"
    time.sleep(max(0.0, ready.stat().st_mtime + lifetime + 0.5 - time.time()))
    assert not survived.exists(), "a process the script started outlived the timeout"


@posix_only
def test_a_script_that_ignores_sigterm_is_killed(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(ps, "KILL_GRACE", 0.3)
    stubborn = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
    monkeypatch.setattr(
        config, "post_scripts", [{"command": _py(tmp_path, "stubborn", stubborn), "wait": True, "timeout": 1}]
    )
    start = time.monotonic()
    dispatch("success", "file", {})
    assert time.monotonic() - start < 10
    assert "exceeded its 1s timeout" in caplog.text


@posix_only
def test_the_script_stays_unreaped_until_its_group_is_killed(monkeypatch):
    monkeypatch.setattr(ps, "KILL_GRACE", 0.2)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    sent, killpg = [], os.killpg

    def record(pgid, sig):
        sent.append((sig, proc.returncode))  # a reaped leader frees its pid for another group to reuse
        killpg(pgid, sig)

    monkeypatch.setattr(ps.os, "killpg", record)
    ps._stop(proc)
    assert sent == [(signal.SIGTERM, None), (signal.SIGKILL, None)]
    assert proc.returncode is not None


def test_windows_timeout_kills_the_script_tree(monkeypatch):
    runs, calls = [], []
    proc = type("P", (), {"pid": 4321, "kill": lambda self: calls.append("kill"), "wait": lambda self: 0})()
    monkeypatch.setattr(ps.os, "name", "nt")
    monkeypatch.setattr(ps.subprocess, "run", lambda argv, **kw: runs.append(argv))
    ps._stop(proc)
    assert runs == [["taskkill", "/F", "/T", "/PID", "4321"]]
    assert calls == ["kill"]


@pytest.mark.parametrize("disabled", [{"timeout": 0}, {"timeout": None}])
def test_timeout_zero_or_null_disables_it(monkeypatch, tmp_path, caplog, events, disabled):
    caplog.set_level("DEBUG", logger="post-script")
    monkeypatch.setattr(ps, "DEFAULT_TIMEOUT", 0.1)  # the default alone would stop this script
    command = _py(tmp_path, "slow", "import sys, time\ntime.sleep(0.5)\nsys.exit(3)\n")
    monkeypatch.setattr(config, "post_scripts", [{"command": command, "wait": True, **disabled}])
    dispatch("success", "file", {})
    assert "Post-script exited 3" in caplog.text
    assert "exceeded" not in caplog.text
    assert [name for name, _ in events] == ["post_script_dispatch", "post_script_exit"]


def test_the_default_timeout_applies_when_none_is_set(monkeypatch, tmp_path, events):
    monkeypatch.setattr(ps, "DEFAULT_TIMEOUT", 0.3)
    command = _py(tmp_path, "hang", "import time\ntime.sleep(60)\n")
    monkeypatch.setattr(config, "post_scripts", [{"command": command, "wait": True}])
    dispatch("success", "file", {})
    assert [name for name, _ in events] == ["post_script_dispatch", "post_script_timeout"]
