import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("xdg", ["unset", "explicit", "config-only", "data-only", "empty", "padded"])
@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Only Linux and macOS are supported")
def test_user_paths_preserve_existing_locations(tmp_path: Path, xdg: str) -> None:
    env = dict(os.environ, HOME=str(tmp_path))
    env.pop("XDG_CONFIG_HOME", None)
    env.pop("XDG_DATA_HOME", None)
    config_root = tmp_path / ".config"
    data_root = tmp_path / ".local/share"
    if xdg == "explicit":
        config_root, data_root = tmp_path / "config", tmp_path / "data"
        env.update(XDG_CONFIG_HOME=str(config_root), XDG_DATA_HOME=str(data_root))
    elif xdg == "config-only":
        config_root = tmp_path / "config"
        env["XDG_CONFIG_HOME"] = str(config_root)
    elif xdg == "data-only":
        data_root = tmp_path / "data"
        env["XDG_DATA_HOME"] = str(data_root)
    elif xdg == "empty":
        config_root = data_root = Path()
        env.update(XDG_CONFIG_HOME="", XDG_DATA_HOME="")
    elif xdg == "padded":
        config_root, data_root = tmp_path / "config ", tmp_path / "data "
        env.update(XDG_CONFIG_HOME=str(config_root), XDG_DATA_HOME=str(data_root))
    if sys.platform == "darwin":
        config_root = data_root = tmp_path / "Library/Application Support"

    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from unshackle.core.config import USER_CONFIG_PATH; "
            "from unshackle.core.binaries import user_binaries_dir; "
            "print(USER_CONFIG_PATH); print(user_binaries_dir)",
        ],
        env=env,
        text=True,
    )
    assert result.splitlines() == [
        str(config_root / "unshackle/unshackle.yaml"),
        str(data_root / "unshackle/binaries"),
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="pwd is Unix-only")
def test_macos_user_dir_does_not_raise_without_home_or_passwd_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    import pwd

    from unshackle.core.utils import user_paths

    monkeypatch.setattr(user_paths.sys, "platform", "darwin")
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", "/tmp/ignored-xdg")
    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: (_ for _ in ()).throw(KeyError("missing uid")))

    assert user_paths._user_dir("XDG_CONFIG_HOME", "/tmp/ignored-default") == Path(
        "~/Library/Application Support/unshackle"
    )
