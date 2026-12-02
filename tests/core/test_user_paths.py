import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("xdg", [False, True])
@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Only Linux and macOS are supported")
def test_user_paths_preserve_existing_locations(tmp_path, xdg):
    env = dict(os.environ, HOME=str(tmp_path))
    env.pop("XDG_CONFIG_HOME", None)
    env.pop("XDG_DATA_HOME", None)
    if xdg:
        env.update(XDG_CONFIG_HOME=str(tmp_path / "config"), XDG_DATA_HOME=str(tmp_path / "data"))

    config_root = tmp_path / ("config" if xdg else ".config")
    data_root = tmp_path / ("data" if xdg else ".local/share")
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
