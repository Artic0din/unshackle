import os
import sys
from pathlib import Path

from platformdirs import PlatformDirs

_dirs = PlatformDirs("unshackle", appauthor=False)


def _user_dir(env_var: str, default: str) -> Path:
    # Match appdirs: ignore XDG on macOS and use unmodified values on Unix.
    if sys.platform == "darwin":
        return Path(os.path.expanduser("~/Library/Application Support/unshackle"))
    if sys.platform != "win32" and (path := os.environ.get(env_var)) is not None:
        return Path(path) / "unshackle"
    return Path(default)


USER_CONFIG_DIR = _user_dir("XDG_CONFIG_HOME", _dirs.user_config_dir)
USER_DATA_DIR = _user_dir("XDG_DATA_HOME", _dirs.user_data_dir)
