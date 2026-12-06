"""The Docker packaging keeps the settings the container relies on: a locked non-root build, serve on 8786, safe stops."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _runtime_stage() -> str:
    return (ROOT / "Dockerfile").read_text().split("\nFROM ")[-1]


def test_dockerfile_builds_the_locked_venv_without_dev_dependencies() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "uv sync --locked --no-dev --no-editable" in dockerfile
    assert "COPY --from=builder /opt/venv /opt/venv" in _runtime_stage()


def test_runtime_stage_has_media_tools_and_runs_serve_as_non_root() -> None:
    runtime = _runtime_stage()
    for package in ("ffmpeg", "mkvtoolnix", "ca-certificates", "tzdata", "openssh-client"):
        assert re.search(rf"apt-get install .*\b{package}\b", runtime), package
    assert "ARG UID=1000" in runtime and "ARG GID=1000" in runtime
    assert "USER ${UID}:${GID}" in runtime
    assert "EXPOSE 8786" in runtime
    assert 'ENTRYPOINT ["unshackle"]' in runtime
    assert 'CMD ["serve", "--host", "0.0.0.0", "--port", "8786"]' in runtime
    assert "XDG_CONFIG_HOME=/config" in runtime


def test_compose_runs_with_init_no_new_privileges_and_persistent_mounts() -> None:
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["unshackle"]
    assert service["init"] is True
    assert service["security_opt"] == ["no-new-privileges:true"]
    assert service["stop_grace_period"] == "30s"
    assert service["restart"] == "unless-stopped"
    assert service["user"] == "${PUID:-1000}:${PGID:-1000}"
    assert service["ports"] == ["${UNSHACKLE_BIND:-0.0.0.0}:${UNSHACKLE_PORT:-8786}:8786"]
    assert service["volumes"] == ["./config:/config", "./data:/data", "./downloads:/downloads"]


def test_dockerignore_keeps_secrets_and_local_state_out_of_the_build() -> None:
    ignored = set((ROOT / ".dockerignore").read_text().split())
    for pattern in (
        "**/.git",
        "**/.venv",
        "**/.env",
        "**/.env.*",
        "tests",
        "unshackle/unshackle.yaml",
        "**/*.wvd",
        "config",
        "data",
    ):
        assert pattern in ignored, pattern
