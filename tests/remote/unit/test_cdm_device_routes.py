import json
from pathlib import Path
from stat import S_IMODE
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp.test_utils import make_mocked_request

from unshackle.core.api import cdm_devices
from unshackle.core.api.errors import APIError, APIErrorCode
from unshackle.core.config import config


@pytest.fixture
def device_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    wvds, prds = tmp_path / "wvds", tmp_path / "prds"
    wvds.mkdir()
    prds.mkdir()
    for folder, extension in ((wvds, "wvd"), (prds, "prd")):
        for name in ("shared", "other"):
            path = folder / f"{name}.{extension}"
            path.write_bytes(b"synthetic device")
            path.chmod(0o600)
    monkeypatch.setattr(config.directories, "wvds", wvds)
    monkeypatch.setattr(config.directories, "prds", prds)
    monkeypatch.setattr(
        config,
        "serve",
        {
            "users": {
                "scoped": {"server_cdm": True, "devices": ["shared"], "playready_devices": ["other"]},
                "maintenance": {"admin": True, "playready_devices": ["shared"]},
                "denied": {},
            }
        },
    )
    return prds


@pytest.mark.asyncio
async def test_inventory_lists_only_devices_in_each_kind_scope(device_paths: Path) -> None:
    request = make_mocked_request("GET", "/api/cdm/devices", headers={"X-Secret-Key": "scoped"})
    response = await cdm_devices.list_cdm_devices(request)
    assert {(row["kind"], row["name"]) for row in json.loads(response.body)["devices"]} == {
        ("widevine", "shared"),
        ("playready", "other"),
    }


@pytest.mark.asyncio
async def test_inventory_skips_an_allowed_symlink_out_of_the_device_folder(device_paths: Path) -> None:
    allowed = config.directories.wvds / "shared.wvd"
    outside = device_paths.parent / "outside.wvd"
    outside.write_bytes(b"synthetic device")
    allowed.unlink()
    allowed.symlink_to(outside)
    request = make_mocked_request("GET", "/api/cdm/devices", headers={"X-Secret-Key": "scoped"})

    response = await cdm_devices.list_cdm_devices(request)

    assert {(row["kind"], row["name"]) for row in json.loads(response.body)["devices"]} == {("playready", "other")}


@pytest.mark.asyncio
async def test_inventory_keeps_its_scope_when_config_reloads(
    device_paths: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run_after_reload(function, *args):
        monkeypatch.setattr(config, "serve", {"users": {}})
        return function(*args)

    monkeypatch.setattr(cdm_devices.asyncio, "to_thread", run_after_reload)
    request = make_mocked_request("GET", "/api/cdm/devices", headers={"X-Secret-Key": "scoped"})

    response = await cdm_devices.list_cdm_devices(request)

    assert {(row["kind"], row["name"]) for row in json.loads(response.body)["devices"]} == {
        ("widevine", "shared"),
        ("playready", "other"),
    }


@pytest.mark.asyncio
async def test_inventory_requires_server_cdm_grant(device_paths: Path) -> None:
    request = make_mocked_request("GET", "/api/cdm/devices", headers={"X-Secret-Key": "denied"})
    with pytest.raises(APIError) as error:
        await cdm_devices.list_cdm_devices(request)
    assert error.value.error_code == APIErrorCode.FORBIDDEN


@pytest.mark.asyncio
async def test_device_test_accepts_an_allowed_widevine_device(
    device_paths: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def body() -> dict[str, str]:
        return {"kind": "widevine", "name": "shared"}

    request = make_mocked_request("POST", "/api/cdm/devices/test", headers={"X-Secret-Key": "scoped"})
    monkeypatch.setattr(request, "json", body)
    monkeypatch.setattr(cdm_devices, "test_widevine", lambda path: {"ok": path.name == "shared.wvd"})

    response = await cdm_devices.test_cdm_device(request)

    assert json.loads(response.body)["ok"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("kind", "name"), [("widevine", "other"), ("playready", "shared")])
async def test_device_test_refuses_devices_outside_the_kind_scope(
    device_paths: Path, monkeypatch: pytest.MonkeyPatch, kind: str, name: str
) -> None:
    async def body() -> dict[str, str]:
        return {"kind": kind, "name": name}

    request = make_mocked_request("POST", "/api/cdm/devices/test", headers={"X-Secret-Key": "scoped"})
    monkeypatch.setattr(request, "json", body)
    vendor_test = Mock()
    monkeypatch.setattr(cdm_devices, "test_widevine", vendor_test)
    monkeypatch.setattr(cdm_devices, "test_playready", vendor_test)

    with pytest.raises(APIError) as error:
        await cdm_devices.test_cdm_device(request)

    assert error.value.error_code == APIErrorCode.FORBIDDEN
    vendor_test.assert_not_called()


@pytest.mark.asyncio
async def test_listed_admin_reprovision_requires_playready_scope(
    device_paths: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def body() -> dict[str, str]:
        return {"name": "other"}

    request = make_mocked_request("POST", "/api/cdm/devices/reprovision", headers={"X-Secret-Key": "maintenance"})
    monkeypatch.setattr(request, "json", body)
    monkeypatch.setattr(cdm_devices, "reprovision_playready", lambda _: {"ok": True})

    with pytest.raises(APIError) as error:
        await cdm_devices.reprovision_cdm_device(request)
    assert error.value.error_code == APIErrorCode.FORBIDDEN


@pytest.mark.asyncio
async def test_maintenance_reprovision_keeps_a_private_backup(
    device_paths: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def body() -> dict[str, str]:
        return {"name": "shared"}

    request = make_mocked_request("POST", "/api/cdm/devices/reprovision", headers={"X-Secret-Key": "maintenance"})
    monkeypatch.setattr(request, "json", body)
    chain = Mock()
    chain.get.return_value.get_type.return_value = cdm_devices.BCertCertType.DEVICE
    device = SimpleNamespace(
        group_key=object(),
        group_certificate=chain,
        dumps=lambda: b"replacement device",
    )
    monkeypatch.setattr(cdm_devices.PlayReadyDevice, "load", lambda _: device)
    monkeypatch.setattr(cdm_devices.ECCKey, "generate", lambda: object())
    monkeypatch.setattr(cdm_devices.Certificate, "new_leaf_cert", lambda **_: object())
    monkeypatch.setattr(cdm_devices, "describe_playready", lambda path: {"name": path.stem})

    response = await cdm_devices.reprovision_cdm_device(request)

    restored = device_paths / json.loads(response.body)["backup"]
    current = device_paths / "shared.prd"
    assert restored.read_bytes() == b"synthetic device"
    assert current.read_bytes() == b"replacement device"
    assert S_IMODE(restored.stat().st_mode) == S_IMODE(current.stat().st_mode) == 0o600
