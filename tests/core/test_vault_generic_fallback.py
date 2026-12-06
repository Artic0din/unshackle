"""A download reads the generic table, where `kv add` without --service writes, after the service table misses."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import pytest
from click.testing import CliRunner

from tests.core.key_resolver import key_table, resolver
from tests.core.test_licence_turns import prepare, widevine
from tests.core.test_vault_bad_keys import FakeDRM, make_resolver
from unshackle.commands import kv as kv_module
from unshackle.core.drm import Widevine
from unshackle.core.vault import Vault
from unshackle.core.vaults import Vaults
from unshackle.vaults.SQLite import SQLite

pytestmark = pytest.mark.unit

KID = UUID("11111111-2222-3333-4444-555555555555")
BAD = "aa" * 16
GOOD = "bb" * 16
OWN = "cc" * 16


class Remote(SQLite):
    """A second SQLite file standing in for a remote vault."""

    local = False


class TagVault(Vault):
    """A vault with one content key per service tag, which records the tag of each lookup in ``asked``."""

    def __init__(self, keys: dict[str, str], local: bool = True) -> None:
        super().__init__("tags")
        self.keys, self.local = keys, local
        self.asked: list[str] = []

    def get_key(self, kid: UUID | str, service: str) -> str | None:
        self.asked.append(service)
        return self.keys.get(service)

    def get_keys(self, service: str) -> Iterator[tuple[str, str]]:
        return iter(())

    def add_key(self, service: str, kid: UUID | str, key: str) -> bool:
        return False

    def add_keys(self, service: str, kid_keys: dict[UUID | str, str]) -> int:
        return 0

    def get_services(self) -> Iterator[str]:
        return iter(())


def vaults_of(*loaded: Vault, service: str = "SVC") -> Vaults:
    vaults = Vaults(service)
    vaults.vaults = list(loaded)
    return vaults


def generic_rows(vault: SQLite) -> list[tuple[str, str]]:
    """The rows of the generic table, flagged ones included."""
    return vault.conn_factory.get().execute("SELECT kid, key_ FROM generic").fetchall()


@pytest.mark.parametrize("service", ["EXAMPLE", "OTHER"])
def test_a_key_kv_add_put_in_generic_feeds_a_vaults_only_download_of_any_service(
    service: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "local.db"
    monkeypatch.setattr(kv_module.config, "key_vaults", [{"type": "SQLite", "name": "local", "path": str(db)}])
    result = CliRunner().invoke(kv_module.kv, ["add", f"{KID.hex}:{GOOD}"])
    assert result.exit_code == 0, result.output

    def no_licence(self: Widevine, **_: object) -> None:
        raise AssertionError("a --vaults-only download asked for a licence")

    monkeypatch.setattr(Widevine, "get_content_keys", no_licence)
    local = SQLite("local", db)
    keys = resolver(vaults_of(local, service=service), tag=service, vaults_only=True)
    drm = widevine(KID)

    prepare(keys, drm, KID, key_table())

    assert drm.content_keys == {KID: GOOD}
    assert keys.vaults.source_of(KID, GOOD) is local


def test_the_service_key_wins_over_the_generic_key_in_one_vault(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("generic", KID, GOOD)
    local.add_key("SVC", KID, OWN)

    assert vaults_of(local).get_key(KID) == (OWN, local)


def test_the_service_key_of_any_vault_wins_over_a_generic_key_of_an_earlier_vault(tmp_path: Path) -> None:
    first = SQLite("first", tmp_path / "first.db")
    first.add_key("generic", KID, GOOD)
    later = SQLite("later", tmp_path / "later.db")
    later.add_key("SVC", KID, OWN)
    remote = Remote("remote", tmp_path / "remote.db")
    remote.add_key("SVC", KID, OWN)

    assert vaults_of(first, later).get_key(KID) == (OWN, later)
    assert vaults_of(first, remote).get_key(KID) == (OWN, remote)


def test_a_miss_asks_the_service_table_of_every_vault_before_any_generic_table() -> None:
    local = TagVault({}, local=True)
    remote = TagVault({"generic": GOOD}, local=False)

    assert vaults_of(local, remote).get_key(KID) == (GOOD, remote)
    assert local.asked == ["SVC", "generic"]
    assert remote.asked == ["SVC", "generic"]


@pytest.mark.parametrize("service", ["generic", "Generic", "GENERIC"])
def test_a_generic_service_asks_each_vault_once(service: str) -> None:
    vault = TagVault({})

    assert vaults_of(vault, service=service).get_key(KID) == (None, None)
    assert vault.asked == [service]


def test_a_flagged_generic_key_is_not_served(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("generic", KID, BAD)
    remote = Remote("remote", tmp_path / "remote.db")  # a vault that stores no flags of its own
    remote.add_key("generic", KID, BAD)
    local.flag_bad_key("SVC", KID, BAD, "earlier run")

    assert vaults_of(local, remote).get_key(KID) == (None, None)


def test_flagging_a_generic_key_flags_the_pair_and_keeps_the_shared_generic_row(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("generic", KID, BAD)
    vaults = vaults_of(local)
    assert vaults.get_key(KID) == (BAD, local)

    vaults.flag_bad_key(KID, BAD)

    assert local.is_bad_key(KID, BAD)
    assert generic_rows(local) == [(KID.hex, BAD)]
    row = local.conn_factory.get().execute("SELECT service, kid, key_, source FROM bad_keys").fetchall()
    assert row == [("SVC", KID.hex, BAD, "local")]
    assert vaults.get_key(KID) == (None, None)


def test_a_no_push_vault_keeps_the_flagged_generic_row(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db", no_push=True)
    local.add_key("generic", KID, BAD)
    vaults = vaults_of(local)
    assert vaults.get_key(KID) == (BAD, local)

    vaults.flag_bad_key(KID, BAD)

    assert generic_rows(local) == [(KID.hex, BAD)]
    assert vaults.get_key(KID) == (None, None)


def test_a_bad_service_key_falls_back_to_a_good_generic_key(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("SVC", KID, BAD)
    local.add_key("generic", KID, GOOD)
    vaults = vaults_of(local)
    assert vaults.get_key(KID) == (BAD, local)

    vaults.flag_bad_key(KID, BAD)

    assert vaults.get_key(KID) == (GOOD, local)
    assert list(local.get_keys("SVC")) == []
    assert generic_rows(local) == [(KID.hex, GOOD)]


def test_a_bad_generic_key_does_not_hide_a_good_service_key(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("generic", KID, BAD)
    remote = Remote("remote", tmp_path / "remote.db")
    remote.add_key("SVC", KID, GOOD)
    local.flag_bad_key("SVC", KID, BAD, "earlier run")

    assert vaults_of(local, remote).get_key(KID) == (GOOD, remote)


def test_a_generic_key_that_fails_to_decrypt_is_flagged_and_the_retry_takes_the_good_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("generic", KID, BAD)
    vaults = vaults_of(local)
    assert vaults.get_key(KID) == (BAD, local)
    keys = make_resolver(monkeypatch, vaults)
    path = tmp_path / "video.mp4"
    path.write_bytes(b"cipher")
    drm = FakeDRM({KID: BAD})

    def licence(drm: FakeDRM, track_kid: UUID) -> None:
        assert vaults.get_key(KID) == (None, None)  # the flagged generic pair is not served again
        drm.content_keys[KID] = GOOD

    keys.decrypt_verified(drm, path, licence, KID)
    keys.wait_vault_writes()

    assert path.read_bytes() == b"plain:" + GOOD.encode()
    assert drm.decrypted_with == [{KID: BAD}, {KID: GOOD}]
    assert local.is_bad_key(KID, BAD)
    assert generic_rows(local) == [(KID.hex, BAD)]
    assert local.get_key(KID, "SVC") == GOOD  # the licensed key goes to the service table


def test_a_server_holds_a_kid_whose_key_is_only_in_generic(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    assert not vaults_of(local).holds(KID)

    local.add_key("generic", KID, GOOD)

    assert vaults_of(local).holds(KID)


def test_a_remote_generic_answer_kept_for_a_retry_does_not_hide_a_later_service_key(tmp_path: Path) -> None:
    remote = Remote("remote", tmp_path / "remote.db")
    remote.add_key("generic", KID, GOOD)
    vaults = vaults_of(remote)
    assert vaults.get_key(KID) == (GOOD, remote)
    deadline = time.monotonic() + 0.5
    while not vaults.candidates and time.monotonic() < deadline:  # a kept answer lands from the pool thread
        time.sleep(0.01)

    remote.add_key("SVC", KID, OWN)  # a licence later in the run stores the service key

    assert vaults.get_key(KID) == (OWN, remote)


def test_a_flag_the_licence_clears_keeps_the_generic_key_for_other_services(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("generic", KID, GOOD)
    vaults = vaults_of(local)
    assert vaults.get_key(KID) == (GOOD, local)

    vaults.flag_bad_key(KID, GOOD)  # a false decode verdict
    assert vaults.get_key(KID) == (None, None)
    vaults.relicensed({KID: GOOD}, {KID: GOOD}, {})  # the licence returns the same key
    vaults.wait_writes()

    assert vaults_of(local, service="OTHER").get_key(KID) == (GOOD, local)


def test_a_bad_service_key_and_a_bad_generic_key_in_one_vault_leave_a_pass_for_the_licence_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("SVC", KID, BAD)
    local.add_key("generic", KID, OWN)  # wrong too
    vaults = vaults_of(local)
    assert vaults.get_key(KID) == (BAD, local)
    keys = make_resolver(monkeypatch, vaults)
    path = tmp_path / "video.mp4"
    path.write_bytes(b"cipher")
    drm = FakeDRM({KID: BAD})

    def licence(drm: FakeDRM, track_kid: UUID) -> None:
        key, _ = vaults.get_key(KID)  # the vaults first, then the CDM
        drm.content_keys[KID] = key or GOOD

    keys.decrypt_verified(drm, path, licence, KID)
    keys.wait_vault_writes()

    assert drm.decrypted_with == [{KID: BAD}, {KID: OWN}, {KID: GOOD}]
    assert path.read_bytes() == b"plain:" + GOOD.encode()


def test_kv_copy_leaves_out_a_flagged_generic_key(tmp_path: Path) -> None:
    source = SQLite("source", tmp_path / "source.db")
    source.add_key("generic", KID, BAD)
    vaults_of(source).flag_bad_key(KID, BAD)
    backup = SQLite("backup", tmp_path / "backup.db")

    kv_module.copy_service_data(backup, source, "generic", logging.getLogger("test"))

    assert backup.get_key(KID, "generic") is None


def test_kv_add_replaces_a_flagged_generic_key(tmp_path: Path) -> None:
    local = SQLite("local", tmp_path / "local.db")
    local.add_key("generic", KID, BAD)
    vaults_of(local).flag_bad_key(KID, BAD)

    assert local.add_keys("generic", {KID: GOOD}) == 1
    assert local.get_key(KID, "generic") == GOOD
