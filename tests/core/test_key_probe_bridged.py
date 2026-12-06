"""The pre-download key probe judges the licence keys of a bridged track, after its vault keys, with a stubbed probe.

The probe's verdict is stubbed, so these run without FFmpeg or Shaka Packager.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from uuid import UUID

import click
import pytest
from pywidevine.pssh import PSSH

from tests.core.key_resolver import MemoryVault, resolver, vaults_of
from unshackle.core.config import config
from unshackle.core.drm import Widevine, key_probe
from unshackle.core.drm.key_probe import INCONCLUSIVE, Probe, Verdict, settle
from unshackle.core.drm.key_resolution import ContentKeyResolver
from unshackle.core.remote_protocol import APIErrorCode
from unshackle.vaults.SQLite import SQLite

pytestmark = pytest.mark.unit

KID = UUID("00000000098ac6820000000000000000")  # the licence KID
VKID = UUID("11111111111111111111111111111111")  # the vault KID
GOOD = "13c795e9383efc0387c0bad6a10df73f"
BAD = "aa" * 16
VGOOD = "cc" * 16
VBAD = "dd" * 16


def bridged_drm(keys: dict[UUID, str], bridged: bool = True) -> Widevine:
    drm = Widevine(pssh=PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=list(keys)))
    drm.content_keys.update(keys)
    drm.bridged = bridged
    return drm


def probes(*verdicts: Probe) -> tuple[Callable[[], Probe], list[Probe]]:
    """A probe that gives ``verdicts`` in turn, and the list of those it gave."""
    given: list[Probe] = []

    def probe() -> Probe:
        given.append(verdicts[len(given)])
        return given[-1]

    return probe, given


def failed(*kids: UUID) -> Probe:
    return Probe(Verdict.FAILED, frozenset(kids))


def test_a_bad_bridged_licence_key_is_flagged_and_stops_the_track_before_the_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = SQLite("local", tmp_path / "local.db")
    vaults = vaults_of(local, service="SVC")
    keys = resolver(vaults, tag="SVC")
    ContentKeyResolver.LICENSE_KEY_CACHE[KID] = BAD
    drm = bridged_drm({KID: BAD})
    monkeypatch.setattr(config, "verify_keys_before_download", True)
    monkeypatch.setattr(key_probe.binaries, "FFMPEG", "ffmpeg")
    monkeypatch.setattr(key_probe, "PROBE_HOOK", partial(settle, keys))
    monkeypatch.setattr(key_probe, "probe_key", lambda *a: failed(KID))
    relicensed: list[UUID | None] = []

    with pytest.raises(click.ClickException) as raised:
        key_probe.preflight(
            drm,
            lambda d, track_kid=None: relicensed.append(track_kid),
            KID,
            lambda: b"init",
            [{"url": "a"}, {"url": "b"}],
            None,
        )
    vaults.wait_writes()

    assert raised.value.message == f"The licence content key of KID {KID.hex} does not decrypt the track"
    assert getattr(raised.value, "error_code", None) is APIErrorCode.DRM_ERROR
    assert relicensed == []  # a bad licence key stops the track; no other source is asked
    assert drm.content_keys == {}
    assert KID not in ContentKeyResolver.LICENSE_KEY_CACHE
    assert vaults.proved_wrong(KID, BAD)
    assert local.is_bad_key(KID, BAD)


def test_a_good_bridged_licence_key_is_probed_and_kept() -> None:
    vault = MemoryVault(name="local")
    vaults = vaults_of(vault, service="SVC")
    keys = resolver(vaults, tag="SVC")
    drm = bridged_drm({KID: GOOD})
    probe, given = probes(Probe(Verdict.PASSED, frozenset({KID})))

    settle(keys, drm, lambda *a, **kw: pytest.fail("a passed probe needs no licence"), KID, probe)
    vaults.wait_writes()

    assert len(given) == 1  # the licence key was probed although no vault gave it
    assert drm.content_keys == {KID: GOOD}
    assert not vaults.proved_wrong(KID, GOOD)
    assert vault.told == [] and vault.added == {}  # a pass is no proof: only the post-download check stores it


def test_a_bridged_track_with_an_inconclusive_probe_keeps_its_licence_key() -> None:
    keys = resolver(tag="SVC")
    drm = bridged_drm({KID: BAD})
    probe, given = probes(INCONCLUSIVE)

    settle(keys, drm, None, KID, probe)

    assert len(given) == 1
    assert drm.content_keys == {KID: BAD}


def mixed(vaults_given: dict[UUID, str]) -> tuple[ContentKeyResolver, Widevine, MemoryVault, list[UUID | None]]:
    """A bridged track whose fragment holds the vault KID, with the poisoned vault's key, and the licence KID."""
    poisoned = MemoryVault(vaults_given, local=False, name="poisoned")
    vaults = vaults_of(poisoned, service="SVC")
    keys = resolver(vaults, tag="SVC")
    drm = bridged_drm({VKID: VBAD, KID: GOOD})
    vaults.supplied(VKID, VBAD, poisoned)
    licensed: list[UUID | None] = []
    return keys, drm, poisoned, licensed


def test_a_mixed_fragment_replaces_the_bad_vault_key_before_it_judges_the_licence_key() -> None:
    keys, drm, poisoned, licensed = mixed({VKID: VBAD})
    probe, given = probes(failed(VKID, KID), Probe(Verdict.PASSED, frozenset({VKID, KID})))

    def licence(target: Widevine, track_kid: UUID | None = None) -> None:
        licensed.append(track_kid)
        target.content_keys[VKID] = VGOOD  # the vault pair is flagged, so the CDM answers

    settle(keys, drm, licence, KID, probe)
    keys.vaults.wait_writes()

    assert len(given) == 2
    assert licensed == [KID]
    assert drm.content_keys == {VKID: VGOOD, KID: GOOD}  # the licence key was not dropped with the vault key
    assert keys.vaults.proved_wrong(VKID, VBAD)
    assert not keys.vaults.proved_wrong(KID, GOOD)
    assert poisoned.told == []  # a remote vault hears of a flag only once a replacement is proven


def test_a_mixed_fragment_that_still_fails_after_the_vault_key_is_replaced_stops_on_the_licence_key() -> None:
    keys, drm, _, licensed = mixed({VKID: VBAD})
    drm.content_keys[KID] = BAD
    probe, given = probes(failed(VKID, KID), failed(KID))

    def licence(target: Widevine, track_kid: UUID | None = None) -> None:
        licensed.append(track_kid)
        target.content_keys[VKID] = VGOOD

    with pytest.raises(click.ClickException, match=f"licence content key of KID {KID.hex} does not decrypt"):
        settle(keys, drm, licence, KID, probe)
    keys.vaults.wait_writes()

    assert len(given) == 2
    assert licensed == [KID]  # the vault key was judged and replaced first
    assert keys.vaults.proved_wrong(VKID, VBAD)
    assert keys.vaults.proved_wrong(KID, BAD)
    assert drm.content_keys == {VKID: VGOOD}


@pytest.mark.parametrize("vault_kid", [False, True], ids=["licence-only", "with-a-vault-key"])
def test_a_licence_key_of_a_track_that_is_not_bridged_is_not_probed(vault_kid: bool) -> None:
    poisoned = MemoryVault(local=False, name="poisoned")
    vaults = vaults_of(poisoned, service="SVC")
    keys = resolver(vaults, tag="SVC")
    drm = bridged_drm({VKID: VGOOD, KID: BAD} if vault_kid else {KID: BAD}, bridged=False)
    if vault_kid:
        vaults.supplied(VKID, VGOOD, poisoned)
    probe, given = probes(failed(KID))

    settle(keys, drm, lambda *a, **kw: pytest.fail("a licence key is trusted"), KID, probe)
    vaults.wait_writes()

    assert len(given) == (1 if vault_kid else 0)  # only the vault key brings a probe
    assert drm.content_keys[KID] == BAD
    assert not vaults.proved_wrong(KID, BAD)


def test_zero_kid_fragment_flags_single_bridged_licence_key_synchronously() -> None:
    keys = resolver(vaults_of(service="SVC"), tag="SVC")
    drm = bridged_drm({KID: BAD}, bridged=True)
    probe, _ = probes(failed(UUID(int=0)))

    with pytest.raises(click.ClickException, match=f"licence content key of KID {KID.hex} does not decrypt"):
        settle(keys, drm, None, KID, probe)

    # Flagged in memory immediately before waiting on async vault writes.
    assert keys.vaults.proved_wrong(KID, BAD)
    keys.vaults.wait_writes()
    assert drm.content_keys == {}


def test_zero_kid_failure_does_not_flag_named_key_when_explicit_zero_kid_is_present() -> None:
    """When the licence supplied an explicit all-zero KID key, zero_kid_key does not fall back to the named pair."""
    zero_kid = UUID(int=0)
    vaults = vaults_of(service="SVC")
    keys = resolver(vaults, tag="SVC")
    drm = bridged_drm({KID: GOOD}, bridged=True)
    drm.content_keys[zero_kid] = BAD
    keys.LICENSE_KEY_CACHE[KID] = GOOD
    probe, _ = probes(failed(zero_kid))

    settle(keys, drm, None, KID, probe)
    vaults.wait_writes()

    assert drm.content_keys[KID] == GOOD
    assert keys.LICENSE_KEY_CACHE[KID] == GOOD
    assert not vaults.proved_wrong(KID, GOOD)


def test_multi_licence_kid_fragment_failure_does_not_flag_all_kids() -> None:
    """A single fragment-wide FAILED verdict covering multiple licence KIDs cannot isolate which key failed."""
    vaults = vaults_of(service="SVC")
    keys = resolver(vaults, tag="SVC")
    drm = bridged_drm({KID: GOOD, VKID: BAD}, bridged=True)
    keys.LICENSE_KEY_CACHE[KID] = GOOD
    keys.LICENSE_KEY_CACHE[VKID] = BAD
    probe, _ = probes(failed(KID, VKID))

    settle(keys, drm, None, KID, probe)
    vaults.wait_writes()

    assert drm.content_keys[KID] == GOOD
    assert drm.content_keys[VKID] == BAD
    assert not vaults.proved_wrong(KID, GOOD)
    assert not vaults.proved_wrong(VKID, BAD)
