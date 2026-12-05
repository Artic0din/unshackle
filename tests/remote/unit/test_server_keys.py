"""Server key resolution for a track and a batch: the vault, the licence cap and the server CDM."""

from types import SimpleNamespace
from uuid import UUID

import pytest
from pywidevine.license_protocol_pb2 import WidevinePsshData
from pywidevine.pssh import PSSH

import unshackle.core.cdm as cdm_mod
import unshackle.core.cdm.detect as detect_mod
from tests.core.key_resolver import MemoryVault, StandInCdm, vaults_of
from tests.core.test_playready_bare_header import bare_header
from tests.remote.sessions import session_entry
from unshackle.core.api import server_keys
from unshackle.core.api.key_policy import KeyPolicy
from unshackle.core.api.server_keys import ServerKeys
from unshackle.core.config import config
from unshackle.core.drm import PlayReady, Widevine
from unshackle.core.remote_protocol import LicensingMode, Licensor
from unshackle.core.tracks import Audio, Video
from unshackle.vaults.SQLite import SQLite

pytestmark = pytest.mark.unit

KID = UUID("161219ec3df64e0eadbb3827c0ccc46d")
INIT_KID = UUID("75982fac2cd8412a990a59c0ef2d4bb1")
CAP_DETAILS = {"reason": "server_cdm_max_height", "max_height": 1080}
CAPPED = LicensingMode(Licensor.SERVER_CDM, 1080)


def pssh(kid):
    return PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=[kid])


INIT = pssh(INIT_KID).dump()


class Service:
    """A service whose licence writes a key for the first KID of the track's current DRM onto that DRM."""

    def __init__(self):
        self.licensed = []

    def fairplay_bridge(self):
        return None

    def get_widevine_service_certificate(self, **_):
        return None

    def get_widevine_license(self, *, challenge, title, track):
        drm = track.drm[0]
        self.licensed.append(drm.kids[0])
        drm.content_keys[drm.kids[0]] = drm.kids[0].hex[::-1]
        return b"stand-in"


def media(kind, tid, drm, **attrs):
    track = kind.__new__(kind)
    track.id, track.drm, track.drm_preference = tid, drm, None
    for name, value in attrs.items():
        setattr(track, name, value)
    return track


@pytest.fixture
def server(monkeypatch):
    """A ServerKeys over a memory vault and a stand-in CDM, for a session whose server CDM caps at 1080p."""
    monkeypatch.setattr(config, "cdm", {}, raising=False)
    vault = MemoryVault()
    service = Service()

    def keys(licensing=CAPPED):
        session = session_entry(service_instance=service, licensing=licensing)
        shared = {"vaults": vaults_of(vault, service="SVC"), ("cdm", "dev"): StandInCdm()}
        return ServerKeys(session, KeyPolicy({"devices": ["dev"]}), shared)

    return SimpleNamespace(keys=keys, vault=vault, service=service)


def test_a_key_missing_from_the_manifest_pssh_comes_from_the_init_segment_pssh(server):
    manifest = [Widevine(pssh=pssh(KID))]
    track = media(Video, "vid", manifest, height=1080, width=1920)

    result = server.keys(LicensingMode(Licensor.SERVER_CDM)).resolve_track(track, None, ["widevine"], INIT_KID, INIT)

    assert result.keys == {INIT_KID.hex: INIT_KID.hex[::-1]}
    assert result.refusal is None and result.drm_type == "widevine"
    assert result.pssh == track.drm[0].pssh.dumps() != manifest[0].pssh.dumps()
    assert server.service.licensed == [KID, INIT_KID]


def test_a_refusal_stays_when_the_init_segment_pssh_also_has_no_vault_key(server):
    manifest = [Widevine(pssh=pssh(KID))]
    track = media(Video, "vid", manifest, height=2160, width=3840)
    keys = server.keys()

    result = keys.resolve_track(track, None, ["widevine"], INIT_KID, INIT)

    assert result.refusal == CAP_DETAILS and result.keys == {}
    assert track.drm is manifest
    assert server.service.licensed == [] and not keys.keys_by_pssh


def test_a_vault_key_serves_a_track_above_the_cap(server):
    server.vault.keys[INIT_KID] = "v" * 32
    track = media(Video, "vid", [Widevine(pssh=pssh(KID))], height=2160, width=3840)

    result = server.keys().resolve_track(track, None, ["widevine"], INIT_KID, INIT)

    assert result.refusal is None
    assert result.keys == {INIT_KID.hex: "v" * 32}
    assert result.sources == {INIT_KID.hex: "memory"}


def test_a_capped_track_leaves_its_pssh_to_a_sibling_under_the_cap(server):
    shared = [Widevine(pssh=pssh(KID))]
    keys = server.keys()

    capped = keys.resolve_track(media(Video, "vid", shared, height=2160, width=3840), None, ["widevine"], None)
    audio = keys.resolve_track(media(Audio, "aud", shared), None, ["widevine"], None)

    assert capped.refusal == CAP_DETAILS and capped.keys == {}
    assert audio.refusal is None
    assert audio.keys == {KID.hex: KID.hex[::-1]}
    assert server.service.licensed == [KID]


def test_a_batch_keys_each_track_or_says_why_not(server, monkeypatch):
    other = UUID("0123456789abcdef0123456789abcdef")
    server.vault.keys[other] = "a" * 32
    keys = server.keys()
    monkeypatch.setattr(server_keys, "load_server_vaults", lambda name: keys.shared["vaults"])
    session = keys.session
    session.tracks = {
        "vid": media(Video, "vid", [Widevine(pssh=pssh(KID))], height=2160, width=3840, data={}),
        "aud": media(Audio, "aud", [Widevine(pssh=pssh(other))], data={}),
        "sub": media(Audio, "sub", None, data={}),
    }

    batch = server_keys.resolve_batch(session, ["vid", "aud", "sub", "gone"], "widevine", keys.policy)

    assert batch.capped_tracks == {"vid": CAP_DETAILS}
    assert batch.keys == {"aud": {other.hex: "a" * 32}}
    assert batch.vault_keys == [other.hex]
    assert batch.clear_tracks == ["sub"]
    assert batch.drm_types == {"aud": "widevine"} and batch.drm_type == "widevine"
    assert session.served_keys == {other.hex: ("a" * 32, "memory")}
    assert server.service.licensed == []


@pytest.mark.parametrize("failure", ["raises", "no keys"])
def test_a_failed_licence_leaves_the_pssh_to_the_next_track(server, monkeypatch, failure):
    licence = server.service.get_widevine_license
    attempts = []

    def first_licence_fails(*, challenge, title, track):
        attempts.append(track.id)
        if len(attempts) > 1:
            return licence(challenge=challenge, title=title, track=track)
        if failure == "raises":
            raise ConnectionError("licence server unreachable")
        return b"stand-in"

    monkeypatch.setattr(server.service, "get_widevine_license", first_licence_fails)
    keys = server.keys(LicensingMode(Licensor.SERVER_CDM))

    video = media(Video, "vid", [Widevine(pssh=pssh(KID))], height=1080, width=1920)
    first = keys.resolve_track(video, None, ["widevine"], None)
    second = keys.resolve_track(media(Audio, "aud", [Widevine(pssh=pssh(KID))]), None, ["widevine"], None)

    assert first.keys == {} and first.drm_type is None
    assert second.keys == {KID.hex: KID.hex[::-1]} and second.drm_type == "widevine"
    assert attempts == ["vid", "aud"]


def test_a_failed_licence_runs_once_when_the_init_segment_has_the_same_pssh(server, monkeypatch):
    attempts = []

    def licence_fails(*, challenge, title, track):
        attempts.append(track.id)
        raise ConnectionError("licence server unreachable")

    monkeypatch.setattr(server.service, "get_widevine_license", licence_fails)
    track = media(Video, "vid", [Widevine(pssh=pssh(KID))], height=1080, width=1920)

    result = server.keys(LicensingMode(Licensor.SERVER_CDM)).resolve_track(
        track, None, ["widevine"], KID, pssh(KID).dump()
    )

    assert result.keys == {} and result.refusal is None
    assert attempts == ["vid"]


def test_an_init_segment_widevine_header_with_the_same_kid_gets_its_own_licence(server, monkeypatch):
    manifest, init = (
        PSSH.new(system_id=PSSH.SystemId.Widevine, init_data=WidevinePsshData(key_ids=[KID.bytes], content_id=name))
        for name in (b"manifest", b"init")
    )
    licence = server.service.get_widevine_license

    def only_the_init_header_has_the_key(*, challenge, title, track):
        if track.drm[0].pssh.dumps() != init.dumps():
            return b"stand-in"
        return licence(challenge=challenge, title=title, track=track)

    monkeypatch.setattr(server.service, "get_widevine_license", only_the_init_header_has_the_key)
    track = media(Video, "vid", [Widevine(pssh=manifest)], height=1080, width=1920)

    result = server.keys(LicensingMode(Licensor.SERVER_CDM)).resolve_track(track, None, ["widevine"], KID, init.dump())

    assert result.keys == {KID.hex: KID.hex[::-1]}
    assert result.pssh == init.dumps()


def test_tracks_that_share_a_pssh_each_run_the_licence_of_their_own_drm_system(server, monkeypatch):
    header = PlayReady.from_pssh_b64(bare_header("4.0.0.0", KID))
    licensed = []

    def licence(service, title, track, pssh_b64, drm_type, *args, **kwargs):
        licensed.append((track.id, drm_type))
        return {KID.hex: "a" * 32}

    monkeypatch.setattr(server_keys, "handle_single_server_cdm", licence)
    keys = server.keys(LicensingMode(Licensor.SERVER_CDM))

    widevine = keys.resolve_track(media(Audio, "wv", [header]), None, ["widevine", "playready"], None)
    playready = keys.resolve_track(media(Audio, "pr", [header]), None, ["playready", "widevine"], None)

    assert widevine.drm_type == "widevine" and playready.drm_type == "playready"
    assert widevine.keys == playready.keys == {KID.hex: "a" * 32}
    assert licensed == [("wv", "widevine"), ("pr", "playready")]


@pytest.mark.parametrize("bridged", [False, True], ids=["licence", "bridged-licence"])
def test_a_batch_licence_caches_no_key_of_a_bridged_track_and_keeps_its_flag(server, monkeypatch, tmp_path, bridged):
    key = KID.hex[::-1]
    flagged = SQLite("flagged", tmp_path / "flagged.db")
    flagged.flag_bad_key("SVC", KID, key, "client")
    monkeypatch.setattr(server_keys, "load_server_vaults", lambda name: vaults_of(server.vault, flagged, service="SVC"))
    monkeypatch.setattr(server_keys, "CACHED_PAIRS", set())
    monkeypatch.setitem(cdm_mod.__dict__, "load_cdm", lambda *a, **k: StandInCdm())
    monkeypatch.setattr(detect_mod, "is_widevine_cdm", lambda cdm: True)
    keys = server.keys(LicensingMode(Licensor.SERVER_CDM))
    drm = Widevine(pssh=pssh(KID))
    drm.bridged = bridged
    keys.session.tracks = {"vid": media(Video, "vid", [drm], height=1080, width=1920, data={})}

    batch = server_keys.resolve_batch(keys.session, ["vid"], "widevine", keys.policy)

    assert batch.keys == {"vid": {KID.hex: key}}
    assert server.vault.pushes == ([] if bridged else [{KID: key}])
    assert flagged.is_bad_key(KID, key) is bridged
