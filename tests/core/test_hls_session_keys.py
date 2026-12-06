"""Key selection helpers of the HLS parser: session-data keys, CDM filtering and key choice."""

from __future__ import annotations

import base64
import json
from typing import Any
from uuid import UUID

import m3u8
import pytest
import requests
from pywidevine.pssh import PSSH

from tests.core.test_all_drm import playready_object
from unshackle.core.cdm.detect import cdm_type_stub
from unshackle.core.drm import PlayReady, Widevine
from unshackle.core.manifests.hls import HLS

pytestmark = pytest.mark.unit

WV_URN = "urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed"
PR_URN = "urn:uuid:9a04f079-9840-4286-ab92-e65be0885f95"
PR_NAME = "com.microsoft.playready"
KEY_URI = "data:text/plain;base64,AAAA"


def _master(value: str, data_id: str = "com.apple.hls.keys") -> m3u8.M3U8:
    text = (
        "#EXTM3U\n"
        f'#EXT-X-SESSION-DATA:DATA-ID="{data_id}",VALUE="{value}"\n'
        "#EXT-X-STREAM-INF:BANDWIDTH=1000,RESOLUTION=640x360\n"
        "video.m3u8\n"
    )
    return m3u8.loads(text)


def _b64(items: list[dict]) -> str:
    return base64.b64encode(json.dumps(items).encode()).decode()


def _item(method: str, keyformat: str | None = None) -> dict:
    item = {"method": method, "uri": KEY_URI}
    if keyformat:
        item["keyformat"] = keyformat
    return item


def _key(method: str, keyformat: str | None = None) -> m3u8.model.Key:
    return m3u8.model.Key(method=method, base_uri="", uri=KEY_URI, keyformat=keyformat)


def test_session_data_playready_urn_key_is_kept() -> None:
    keys = HLS.parse_session_data_keys(_master(_b64([_item("SAMPLE-AES-CTR", PR_URN)])))
    assert [k.keyformat for k in keys] == [PR_URN]


@pytest.mark.parametrize(
    ("method", "keyformat"),
    [
        ("SAMPLE-AES-CTR", WV_URN),
        ("SAMPLE-AES-CTR", PR_NAME),
        ("SAMPLE-AES-CTR", PR_URN.upper()),
        ("AES-128", None),
        ("ISO-23001-7", None),
    ],
)
def test_session_data_supported_keys_are_kept(method: str, keyformat: str | None) -> None:
    keys = HLS.parse_session_data_keys(_master(_b64([_item(method, keyformat)])))
    assert [k.keyformat for k in keys] == [keyformat]


def test_session_data_unknown_keyformat_is_dropped() -> None:
    assert HLS.parse_session_data_keys(_master(_b64([_item("SAMPLE-AES", "com.example.drm")]))) == []


def test_session_data_plain_json_value_is_parsed() -> None:
    manifest = _master("placeholder")
    # a quoted attribute cannot hold raw JSON quotes, so set the value after parsing
    manifest.session_data[0].value = json.dumps([_item("SAMPLE-AES-CTR", WV_URN)])
    keys = HLS.parse_session_data_keys(manifest)
    assert len(keys) == 1


def test_session_data_value_not_json_yields_nothing() -> None:
    assert HLS.parse_session_data_keys(_master("not json at all")) == []


def test_session_data_other_data_id_is_ignored() -> None:
    manifest = _master(_b64([_item("SAMPLE-AES-CTR", WV_URN)]), data_id="com.example.other")
    assert HLS.parse_session_data_keys(manifest) == []


@pytest.mark.parametrize("playready_keyformat", [PR_URN, PR_NAME])
def test_filter_keys_follows_cdm(playready_keyformat: str) -> None:
    wv = _key("SAMPLE-AES-CTR", WV_URN)
    pr = _key("SAMPLE-AES-CTR", playready_keyformat)
    assert HLS.filter_keys_for_cdm([wv, pr], cdm_type_stub("widevine")) == [wv]
    assert HLS.filter_keys_for_cdm([wv, pr], cdm_type_stub("playready")) == [pr]


def test_filter_keys_preference_wins_over_cdm() -> None:
    wv = _key("SAMPLE-AES-CTR", WV_URN)
    pr = _key("SAMPLE-AES-CTR", PR_URN)
    assert HLS.filter_keys_for_cdm([wv, pr], cdm_type_stub("widevine"), drm_preference="playready") == [pr]
    assert HLS.filter_keys_for_cdm([wv, pr], cdm_type_stub("playready"), drm_preference="wv") == [wv]


def test_filter_keys_unsatisfied_preference_falls_back_to_cdm() -> None:
    wv = _key("SAMPLE-AES-CTR", WV_URN)
    assert HLS.filter_keys_for_cdm([wv], cdm_type_stub("widevine"), drm_preference="playready") == [wv]


def test_get_supported_key_none_method_returns_none() -> None:
    assert HLS.get_supported_key([_key("NONE")]) is None


def test_get_supported_key_unsupported_only_raises() -> None:
    with pytest.raises(NotImplementedError, match="SAMPLE-AES"):
        HLS.get_supported_key([_key("SAMPLE-AES", "com.example.drm")])


KID = UUID("00112233-4455-6677-8899-aabbccddeeff")
AES_KEY_URI = "https://keys.example/k1"
AES_SESSION_KEY = f'#EXT-X-SESSION-KEY:METHOD=AES-128,URI="{AES_KEY_URI}"'
AES_SESSION_DATA = (
    f'#EXT-X-SESSION-DATA:DATA-ID="com.apple.hls.keys",VALUE="{_b64([{"method": "AES-128", "uri": AES_KEY_URI}])}"'
)
WV_SESSION_KEY = (
    f'#EXT-X-SESSION-KEY:METHOD=SAMPLE-AES,KEYFORMAT="{WV_URN}",'
    f'URI="data:text/plain;base64,{PSSH.new(system_id=PSSH.SystemId.Widevine, key_ids=[KID]).dumps()}"'
)
PR_SESSION_KEY = (
    f'#EXT-X-SESSION-KEY:METHOD=SAMPLE-AES,KEYFORMAT="{PR_NAME}",'
    f'URI="data:text/plain;charset=UTF-16;base64,{playready_object(KID)}"'
)


def _master_hls(*tags: str) -> HLS:
    text = "\n".join(
        ["#EXTM3U", *tags, '#EXT-X-STREAM-INF:BANDWIDTH=1000,RESOLUTION=640x360,CODECS="avc1.64001f"', "video.m3u8", ""]
    )
    return HLS.from_text(text, "https://cdn.example/master.m3u8")


@pytest.fixture
def refusing_key_server(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> list[str]:
    """The session with no service cookies that HLS builds; the key server refuses it. Returns the URLs it requested."""
    requested: list[str] = []
    status: int = getattr(request, "param", 401)

    class NoServiceCookies(requests.Session):
        def get(self, url: str, *args: Any, **kwargs: Any) -> requests.Response:  # type: ignore[override]
            requested.append(url)
            response = requests.Response()
            response.status_code = status
            response.url = url
            return response

    monkeypatch.setattr("unshackle.core.manifests.hls.run_proxy.fallback_session", NoServiceCookies)
    return requested


@pytest.mark.parametrize("refusing_key_server", [401, 403], indirect=True)
@pytest.mark.parametrize("session_key", [AES_SESSION_KEY, AES_SESSION_DATA], ids=["session-key", "session-data"])
def test_a_master_aes_128_session_key_the_key_server_refuses_leaves_track_discovery_alone(
    refusing_key_server: list[str], session_key: str
) -> None:
    """Issue #176: the preload had no service cookies, so a 401 or 403 from the key URI stopped track discovery."""
    tracks = _master_hls(session_key).to_tracks("en")

    assert [track.url for track in tracks.videos] == ["https://cdn.example/video.m3u8"]
    assert not tracks.videos[0].drm
    assert refusing_key_server == []


def test_get_all_drm_leaves_an_aes_128_session_key_to_the_media_playlist(refusing_key_server: list[str]) -> None:
    key = m3u8.model.SessionKey("AES-128", "https://keys.example/", "k1")

    assert HLS.get_all_drm([key]) == []
    assert refusing_key_server == []


@pytest.mark.parametrize(
    "session_key, drm_type", [(WV_SESSION_KEY, Widevine), (PR_SESSION_KEY, PlayReady)], ids=["widevine", "playready"]
)
def test_a_master_widevine_or_playready_session_key_still_gives_the_track_its_drm(
    refusing_key_server: list[str], session_key: str, drm_type: type[Widevine] | type[PlayReady]
) -> None:
    tracks = _master_hls(AES_SESSION_KEY, session_key).to_tracks("en")

    (drm,) = tracks.videos[0].drm or []
    assert type(drm) is drm_type and isinstance(drm, (Widevine, PlayReady))
    assert drm.kids == [KID]
    assert refusing_key_server == []
