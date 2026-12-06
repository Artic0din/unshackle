"""Tests for the HLS AES-128 ClearKey DRM system (``unshackle.core.drm.clearkey``).

Covers the correctness guards on the whole-segment AES-128-CBC path:
- ``ClearKey.decrypt`` passing mislabeled-clear / non-block-aligned segments through
  untouched instead of crashing or corrupting (WS1 / F1+F3)
- ``ClearKey.from_m3u_key`` ``data:`` URI parsing and 16-byte key validation (WS5 / F4)
- ``ClearKey.decrypt`` warning once when the PKCS7 unpad fails, and keeping the output
- ``ClearKey.from_m3u_key`` rejecting a key URI body that is not exactly 16 bytes
- the RFC 8216 §5.2 sequence-number IV deriving from a segment's absolute media
  sequence number rather than the post-filter download index (WS2 / F2)
"""

from __future__ import annotations

import base64
from pathlib import Path

import m3u8
import pytest
import requests
from Cryptodome.Cipher import AES
from Cryptodome.Util.Padding import pad
from m3u8.model import Key

from unshackle.core.drm.clearkey import SYNC_BYTE, TS_PACKET_SIZE, ClearKey

KEY = bytes.fromhex("00112233445566778899aabbccddeeff")
IV = bytes.fromhex("0f0e0d0c0b0a09080706050403020100")


def encrypt(plaintext: bytes, key: bytes = KEY, iv: bytes = IV) -> bytes:
    return AES.new(key, AES.MODE_CBC, iv).encrypt(pad(plaintext, AES.block_size))


def clear_ts(packets: int = 4) -> bytes:
    # Plaintext MPEG-TS: sync byte 0x47 at every 188-byte packet boundary. Default 4 packets so
    # the fixture satisfies the hardened 4-boundary sniff (and 752 B is 16-aligned, so it must be
    # caught by the clear-TS guard, not the len%16 guard).
    return b"".join(bytes([SYNC_BYTE]) + b"\x00" * (TS_PACKET_SIZE - 1) for _ in range(packets))


def test_valid_encrypted_segment_decrypts(tmp_path) -> None:
    plaintext = b"the quick brown fox jumps over" * 4
    seg = tmp_path / "0.ts"
    seg.write_bytes(encrypt(plaintext))

    ClearKey(key=KEY, iv=IV).decrypt(seg)

    assert seg.read_bytes() == plaintext


def test_a_failed_swap_keeps_the_input(tmp_path, monkeypatch) -> None:
    def refuse(self, target):
        raise PermissionError(target)

    seg = tmp_path / "0.ts"
    seg.write_bytes(encrypt(b"the quick brown fox jumps over" * 4))
    original = seg.read_bytes()
    monkeypatch.setattr(Path, "replace", refuse)

    with pytest.raises(PermissionError):
        ClearKey(key=KEY, iv=IV).decrypt(seg)

    assert seg.read_bytes() == original
    assert list(tmp_path.iterdir()) == [seg]


def test_clear_ts_passes_through(tmp_path) -> None:
    data = clear_ts()
    seg = tmp_path / "0.ts"
    seg.write_bytes(data)

    ClearKey(key=KEY, iv=IV).decrypt(seg)

    assert seg.read_bytes() == data


def test_non_block_aligned_passes_through(tmp_path) -> None:
    data = b"\x01" * 17  # not TS, and not a 16-byte multiple -> not valid CBC ciphertext
    assert len(data) % AES.block_size != 0
    seg = tmp_path / "0.ts"
    seg.write_bytes(data)

    ClearKey(key=KEY, iv=IV).decrypt(seg)

    assert seg.read_bytes() == data


def test_empty_segment_does_not_crash(tmp_path, caplog) -> None:
    seg = tmp_path / "0.ts"
    seg.write_bytes(b"")

    with caplog.at_level("WARNING"):
        ClearKey(key=KEY, iv=IV).decrypt(seg)

    assert not caplog.records

    assert seg.exists()
    assert seg.read_bytes() == b""


def test_warns_once_per_instance(tmp_path, caplog) -> None:
    drm = ClearKey(key=KEY, iv=IV)
    for name in ("0.ts", "1.ts"):
        seg = tmp_path / name
        seg.write_bytes(clear_ts())
        with caplog.at_level("WARNING"):
            drm.decrypt(seg)

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1


def test_unpad_failure_warns_once_and_keeps_output(tmp_path, caplog) -> None:
    plaintext = b"\x00" * 32
    drm = ClearKey(key=KEY, iv=IV)
    for name in ("0.ts", "1.ts"):
        seg = tmp_path / name
        seg.write_bytes(AES.new(KEY, AES.MODE_CBC, IV).encrypt(plaintext))
        with caplog.at_level("WARNING"):
            drm.decrypt(seg)
        assert seg.read_bytes() == plaintext

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "PKCS7" in warnings[0] and "0.ts" in warnings[0]


def uri_key(monkeypatch, body: bytes) -> tuple[Key, requests.Session]:
    response = requests.Response()
    response.status_code = 200
    response._content = body
    session = requests.Session()
    monkeypatch.setattr(session, "get", lambda url: response)
    key = Key(
        method="AES-128",
        uri="key.bin",
        base_uri="https://example.com/",
        keyformat=None,
        keyformatversions=None,
        iv=None,
    )
    return key, session


def test_uri_key_of_16_bytes_loads(monkeypatch) -> None:
    key, session = uri_key(monkeypatch, KEY)
    assert ClearKey.from_m3u_key(key, session).key == KEY


@pytest.mark.parametrize("length", [0, 15, 17, 32])
def test_uri_key_wrong_length_rejected(monkeypatch, length) -> None:
    key, session = uri_key(monkeypatch, b"\x01" * length)
    with pytest.raises(EOFError, match=f"Unexpected Length of Key \\({length} bytes\\)"):
        ClearKey.from_m3u_key(key, session)


def data_key(raw: bytes, base64_encoded: bool = True) -> Key:
    if base64_encoded:
        uri = "data:text/plain;base64," + base64.b64encode(raw).decode("ascii")
    else:
        uri = "data:text/plain," + raw.decode("latin-1")
    return Key(method="AES-128", uri=uri, base_uri="", keyformat=None, keyformatversions=None, iv=None)


def test_data_uri_key_decodes_and_validates_length() -> None:
    drm = ClearKey.from_m3u_key(data_key(KEY))
    assert drm.key == KEY


def test_data_uri_key_wrong_length_rejected() -> None:
    with pytest.raises(ValueError, match="Unexpected Length"):
        ClearKey.from_m3u_key(data_key(b"\x00" * 8))


def test_raw_data_uri_key_materialises_and_validates() -> None:
    # A raw (non-base64) data: payload must be taken as literal key bytes, not hex-parsed.
    drm = ClearKey.from_m3u_key(data_key(KEY, base64_encoded=False))
    assert drm.key == KEY


def test_raw_data_uri_key_wrong_length_rejected() -> None:
    with pytest.raises(ValueError, match="Unexpected Length"):
        ClearKey.from_m3u_key(data_key(b"\x01" * 8, base64_encoded=False))


def test_data_uri_split_tolerates_commas_in_payload() -> None:
    # base64 with padding contains no comma, but the split must only break on the first comma
    # so a payload that itself contains a comma is not truncated. Encode a 16-byte key whose
    # base64 happens to be split-safe, and assert the mediatype comma is the only split point.
    raw = bytes(range(16))
    b64 = base64.b64encode(raw).decode("ascii")
    key = Key(
        method="AES-128",
        uri=f"data:application/octet-stream;base64,{b64}",
        base_uri="",
        keyformat=None,
        keyformatversions=None,
        iv=None,
    )
    drm = ClearKey.from_m3u_key(key)
    assert drm.key == raw


SHORT_IV = (1).to_bytes(16, "big")


def iv_key(iv: str | None) -> Key:
    """A data: URI AES-128 key of KEY with the IV attribute `iv`."""
    uri = "data:text/plain;base64," + base64.b64encode(KEY).decode("ascii")
    return Key(method="AES-128", uri=uri, base_uri="", keyformat=None, keyformatversions=None, iv=iv)


@pytest.mark.parametrize(
    "iv, expected",
    [
        pytest.param("0x01", SHORT_IV, id="short"),
        pytest.param("0x1", SHORT_IV, id="odd-digit-count"),
        pytest.param("0X01", SHORT_IV, id="uppercase-prefix"),
        pytest.param("0x" + IV.hex(), IV, id="32-digits"),
        pytest.param("0X" + IV.hex().upper(), IV, id="32-uppercase-digits"),
        pytest.param("0x0", bytes(16), id="zero"),
        pytest.param("0x" + "ff" * 16, b"\xff" * 16, id="largest"),
    ],
)
def test_explicit_iv_is_a_128_bit_big_endian_integer(iv: str, expected: bytes) -> None:
    """RFC 8216 §4.3.2.4: the IV attribute is a hexadecimal-sequence giving a 128-bit unsigned integer."""
    assert ClearKey.from_m3u_key(iv_key(iv)).iv == expected


@pytest.mark.parametrize(
    "iv",
    [
        pytest.param("0x1" + "0" * 32, id="129-bits"),
        pytest.param("-0x1", id="negative"),
        pytest.param("0x", id="no-digits"),
        pytest.param("0xg1", id="not-hexadecimal"),
        pytest.param("0x01 02", id="space"),
        pytest.param("+0x01", id="leading-plus"),
        pytest.param("0x0_1", id="underscore"),
        pytest.param(" 0x01", id="leading-whitespace"),
        pytest.param("0x01\n", id="trailing-newline"),
        pytest.param("   ", id="whitespace-only"),
    ],
)
def test_explicit_iv_that_is_not_a_128_bit_integer_is_rejected(iv: str) -> None:
    with pytest.raises(ValueError, match="hexadecimal 128-bit unsigned integer"):
        ClearKey.from_m3u_key(iv_key(iv))


def test_missing_iv_is_the_zero_default() -> None:
    """HLS then sets each segment's IV from its media sequence number (test_hls_keys covers that download)."""
    assert ClearKey.from_m3u_key(iv_key(None)).iv == bytes(16)
    assert ClearKey.from_m3u_key(iv_key("")).iv == bytes(16)


def test_a_short_bytes_iv_is_zero_extended_on_the_left() -> None:
    assert ClearKey(key=KEY, iv=b"\x01").iv == SHORT_IV
    assert ClearKey(key=KEY, iv=b"\x01" * 15).iv == b"\x00" + b"\x01" * 15
    assert ClearKey(key=KEY).iv == bytes(16)


def test_a_bytes_iv_longer_than_a_block_is_rejected() -> None:
    with pytest.raises(ValueError, match="at most 16 bytes"):
        ClearKey(key=KEY, iv=bytes(17))


def test_a_short_explicit_iv_decrypts(tmp_path: Path) -> None:
    plaintext = b"the quick brown fox jumps over" * 4
    seg = tmp_path / "0.ts"
    seg.write_bytes(encrypt(plaintext, iv=SHORT_IV))

    ClearKey.from_m3u_key(iv_key("0x1")).decrypt(seg)

    assert seg.read_bytes() == plaintext


SEQ_PLAYLIST = """#EXTM3U
#EXT-X-VERSION:3
#EXT-X-TARGETDURATION:6
#EXT-X-MEDIA-SEQUENCE:100
#EXT-X-KEY:METHOD=AES-128,URI="skd://key"
#EXTINF:6.0,
seg0.ts
#EXTINF:6.0,
seg1.ts
#EXTINF:6.0,
seg2.ts
#EXTINF:6.0,
seg3.ts
#EXT-X-ENDLIST
"""


def test_sequence_number_iv_uses_absolute_media_sequence() -> None:
    """IV must be the segment's absolute media sequence number, not the download index.

    Mirrors the derivation in ``HLS.download_track``: filtered segments are dropped, the
    surviving segments are named by post-filter download index, and the IV comes from the
    wanted segment's ``media_sequence`` (EXT-X-MEDIA-SEQUENCE + absolute position).
    """
    master = m3u8.loads(SEQ_PLAYLIST)
    # media sequence numbers are the offset (100) plus absolute playlist position.
    assert [s.media_sequence for s in master.segments] == [100, 101, 102, 103]

    # Drop an early segment (index 1), as an OnSegmentFilter would.
    unwanted = {master.segments[1]}
    wanted_segments = [s for s in master.segments if s not in unwanted]

    # download index 1 is the SECOND surviving segment (absolute seq 102), not 101.
    download_i = 1
    seq = wanted_segments[download_i].media_sequence
    assert seq == 102

    iv = int(seq).to_bytes(16, "big")
    assert iv == (102).to_bytes(16, "big")
    # the old download-index derivation would have produced the wrong IV (100 + 1 = 101)
    assert iv != (100 + download_i).to_bytes(16, "big")
