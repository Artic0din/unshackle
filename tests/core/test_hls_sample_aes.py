"""HLS METHOD=SAMPLE-AES with an identity key: Apple sample-level encryption of MPEG-TS and packed audio.

The unit tests decrypt NIST SP 800-38A AES-128-CBC vectors placed where Apple's specification puts the encrypted
blocks. The FFmpeg tests make real H.264 + AAC, AC-3 and E-AC-3 MPEG-TS and packed ADTS AAC, AC-3 and E-AC-3 audio,
encrypt it here as the specification says, and download it through ``HLS.download_track`` from a localhost server.
FFmpeg's own HLS SAMPLE-AES decrypter reads the encrypted H.264 + AAC fixture to the same frames, which checks the
encryptor of these tests against an implementation that is not unshackle's.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import m3u8
import pytest
import requests
from Cryptodome.Cipher import AES

from tests.core.test_resume_hls_integration import server as server  # noqa: F401
from unshackle.core import binaries
from unshackle.core.constants import DOWNLOAD_CANCELLED
from unshackle.core.drm import ClearKey, SampleAES
from unshackle.core.drm.sample_aes import (
    AUDIO,
    CLEAR_STREAM_TYPES,
    TS_PACKET_SIZE,
    VIDEO,
    audio_chains,
    audio_frames,
    crc32_mpeg2,
    decrypt_nal,
    decrypt_segment,
    es_offset,
    id3_end,
    nal_blocks,
    pat_pmt_pids,
    payload_start,
    read_pmt,
    repack,
    rewrite_audio_stream,
    transform_annexb,
    with_payload,
)
from unshackle.core.import_service import hls_playlist_kids
from unshackle.core.manifests.hls import HLS
from unshackle.core.tracks import Audio, Video
from unshackle.core.tracks.track import DownloadContext, Track
from unshackle.core.wire import reconstruct_drm, serialize_drm

# NIST SP 800-38A F.2.1 CBC-AES128.Encrypt
NIST_KEY = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
NIST_IV = bytes(range(16))
NIST_PLAIN = [
    bytes.fromhex(h)
    for h in (
        "6bc1bee22e409f96e93d7e117393172a",
        "ae2d8a571e03ac9c9eb76fac45af8e51",
        "30c81c46a35ce411e5fbc1191a0a52ef",
        "f69f2445df4f9b17ad2b417be66c3710",
    )
]
NIST_CIPHER = [
    bytes.fromhex(h)
    for h in (
        "7649abac8119b246cee98e9b12e9197d",
        "5086cb9b507219ee95db113a917678b2",
        "73bed6b8e3c1743b7116e69e22229516",
        "3ff1caa1681fac09120eca307586e1a7",
    )
]

APPLE_STREAM_TYPES = {clear: encrypted for encrypted, clear in CLEAR_STREAM_TYPES.items() if encrypted != clear}
EMULATION = re.compile(rb"\x00\x00(?=[\x00-\x03])")
SEQUENCE = 7
KEYS = {"k1": bytes(range(16)), "k2": bytes(range(32, 48))}
EXPLICIT_IV = bytes(range(100, 116))


# --- The encryptor of these tests: Apple's "MPEG-2 Stream Encryption Format for HTTP Live Streaming" ---


def cbc_encrypt_blocks(data: bytearray, offsets: list[int], key: bytes, iv: bytes) -> None:
    if offsets:
        chain = AES.new(key, AES.MODE_CBC, iv).encrypt(b"".join(data[at : at + 16] for at in offsets))
        for n, at in enumerate(offsets):
            data[at : at + 16] = chain[n * 16 : (n + 1) * 16]


def encrypt_nal(nal: bytes, key: bytes, iv: bytes) -> bytes:
    """Encrypt the 1:9 blocks of a slice NAL unit, then add emulation prevention bytes to the result."""
    if len(nal) <= 48 or nal[0] & 0x1F not in (1, 5):
        return nal
    raw = bytearray(nal)
    cbc_encrypt_blocks(raw, nal_blocks(len(raw)), key, iv)
    return EMULATION.sub(b"\x00\x00\x03", bytes(raw))


def encrypt_audio(es: bytes, key: bytes, iv: bytes) -> bytes:
    out = bytearray(es)
    for offsets in audio_chains(out):
        cbc_encrypt_blocks(out, offsets, key, iv)
    return bytes(out)


def packetize(first: bytearray, payload: bytes) -> list[bytearray]:
    """A PES payload in TS packets: the first keeps its header and adaptation field, the rest carry 184 bytes."""
    cap = TS_PACKET_SIZE - (payload_start(first) or 0)
    packets = [with_payload(first, payload[:cap])]
    header = bytearray(first[:4])
    header[1] &= 0xBF
    header[3] = (header[3] & 0xC0) | 0x10
    for at in range(cap, len(payload), 184):
        packets.append(with_payload(header + bytes(184), payload[at : at + 184]))
    return packets


def encrypt_ts(data: bytes, key: bytes, iv: bytes) -> bytes:
    """A segment with its H.264 and audio samples encrypted, a grown PES in more packets, and Apple's stream types."""
    packets = [bytearray(data[at : at + TS_PACKET_SIZE]) for at in range(0, len(data), TS_PACKET_SIZE)]
    pmt_pids: set[int] = set()
    kinds: dict[int, str] = {}
    video: dict[int, list[list[int]]] = {}
    audio: dict[int, list[int]] = {}
    for i, packet in enumerate(packets):
        pid = ((packet[1] & 0x1F) << 8) | packet[2]
        if pid == 0:
            pmt_pids |= pat_pmt_pids(packet)
        elif pid in pmt_pids:
            kinds |= read_pmt(packet, APPLE_STREAM_TYPES)
        elif pid in kinds and payload_start(packet) is not None:
            if kinds[pid] == VIDEO and packet[1] & 0x40:
                video.setdefault(pid, []).append([i])
            elif kinds[pid] == VIDEO and pid in video:
                video[pid][-1].append(i)
            elif kinds[pid] == AUDIO and (packet[1] & 0x40 or pid in audio):
                audio.setdefault(pid, []).append(i)
    for indexes in audio.values():
        rewrite_audio_stream(packets, indexes, lambda es: encrypt_audio(es, key, iv))
    slots = [[packet] for packet in packets]
    for pes_list in video.values():
        for indexes in pes_list:
            payload = b"".join(bytes(packets[i][payload_start(packets[i]) or 0 :]) for i in indexes)
            offset = es_offset(payload)
            es = payload[offset:]
            new = transform_annexb(es, lambda nal: encrypt_nal(nal, key, iv))
            header = bytearray(payload[:offset])
            if length := (header[4] << 8) | header[5]:
                header[4:6] = (length + len(new) - len(es)).to_bytes(2, "big")
            grown = packetize(packets[indexes[0]], bytes(header) + new)
            for k, i in enumerate(indexes):
                slots[i] = grown[k : k + 1]
            slots[indexes[-1]] = grown[len(indexes) - 1 :]
    return b"".join(bytes(packet) for slot in slots for packet in slot)


def renumber_continuity(segments: list[bytes]) -> list[bytes]:
    """The continuity counters of each PID counted again across `segments`, after packets were added."""
    counters: dict[int, int] = {}
    out = []
    for segment in segments:
        data = bytearray(segment)
        for at in range(0, len(data), TS_PACKET_SIZE):
            pid = ((data[at + 1] & 0x1F) << 8) | data[at + 2]
            if pid == 0x1FFF:
                continue
            if pid not in counters:
                counters[pid] = data[at + 3] & 0x0F
            elif data[at + 3] & 0x10:
                counters[pid] = (counters[pid] + 1) & 0x0F
            data[at + 3] = (data[at + 3] & 0xF0) | counters[pid]
        out.append(bytes(data))
    return out


def id3_timestamp(pts: int) -> bytes:
    """The ID3 tag with the PRIV transportStreamTimestamp that starts each packed audio segment."""
    body = b"com.apple.streaming.transportStreamTimestamp\x00" + pts.to_bytes(8, "big")
    frame = b"PRIV" + len(body).to_bytes(4, "big") + b"\x00\x00" + body
    return b"ID3\x04\x00\x00" + len(frame).to_bytes(4, "big") + frame


def without_id3(data: bytes) -> bytes:
    """`data` without the ID3 timestamp tags of its packed audio segments."""
    for n in range(3):
        data = data.replace(id3_timestamp(90000 * n), b"")
    return data


def iv_of(i: int, explicit: bool) -> bytes:
    return EXPLICIT_IV if explicit else (SEQUENCE + i).to_bytes(16, "big")


# --- Unit tests on known vectors ---


def test_an_h264_slice_decrypts_one_block_in_ten_as_one_cbc_chain() -> None:
    """A 400-byte IDR slice: 32 clear bytes, then blocks at 32, 192 and 352, with an encoder EPB in a clear run."""
    original = bytearray(b"\x65" + b"\x11" * 399)
    original[100:104] = b"\x00\x00\x03\x01"  # an emulation prevention byte the encoder wrote
    nal = bytearray(original)
    for n, at in enumerate((32, 192, 352)):
        nal[at : at + 16] = NIST_CIPHER[n]
    escaped = EMULATION.sub(b"\x00\x00\x03", bytes(nal))
    assert escaped.count(b"\x00\x00\x03\x03\x01") == 1

    decrypted = decrypt_nal(escaped, NIST_KEY, NIST_IV)

    assert [decrypted[at : at + 16] for at in (32, 192, 352)] == NIST_PLAIN[:3]
    expected = bytearray(original)
    for n, at in enumerate((32, 192, 352)):
        expected[at : at + 16] = NIST_PLAIN[n]
    assert decrypted == bytes(expected)


@pytest.mark.parametrize(
    "length, blocks",
    [(48, []), (49, [32]), (64, [32]), (65, [32]), (192, [32]), (209, [32, 192]), (208, [32])],
)
def test_the_encrypted_blocks_of_a_nal_unit(length: int, blocks: list[int]) -> None:
    """A last block of 16 bytes or fewer stays clear; a NAL unit of 48 bytes or fewer is not encrypted at all."""
    assert (nal_blocks(length) if length > 48 else []) == blocks


def test_short_and_non_slice_nal_units_stay_as_they_are() -> None:
    sps = b"\x67" + bytes(range(1, 100))
    short_slice = b"\x41" + b"\x22" * 47
    assert decrypt_nal(sps, NIST_KEY, NIST_IV) == sps
    assert decrypt_nal(short_slice, NIST_KEY, NIST_IV) == short_slice


def test_emulation_prevention_round_trips_through_the_encryptor() -> None:
    """Zero-heavy slices: the ciphertext needs new EPBs and the clear runs keep the encoder's own."""
    for seed in range(40):
        body = bytes((seed * 7 + i * 13) % 5 if i % 3 else 0 for i in range(600))
        nal = EMULATION.sub(b"\x00\x00\x03", b"\x25" + body)  # a valid escaped slice NAL unit
        encrypted = encrypt_nal(nal, KEYS["k1"], EXPLICIT_IV)
        assert len(encrypted) > len(nal)
        assert decrypt_nal(encrypted, KEYS["k1"], EXPLICIT_IV) == nal


def adts_frame(payload: bytes) -> bytes:
    length = 7 + len(payload)
    header = bytes([0xFF, 0xF1, 0x50, 0x80 | (length >> 11), (length >> 3) & 0xFF, ((length & 7) << 5) | 0x1F, 0xFC])
    return header + payload


def ac3_frame(payload: bytes) -> bytes:
    """A 48 kHz, 32 kbit/s AC-3 frame of 128 bytes (frmsizecod 0)."""
    frame = b"\x0b\x77\x00\x00\x00" + bytes([8 << 3, 0x40]) + payload
    assert len(frame) == 128
    return frame


def eac3_frame(payload: bytes) -> bytes:
    length = 16 + len(payload)
    assert length % 2 == 0  # frmsiz counts 16-bit words
    frmsiz = length // 2 - 1
    return b"\x0b\x77" + bytes([frmsiz >> 8, frmsiz & 0xFF, 0x30, 16 << 3]) + b"\x00" * 10 + payload


@pytest.mark.parametrize(
    "frame, leader",
    [
        pytest.param(lambda p: adts_frame(b"\x33" * 16 + p + b"\x44" * 5), 7 + 16, id="adts-aac"),
        pytest.param(lambda p: ac3_frame(b"\x33" * 9 + p + b"\x44" * 48), 16, id="ac-3"),
        pytest.param(lambda p: eac3_frame(p + b"\x44" * 8), 16, id="e-ac-3"),
    ],
)
def test_packed_audio_decrypts_the_nist_vector_with_the_iv_reset_per_frame(frame: Any, leader: int) -> None:
    cipher = b"".join(NIST_CIPHER)
    one = frame(cipher)
    segment = id3_timestamp(900000) + one + one

    decrypted = decrypt_segment(segment, NIST_KEY, NIST_IV)

    head = len(id3_timestamp(900000))
    assert decrypted[:head] == segment[:head]
    plain = b"".join(NIST_PLAIN)
    for start in (head, head + len(one)):
        assert decrypted[start + leader : start + leader + 64] == plain
        assert decrypted[start : start + leader] == one[:leader]
    if leader == 16 and len(one) == 128:  # AC-3: three more whole blocks continue the chain past the vector
        tail = AES.new(NIST_KEY, AES.MODE_CBC, NIST_IV).decrypt(one[16:128])
        assert decrypted[head + 16 : head + 128] == tail


def test_an_e_ac_3_audio_frame_of_several_syncframes_is_one_cbc_chain() -> None:
    """Apple 2.3.1.3: in an E-AC-3 audio frame the IV is not reset at syncframe boundaries, only at the next frame."""
    independent = eac3_frame(bytes(range(64)))
    dependent = bytearray(eac3_frame(bytes(range(64, 128))))
    dependent[2] |= 0x40  # strmtyp 1: a dependent substream of the same audio frame
    chain = AES.new(NIST_KEY, AES.MODE_CBC, NIST_IV).encrypt(independent[16:] + dependent[16:])
    again = AES.new(NIST_KEY, AES.MODE_CBC, NIST_IV).encrypt(independent[16:])
    segment = independent[:16] + chain[:64] + dependent[:16] + chain[64:] + independent[:16] + again

    assert decrypt_segment(segment, NIST_KEY, NIST_IV) == independent + dependent + independent


@pytest.mark.parametrize(
    "packet, read",
    [
        pytest.param(b"\x47\x40\x00\x10\x00\x00\xb1\x00", pat_pmt_pids, id="pat"),
        pytest.param(b"\x47\x50\x00\x10\x00\x02\xb1\x00", partial(read_pmt, stream_types=CLEAR_STREAM_TYPES), id="pmt"),
    ],
)
def test_a_psi_section_that_runs_past_its_packet_is_refused(packet: bytes, read: Any) -> None:
    """A section of 256 bytes spans TS packets; unshackle does not join them, so it fails rather than keep ciphertext."""
    with pytest.raises(ValueError, match="spans TS packets"):
        read(bytearray(packet) + b"\xff" * (TS_PACKET_SIZE - len(packet)))


def test_a_segment_that_is_neither_ts_nor_packed_audio_is_refused() -> None:
    with pytest.raises(ValueError, match="neither MPEG-TS nor"):
        decrypt_segment(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 100, NIST_KEY, NIST_IV)


def test_the_pmt_gets_its_clear_stream_types_back_with_a_valid_crc() -> None:
    section = bytearray(b"\x02\xb0\x00\x00\x01\xc1\x00\x00\xe1\x00\xf0\x00")
    section += b"\xdb\xe1\x00\xf0\x00" + b"\xcf\xe1\x01\xf0\x00" + b"\xc2\xe1\x02\xf0\x00"
    section[2] = len(section) - 3 + 4
    section += crc32_mpeg2(section).to_bytes(4, "big")
    packet = bytearray(b"\x47\x50\x00\x10\x00" + section)
    packet += b"\xff" * (TS_PACKET_SIZE - len(packet))

    kinds = read_pmt(packet, CLEAR_STREAM_TYPES)

    assert kinds == {0x100: VIDEO, 0x101: AUDIO, 0x102: AUDIO}
    assert [packet[5 + 12 + 5 * n] for n in range(3)] == [0x1B, 0x0F, 0x87]
    assert crc32_mpeg2(packet[5 : 5 + len(section)]) == 0


def test_a_shrunk_pes_keeps_its_packets_and_their_continuity_counters() -> None:
    """Each packet keeps a byte at least and its counter; the room left becomes adaptation field stuffing."""
    payload = b"\x00\x00\x01\xe0\x00\x00\x80\x00\x00" + bytes(range(256)) * 2
    packets = [bytearray(p) for p in packetize(bytearray(b"\x47\x41\x00\x10" + bytes(184)), payload)]
    for n, packet in enumerate(packets):
        packet[3] = (packet[3] & 0xF0) | n
    shrunk = payload[:-400]

    repack(packets, list(range(len(packets))), shrunk)

    assert all(len(p) == TS_PACKET_SIZE and p[0] == 0x47 for p in packets)
    assert [p[3] & 0x0F for p in packets] == list(range(len(packets)))
    assert b"".join(bytes(p[payload_start(p) or 0 :]) for p in packets) == shrunk


def test_get_drm_gives_sample_aes_for_an_identity_key_and_keeps_aes_128() -> None:
    data_key = "data:text/plain;base64,AAECAwQFBgcICQoLDA0ODw=="
    sample = m3u8.model.Key("SAMPLE-AES", "", data_key, iv="0x" + EXPLICIT_IV.hex(), keyformat="identity")
    aes = m3u8.model.Key("AES-128", "", data_key)

    drm = HLS.get_drm(sample)

    assert type(drm) is SampleAES
    assert drm.key == bytes(range(16)) and drm.iv == EXPLICIT_IV
    assert type(HLS.get_drm(aes)) is ClearKey
    assert HLS.get_supported_key([sample]) is sample
    with pytest.raises(NotImplementedError):  # fMP4 SAMPLE-AES is CENC cbcs
        HLS.get_supported_key([sample], fmp4=True)
    with pytest.raises(ValueError, match="not a ClearKey key"):
        ClearKey.from_m3u_key(sample)
    fairplay = m3u8.model.Key("SAMPLE-AES", "", "skd://a", keyformat="com.apple.streamingkeydelivery")
    with pytest.raises(NotImplementedError):
        HLS.get_drm(fairplay)


@pytest.mark.parametrize("iv", ["0x1", "0X01"])
def test_a_short_explicit_iv_decrypts_packed_audio(tmp_path: Path, iv: str) -> None:
    """RFC 8216 §4.3.2.4: IV=0x1 is the 128-bit integer 1, so 15 zero bytes then 01."""
    data_key = "data:text/plain;base64,AAECAwQFBgcICQoLDA0ODw=="
    drm = HLS.get_drm(m3u8.model.Key("SAMPLE-AES", "", data_key, iv=iv, keyformat="identity"))
    short_iv = (1).to_bytes(16, "big")
    clear = id3_timestamp(900000) + adts_frame(bytes(range(64)) * 2)
    head = id3_end(clear, 0)
    segment = tmp_path / "0.aac"
    segment.write_bytes(clear[:head] + encrypt_audio(clear[head:], KEYS["k1"], short_iv))

    assert type(drm) is SampleAES and drm.iv == short_iv
    drm.decrypt(segment)

    assert segment.read_bytes() == clear


def test_a_remote_client_takes_the_sample_aes_entry_of_a_track() -> None:
    """Like AES-128, the client reads the key from the playlist again, so the entry neither stops the title nor rebuilds."""
    assert reconstruct_drm(serialize_drm([SampleAES(bytes(16), EXPLICIT_IV)])) == []


def test_the_master_identity_sample_aes_session_key_is_not_fetched_before_track_selection(monkeypatch: Any) -> None:
    """The key plan of the media playlist fetches it with the download session, which holds the service cookies."""

    class NoFetch(requests.Session):
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("fetched the SAMPLE-AES key with a session that has no service cookies")

    monkeypatch.setattr("unshackle.core.manifests.hls.run_proxy.fallback_session", NoFetch)
    key = m3u8.model.SessionKey("SAMPLE-AES", "https://keys.example/", "key", keyformat="identity")

    assert HLS.get_all_drm([key]) == []


def test_an_import_takes_no_exported_key_for_an_identity_sample_aes_playlist() -> None:
    """Like AES-128, the download fetches the key from its URI, so an import requests no key and names no KID."""
    requested: list[str] = []

    def get(url: str, headers: Any = None) -> Any:
        requested.append(url)
        return SimpleNamespace(text=playlist("seg.ts", PLANS["rotation"]), ok=True, content=b"")

    track = SimpleNamespace(id="vid", url="https://example.test/media.m3u8", held_playlist=lambda: None)
    track.playlist_text = partial(Track.playlist_text, track)

    assert hls_playlist_kids(track, SimpleNamespace(get=get)) is None
    assert requested == ["https://example.test/media.m3u8"]


# --- Real FFmpeg media, downloaded through HLS.download_track ---

needs_ffmpeg = pytest.mark.skipif(not (binaries.FFMPEG and binaries.FFProbe), reason="requires ffmpeg and ffprobe")


def ffmpeg(*args: str | Path) -> subprocess.CompletedProcess[str]:
    assert binaries.FFMPEG
    return subprocess.run([binaries.FFMPEG, "-nostdin", "-y", *map(str, args)], capture_output=True, text=True)


def decode_errors(path: Path, *pre: str) -> str:
    """The FFmpeg errors of a full decode of `path`; empty when it decodes cleanly."""
    run = ffmpeg("-v", "error", *pre, "-i", path, "-f", "null", "-")
    return run.stderr.strip() or ("" if run.returncode == 0 else f"exit {run.returncode}")


def frame_hashes(path: Path, *pre: str) -> list[tuple[str, str]]:
    """The stream and MD5 of each decoded frame of `path`, in decode order."""
    run = ffmpeg("-v", "error", *pre, "-i", path, "-f", "framemd5", "-")
    lines = [line.split(",") for line in run.stdout.splitlines() if line and not line.startswith("#")]
    return [(fields[0].strip(), fields[-1].strip()) for fields in lines]


def frame_counts(path: Path) -> dict[str, int]:
    """The frames FFprobe decodes per stream type."""
    assert binaries.FFProbe
    run = subprocess.run(
        [binaries.FFProbe, "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,nb_read_frames"]
        + ["-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return {kind: int(count) for kind, count in (line.split(",") for line in run.stdout.split())}


SINE = ("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3")
HLS_OUT = ("-f", "hls", "-hls_time", "1", "-hls_playlist_type", "vod", "-hls_segment_filename")


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[bytes]]:
    """Three clear segments of each fixture, made by FFmpeg.

    The H.264 is lossless (qp 0) so its slices carry hundreds of emulation prevention bytes. Packed audio segments are
    whole frames of an FFmpeg elementary stream, each after an ID3 timestamp tag as HLS packed audio has.
    """
    if not (binaries.FFMPEG and binaries.FFProbe):
        pytest.skip("requires ffmpeg and ffprobe")
    root = tmp_path_factory.mktemp("sample_aes_media")
    video = ("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=3")
    jobs = {
        "h264-aac.ts": [*video, *SINE, "-c:v", "libx264", "-qp", "0", "-g", "25", "-c:a", "aac", *HLS_OUT],
        "ac3.ts": [*SINE, "-c:a", "ac3", *HLS_OUT],
        "eac3.ts": [*SINE, "-c:a", "eac3", *HLS_OUT],
        "adts.aac": [*SINE, "-c:a", "aac", "-f", "adts"],
        "raw.ac3": [*SINE, "-c:a", "ac3", "-f", "ac3"],
        "raw.ec3": [*SINE, "-c:a", "eac3", "-f", "eac3"],
    }
    out: dict[str, list[bytes]] = {}
    for name, args in jobs.items():
        if name.endswith(".ts"):
            stem = root / name.removesuffix(".ts")
            run = ffmpeg(*args, f"{stem}_%d.ts", f"{stem}.m3u8")
            assert run.returncode == 0, run.stderr
            out[name] = [Path(f"{stem}_{i}.ts").read_bytes() for i in range(3)]
            assert not Path(f"{stem}_3.ts").exists()
        else:
            run = ffmpeg(*args, root / name)
            assert run.returncode == 0, run.stderr
            stream = (root / name).read_bytes()
            frames = list(audio_frames(stream))
            assert sum(length for _, length, _ in frames) == len(stream)
            cuts = [frames[len(frames) * n // 3][0] for n in range(3)] + [len(stream)]
            out[name] = [id3_timestamp(90000 * n) + stream[cuts[n] : cuts[n + 1]] for n in range(3)]
    return out


@pytest.fixture(autouse=True)
def not_cancelled() -> Iterator[None]:
    DOWNLOAD_CANCELLED.clear()
    yield
    DOWNLOAD_CANCELLED.clear()


def encrypt_segments(name: str, segments: list[bytes], plan: list[tuple[str | None, bool]]) -> list[bytes]:
    """`segments` with segment i under the key and IV kind of plan[i]; a None key leaves it clear."""
    out = []
    for i, (segment, (key, explicit)) in enumerate(zip(segments, plan, strict=True)):
        if key is None:
            out.append(segment)
        elif name.endswith(".ts"):
            out.append(encrypt_ts(segment, KEYS[key], iv_of(i, explicit)))
        else:
            head = id3_end(segment, 0)
            out.append(segment[:head] + encrypt_audio(segment[head:], KEYS[key], iv_of(i, explicit)))
    return renumber_continuity(out) if name.endswith(".ts") else out


def key_line(key: str, explicit: bool) -> str:
    iv = f",IV=0x{EXPLICIT_IV.hex()}" if explicit else ""
    keyformat = ',KEYFORMAT="identity"' if key == "k2" else ""
    return f'#EXT-X-KEY:METHOD=SAMPLE-AES,URI="{key}"{iv}{keyformat}'


def playlist(name: str, plan: list[tuple[str | None, bool]]) -> str:
    lines = ["#EXTM3U", "#EXT-X-VERSION:5", "#EXT-X-TARGETDURATION:1", f"#EXT-X-MEDIA-SEQUENCE:{SEQUENCE}"]
    current: tuple[str | None, bool] | None = None
    for i, (key, explicit) in enumerate(plan):
        if (key, explicit) != current:
            lines.append("#EXT-X-KEY:METHOD=NONE" if key is None else key_line(key, explicit))
            current = (key, explicit)
        lines += ["#EXTINF:1.0,", f"s{i}{Path(name).suffix}"]
    return "\n".join([*lines, "#EXT-X-ENDLIST", ""])


PLANS = {
    # explicit IV, a clear METHOD=NONE span, then another key with the media sequence number as each IV
    "rotation": [("k1", True), (None, False), ("k2", False)],
    "one-key-sequence-iv": [("k1", False)] * 3,
    "one-key-explicit-iv": [("k1", True)] * 3,
}
CODECS = {
    "h264-aac.ts": (Video, Video.Codec.AVC),
    "ac3.ts": (Audio, Audio.Codec.AC3),
    "eac3.ts": (Audio, Audio.Codec.EC3),
    "adts.aac": (Audio, Audio.Codec.AAC),
    "raw.ac3": (Audio, Audio.Codec.AC3),
    "raw.ec3": (Audio, Audio.Codec.EC3),
}


@needs_ffmpeg
@pytest.mark.parametrize("plan", PLANS, ids=list(PLANS))
@pytest.mark.parametrize("name", CODECS, ids=list(CODECS))
def test_download_track_decrypts_real_media_to_the_clear_frames(
    server: Any, tmp_path: Path, media: dict[str, list[bytes]], name: str, plan: str
) -> None:
    clear = media[name]
    encrypted = encrypt_segments(name, clear, PLANS[plan])
    suffix = Path(name).suffix
    server.routes |= {f"/{key}": value for key, value in KEYS.items()}
    server.routes["/media.m3u8"] = playlist(name, PLANS[plan]).encode()
    server.routes |= {f"/s{i}{suffix}": segment for i, segment in enumerate(encrypted)}
    kind, codec = CODECS[name]
    track = kind(
        url=f"http://127.0.0.1:{server.server_address[1]}/media.m3u8",
        language="en",
        descriptor=Track.Descriptor.HLS,
        codec=codec,
    )
    ctx = DownloadContext(
        save_path=tmp_path / f"out{suffix}",
        save_dir=tmp_path / "segments",
        progress=lambda **_: None,
        session=requests.Session(),
        license_widevine=lambda *a, **k: pytest.fail("SAMPLE-AES with an identity key needs no licence"),
        max_workers=2,
    )

    HLS.download_track(track, ctx)

    output = ctx.save_path.read_bytes()
    assert server.requests.count("/k1") == 1
    if not name.endswith(".ts"):
        assert output == b"".join(clear)
    # FFmpeg reports errors at an ID3 tag inside an elementary audio stream, so packed audio decodes without them
    paths = {}
    for label, data in (("output", output), ("clear", b"".join(clear)), ("encrypted", b"".join(encrypted))):
        paths[label] = tmp_path / f"{label}{suffix}"
        paths[label].write_bytes(without_id3(data))
    assert decode_errors(paths["output"]) == ""
    assert decode_errors(paths["encrypted"]) != ""
    assert frame_hashes(paths["output"]) == frame_hashes(paths["clear"])
    counts = frame_counts(paths["output"])
    assert counts == frame_counts(paths["clear"])
    assert counts.get("video", 75) == 75  # 3 s at 25 fps
    assert counts["audio"] >= 90  # about 3 s of 1024- or 1536-sample frames at 48 kHz


@needs_ffmpeg
def test_ffmpeg_hls_sample_aes_reads_the_encrypted_fixture_to_the_clear_frames(
    tmp_path: Path, media: dict[str, list[bytes]]
) -> None:
    """FFmpeg's own SAMPLE-AES decrypter agrees with the encryptor of these tests.

    FFmpeg decrypts each PES with the key and IV of the segment it reads when the PES ends, which for the last PES of a
    segment is the next one, and at end of file leaves the last PES as it is. So the check uses one key and one IV,
    and the last two video frames may differ.
    """
    clear = media["h264-aac.ts"]
    plan = PLANS["one-key-explicit-iv"]
    for i, segment in enumerate(encrypt_segments("h264-aac.ts", clear, plan)):
        (tmp_path / f"s{i}.ts").write_bytes(segment)
    for key, value in KEYS.items():
        (tmp_path / key).write_bytes(value)
    (tmp_path / "media.m3u8").write_text(playlist("h264-aac.ts", plan))
    (tmp_path / "clear.ts").write_bytes(b"".join(clear))

    theirs = frame_hashes(tmp_path / "media.m3u8", "-allowed_extensions", "ALL")
    ours = frame_hashes(tmp_path / "clear.ts")

    assert len(theirs) == len(ours)
    last_video = [n for n, (stream, _) in enumerate(ours) if stream == "0"][-2:]
    assert {n for n, pair in enumerate(zip(theirs, ours, strict=True)) if pair[0] != pair[1]} <= set(last_video)
