"""HLS METHOD=SAMPLE-AES with an identity key: Apple sample-level encryption of MPEG-TS and packed audio segments.

Apple's "MPEG-2 Stream Encryption Format for HTTP Live Streaming" encrypts samples, not whole segments, with
AES-128-CBC and the segment IV, reset at each NAL unit and each audio frame:

- H.264: a NAL unit of type 1 or 5 longer than 48 bytes keeps its first 32 bytes clear, then encrypts one 16-byte
  block of each 160 bytes (1 encrypted, 9 clear) as one CBC chain. A last block of 16 bytes or fewer stays clear.
  Emulation prevention bytes are added after encryption, so they are removed before decryption.
- ADTS AAC: the ADTS header and the next 16 bytes stay clear, then every whole 16-byte block is encrypted.
- AC-3 and E-AC-3: the first 16 bytes of the syncframe stay clear, then every whole 16-byte block is encrypted. The
  syncframes of one E-AC-3 audio frame are one CBC chain: the IV is reset only at the next audio frame.

In MPEG-TS the encrypted elementary streams carry their own stream types (0xDB, 0xCF, 0xC1, 0xC2); the decrypted
segment gets the clear stream types back so muxers read it as plain H.264, AAC, AC-3 or E-AC-3.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from pathlib import Path

from Cryptodome.Cipher import AES

from unshackle.core.drm.clearkey import SYNC_BYTE, TS_PACKET_SIZE, ClearKey
from unshackle.core.utilities import log_event

VIDEO = "avc"
AUDIO = "audio"

# PMT stream_type -> (kind, clear stream_type) for the encrypted and the clear stream types
STREAM_TYPES: dict[int, tuple[str, int]] = {
    0x1B: (VIDEO, 0x1B),
    0xDB: (VIDEO, 0x1B),
    0x0F: (AUDIO, 0x0F),
    0xCF: (AUDIO, 0x0F),
    0x81: (AUDIO, 0x81),
    0xC1: (AUDIO, 0x81),
    0x87: (AUDIO, 0x87),
    0xC2: (AUDIO, 0x87),
}
CLEAR_STREAM_TYPES = {encrypted: clear for encrypted, (_, clear) in STREAM_TYPES.items()}

NAL_CLEAR_LEADER = 32
NAL_MIN_ENCRYPTED = 48
NAL_STRIPE = 160  # one encrypted 16-byte block, then 144 clear bytes
AUDIO_CLEAR_LEADER = 16

# AC-3 nominal bit rates in kbit/s, each listed for two frmsizecod values (ATSC A/52 table 5.18)
AC3_BITRATES = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640)
AC3_SAMPLE_RATES = (48000, 44100, 32000)

Transform = Callable[[bytes], bytes]


def remove_emulation_prevention(nal: bytes) -> bytes:
    """`nal` without its emulation prevention bytes: each 0x03 after two zero bytes."""
    return nal.replace(b"\x00\x00\x03", b"\x00\x00")


def nal_blocks(length: int) -> list[int]:
    """The offsets of the encrypted 16-byte blocks of an unescaped NAL unit of `length` bytes."""
    return list(range(NAL_CLEAR_LEADER, length - AES.block_size, NAL_STRIPE))


def cbc_decrypt_blocks(data: bytearray, offsets: list[int], key: bytes, iv: bytes) -> None:
    """Decrypt the 16-byte blocks at `offsets` of `data` in place, as one CBC chain from `iv`."""
    if not offsets:
        return
    chain = b"".join(data[at : at + AES.block_size] for at in offsets)
    clear = AES.new(key, AES.MODE_CBC, iv).decrypt(chain)
    for n, at in enumerate(offsets):
        data[at : at + AES.block_size] = clear[n * AES.block_size : (n + 1) * AES.block_size]


def decrypt_nal(nal: bytes, key: bytes, iv: bytes) -> bytes:
    """A NAL unit with its SAMPLE-AES blocks decrypted; one that is not an encrypted slice comes back as it is."""
    if len(nal) <= NAL_MIN_ENCRYPTED or nal[0] & 0x1F not in (1, 5):
        return nal
    raw = bytearray(remove_emulation_prevention(nal))
    cbc_decrypt_blocks(raw, nal_blocks(len(raw)), key, iv)
    return bytes(raw)


def transform_annexb(es: bytes, nal_fn: Transform) -> bytes:
    """`es`, an H.264 Annex B byte stream, with `nal_fn` applied to each NAL unit; start codes and zeros stay."""
    starts = []
    at = es.find(b"\x00\x00\x01")
    while at != -1:
        starts.append(at + 3)
        at = es.find(b"\x00\x00\x01", at + 3)
    if not starts:
        return es
    out = bytearray(es[: starts[0]])
    for n, start in enumerate(starts):
        last = n + 1 == len(starts)
        nal = es[start : len(es) if last else starts[n + 1] - 3]
        body = nal.rstrip(b"\x00")  # trailing zeros belong to the next start code
        out += (nal_fn(body) if body else body) + nal[len(body) :]
        if not last:
            out += b"\x00\x00\x01"
    return bytes(out)


def id3_end(data: bytes | bytearray, at: int) -> int:
    """The end of the ID3v2 tag at `at`, or `at` when none starts there."""
    if data[at : at + 3] != b"ID3" or len(data) < at + 10:
        return at
    size = (data[at + 6] << 21) | (data[at + 7] << 14) | (data[at + 8] << 7) | data[at + 9]
    footer = 10 if data[at + 5] & 0x10 else 0
    return at + 10 + size + footer


def audio_frame(data: bytes | bytearray, at: int) -> tuple[int, int] | None:
    """The length and the clear leader of the ADTS AAC, AC-3 or E-AC-3 frame at `at`, or None for no frame header."""
    if len(data) < at + 7:
        return None
    b = data[at : at + 7]
    if b[0] == 0xFF and b[1] & 0xF6 == 0xF0:
        header = 7 if b[1] & 0x01 else 9
        length = ((b[3] & 0x03) << 11) | (b[4] << 3) | (b[5] >> 5)
        return (length, header + AUDIO_CLEAR_LEADER) if length > header else None
    if b[0] == 0x0B and b[1] == 0x77:
        bsid = b[5] >> 3
        if bsid <= 10:
            fscod, frmsizecod = b[4] >> 6, b[4] & 0x3F
            if fscod == 3 or frmsizecod >= 2 * len(AC3_BITRATES):
                return None
            # words per 1536-sample frame = kbit/s * 96000 / rate; 44.1 kHz rounds down and pads odd codes by one
            words = AC3_BITRATES[frmsizecod >> 1] * 96000 // AC3_SAMPLE_RATES[fscod]
            if fscod == 1:
                words += frmsizecod & 1
            return words * 2, AUDIO_CLEAR_LEADER
        if bsid <= 16:
            return (((b[2] & 0x07) << 8 | b[3]) + 1) * 2, AUDIO_CLEAR_LEADER
    return None


def audio_frames(data: bytes | bytearray, at: int = 0) -> Iterator[tuple[int, int, int]]:
    """The start, length and clear leader of each whole audio frame of `data` from `at`, past ID3 tags and junk."""
    while at < len(data):
        if (end := id3_end(data, at)) != at:
            at = end
            continue
        frame = audio_frame(data, at)
        if frame is None:
            at += 1
            continue
        length, leader = frame
        if at + length > len(data):
            return
        yield at, length, leader
        at += length


def eac3_syncframe(data: bytes | bytearray, at: int) -> tuple[bool, int] | None:
    """Whether the E-AC-3 syncframe at `at` is of independent substream 0, and its audio blocks; None for no E-AC-3."""
    b = data[at : at + 6]
    if b[:2] != b"\x0b\x77" or not 10 < b[5] >> 3 <= 16:
        return None
    first = b[2] >> 6 != 1 and not (b[2] >> 3) & 0x07
    return first, 6 if b[4] >> 6 == 3 else (1, 2, 3, 6)[(b[4] >> 4) & 0x03]


def audio_chains(data: bytes | bytearray) -> list[list[int]]:
    """The offsets of the encrypted 16-byte blocks of each audio frame of `data`, each frame one CBC chain.

    An E-AC-3 audio frame is six audio blocks of independent substream 0 with the syncframes of the other substreams,
    so the next one starts at a syncframe of independent substream 0 once six blocks have passed.
    """
    chains: list[list[int]] = []
    blocks = 0
    for start, length, leader in audio_frames(data):
        offsets = [start + leader + n * AES.block_size for n in range((length - leader) // AES.block_size)]
        eac3 = eac3_syncframe(data, start)
        if eac3 and chains and not (eac3[0] and blocks >= 6):
            chains[-1] += offsets
        else:
            chains.append(offsets)
            blocks = 0
        if eac3 and eac3[0]:
            blocks += eac3[1]
    return chains


def decrypt_audio(es: bytes, key: bytes, iv: bytes) -> bytes:
    """An ADTS AAC, AC-3 or E-AC-3 stream with each SAMPLE-AES audio frame decrypted, the IV reset per frame."""
    out = bytearray(es)
    for offsets in audio_chains(out):
        cbc_decrypt_blocks(out, offsets, key, iv)
    return bytes(out)


def payload_start(packet: bytes | bytearray) -> int | None:
    """The offset of the payload of a TS packet, or None when it has none."""
    afc = (packet[3] >> 4) & 0x03
    if not afc & 0x01:
        return None
    start = 4 + (1 + packet[4] if afc & 0x02 else 0)
    if start > TS_PACKET_SIZE:
        raise ValueError("SAMPLE-AES: a TS adaptation field is longer than its packet")
    return start


def with_payload(packet: bytes | bytearray, chunk: bytes) -> bytearray:
    """`packet` carrying `chunk`, which is no longer than its payload, with the room left as adaptation stuffing."""
    afc = (packet[3] >> 4) & 0x03
    body = bytes(packet[5 : 5 + packet[4]]) if afc & 0x02 else b""  # flags, fields and stuffing of the old field
    room = TS_PACKET_SIZE - 4 - len(chunk)
    header = bytearray(packet[:4])
    if room == 0:
        header[3] = (header[3] & 0xCF) | 0x10
        return header + chunk
    header[3] = (header[3] & 0xCF) | 0x30
    if room == 1:
        return header + b"\x00" + chunk
    body = body or b"\x00"
    return header + bytes([room - 1]) + body + b"\xff" * (room - 1 - len(body)) + chunk


def repack(packets: list[bytearray], indexes: list[int], payload: bytes) -> None:
    """Put `payload` into the packets at `indexes` in order, each keeping one byte at least, and stuff the rest."""
    at = 0
    for n, i in enumerate(indexes):
        start = payload_start(packets[i])
        assert start is not None
        size = min(TS_PACKET_SIZE - start, len(payload) - at - (len(indexes) - n - 1))
        if size < 1:
            raise ValueError("SAMPLE-AES: a decrypted PES is too short for its TS packets")
        packets[i] = with_payload(packets[i], payload[at : at + size])
        at += size
    if at != len(payload):
        raise ValueError("SAMPLE-AES: a decrypted PES is longer than its TS packets")


def section_at(packet: bytearray) -> int | None:
    """The offset of the PSI section that starts in `packet`, or None when none starts there."""
    start = payload_start(packet)
    if start is None or not packet[1] & 0x40:
        return None
    return start + 1 + packet[start]


def crc32_mpeg2(data: bytes | bytearray) -> int:
    """The MPEG-2 CRC-32 of a PSI section."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7 if crc & 0x80000000 else crc << 1) & 0xFFFFFFFF
    return crc


def section_end(packet: bytearray, at: int) -> int:
    """The end of the section at `at` before its CRC.

    Raises ValueError for a section that runs past the packet: its PIDs would go unread and their samples encrypted.
    """
    end = at + 3 + (((packet[at + 1] & 0x0F) << 8) | packet[at + 2])
    if end > TS_PACKET_SIZE:
        raise ValueError("SAMPLE-AES: a PAT or PMT section spans TS packets")
    return end - 4


def pat_pmt_pids(packet: bytearray) -> set[int]:
    """The PMT PIDs that the PAT in `packet` names."""
    at = section_at(packet)
    if at is None or packet[at] != 0x00:
        return set()
    end = section_end(packet, at)
    return {
        ((packet[i + 2] & 0x1F) << 8) | packet[i + 3]
        for i in range(at + 8, end - 3, 4)
        if packet[i] << 8 | packet[i + 1]  # program 0 names the network PID
    }


def read_pmt(packet: bytearray, stream_types: dict[int, int]) -> dict[int, str]:
    """The video and audio PIDs of the PMT in `packet`, with each stream type in `stream_types` rewritten.

    The CRC of the section is written again when a stream type changes.
    """
    at = section_at(packet)
    if at is None or packet[at] != 0x02:
        return {}
    end = section_end(packet, at)
    kinds: dict[int, str] = {}
    i = at + 12 + (((packet[at + 10] & 0x0F) << 8) | packet[at + 11])
    changed = False
    while i + 5 <= end:
        stream_type = packet[i]
        pid = ((packet[i + 1] & 0x1F) << 8) | packet[i + 2]
        if stream_type in STREAM_TYPES:
            kinds[pid] = STREAM_TYPES[stream_type][0]
        if stream_type in stream_types:
            packet[i] = stream_types[stream_type]
            changed = True
        i += 5 + (((packet[i + 3] & 0x0F) << 8) | packet[i + 4])
    if changed:
        packet[end : end + 4] = crc32_mpeg2(packet[at:end]).to_bytes(4, "big")
    return kinds


def es_offset(payload: bytes | bytearray) -> int:
    """The offset of the elementary stream data in a PES payload that starts with its PES header."""
    if payload[:3] != b"\x00\x00\x01" or len(payload) < 9:
        raise ValueError("SAMPLE-AES: a TS packet starts a PES with no PES header")
    offset = 9 + payload[8]
    if offset > len(payload):
        raise ValueError("SAMPLE-AES: a PES header runs past its first TS packet")
    return offset


def rewrite_video_pes(packets: list[bytearray], indexes: list[int], video: Transform) -> None:
    """Apply `video` to the elementary stream of the PES in the packets at `indexes`, repacking it when it shrinks."""
    starts = [payload_start(packets[i]) or 0 for i in indexes]
    payload = b"".join(bytes(packets[i][start:]) for i, start in zip(indexes, starts, strict=True))
    offset = es_offset(packets[indexes[0]][starts[0] :])
    es = payload[offset:]
    new = video(es)
    if new == es:
        return
    header = bytearray(payload[:offset])
    if pes_length := (header[4] << 8) | header[5]:
        header[4:6] = (pes_length + len(new) - len(es)).to_bytes(2, "big")
    new_payload = bytes(header) + new
    if len(new_payload) == len(payload):
        at = 0
        for i, start in zip(indexes, starts, strict=True):
            size = TS_PACKET_SIZE - start
            packets[i][start:] = new_payload[at : at + size]
            at += size
    else:
        repack(packets, indexes, new_payload)


def rewrite_audio_stream(packets: list[bytearray], indexes: list[int], audio: Transform) -> None:
    """Apply `audio`, which keeps the length, to the elementary stream of one PID across its PES packets.

    Frames run on across PES boundaries, so the stream is read whole and each byte goes back where it came from.
    """
    pieces: list[tuple[int, int]] = []
    for i in indexes:
        start = payload_start(packets[i])
        assert start is not None
        if packets[i][1] & 0x40:
            start += es_offset(packets[i][start:])
        pieces.append((i, start))
    es = b"".join(bytes(packets[i][start:]) for i, start in pieces)
    new = audio(es)
    if len(new) != len(es):
        raise ValueError("SAMPLE-AES: audio decryption changed the stream length")
    at = 0
    for i, start in pieces:
        size = TS_PACKET_SIZE - start
        packets[i][start:] = new[at : at + size]
        at += size


def rewrite_ts(data: bytes, video: Transform, audio: Transform, stream_types: dict[int, int]) -> bytes:
    """An MPEG-TS segment with `video` applied to each H.264 PES and `audio` to each audio stream.

    Each PMT stream type in `stream_types` is rewritten. Packets of a stream before its first PES start belong to a
    PES of an earlier segment and stay as they are.
    """
    if len(data) % TS_PACKET_SIZE:
        raise ValueError(f"SAMPLE-AES: the MPEG-TS segment length ({len(data)}) is not a multiple of {TS_PACKET_SIZE}")
    packets = [bytearray(data[at : at + TS_PACKET_SIZE]) for at in range(0, len(data), TS_PACKET_SIZE)]
    pmt_pids: set[int] = set()
    kinds: dict[int, str] = {}
    video_pes: dict[int, list[int]] = {}
    audio_packets: dict[int, list[int]] = {}
    video_done: list[tuple[int, list[int]]] = []

    for i, packet in enumerate(packets):
        if packet[0] != SYNC_BYTE:
            raise ValueError(f"SAMPLE-AES: TS packet {i} has no sync byte")
        pid = ((packet[1] & 0x1F) << 8) | packet[2]
        unit_start = bool(packet[1] & 0x40)
        if pid == 0:
            pmt_pids |= pat_pmt_pids(packet)
        elif pid in pmt_pids:
            kinds |= read_pmt(packet, stream_types)
        elif pid in kinds and payload_start(packet) is not None:
            if kinds[pid] == VIDEO:
                if unit_start:
                    if pid in video_pes:
                        video_done.append((pid, video_pes[pid]))
                    video_pes[pid] = [i]
                elif pid in video_pes:
                    video_pes[pid].append(i)
            elif unit_start or pid in audio_packets:
                audio_packets.setdefault(pid, []).append(i)

    for _, indexes in [*video_done, *video_pes.items()]:
        rewrite_video_pes(packets, indexes, video)
    for indexes in audio_packets.values():
        rewrite_audio_stream(packets, indexes, audio)
    return b"".join(packets)


def is_ts(data: bytes) -> bool:
    """Whether `data` looks like MPEG-TS: whole 188-byte packets that start with the sync byte."""
    return bool(data) and len(data) % TS_PACKET_SIZE == 0 and data[0] == SYNC_BYTE


def decrypt_segment(data: bytes, key: bytes, iv: bytes) -> bytes:
    """A SAMPLE-AES MPEG-TS or packed audio (ADTS AAC, AC-3, E-AC-3) segment, decrypted.

    Raises ValueError for any other format, such as fragmented MP4, rather than pass ciphertext through.
    """
    if is_ts(data):
        return rewrite_ts(
            data,
            lambda es: transform_annexb(es, lambda nal: decrypt_nal(nal, key, iv)),
            lambda es: decrypt_audio(es, key, iv),
            CLEAR_STREAM_TYPES,
        )
    at = 0
    while (end := id3_end(data, at)) != at:
        at = end
    if audio_frame(data, at) is None:
        raise ValueError("SAMPLE-AES: the segment is neither MPEG-TS nor ADTS AAC, AC-3 or E-AC-3 audio")
    return data[:at] + decrypt_audio(data[at:], key, iv)


class SampleAES(ClearKey):
    """HLS METHOD=SAMPLE-AES with an identity key: decrypts the samples of each MPEG-TS or packed audio segment."""

    @staticmethod
    def accepts(method: str) -> bool:
        return method == "SAMPLE-AES"

    def decrypt(self, path: Path) -> None:
        """Decrypt the SAMPLE-AES segment at `path` in place with the key and the IV in force."""
        if not path or not path.exists():
            raise ValueError("Tried to decrypt a file that does not exist.")
        data = path.read_bytes()
        if not data:
            return
        log_event(
            "drm_decrypt",
            level="DEBUG",
            message=f"Decrypting {path.name} with SAMPLE-AES",
            drm_type="SampleAES",
            file=path.name,
        )
        decrypted = decrypt_segment(data, self.key, self.iv[: AES.block_size])
        decrypted_path = path.with_suffix(f".decrypted{path.suffix}")
        try:
            decrypted_path.write_bytes(decrypted)
            decrypted_path.replace(path)
        finally:
            with contextlib.suppress(OSError):
                decrypted_path.unlink(missing_ok=True)


__all__ = ("SampleAES", "decrypt_segment")
