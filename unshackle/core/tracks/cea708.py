"""CEA-708 (DTVCC) closed captions carried in the ATSC A/53 SEI user data of AVC and HEVC video.

The video's SEI NAL units are read with their presentation timestamps, the ``GA94`` cc_data in each
``user_data_registered_itu_t_t35`` message becomes DTVCC packets, and each requested caption service
(``SERVICE1`` to ``SERVICE63``) decodes into its own list of cues.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from unshackle.core import binaries
from unshackle.core.utils.subprocess import run_tool

SERVICE_ID = re.compile(r"SERVICE([1-9]|[1-5][0-9]|6[0-3])", re.IGNORECASE)
PROBE_TIMEOUT = 30
EXTRACT_TIMEOUT = 120

AVC_SEI = 6
HEVC_PREFIX_SEI = 39
HEVC_SUFFIX_SEI = 40
USER_DATA_REGISTERED_ITU_T_T35 = 4
ATSC_T35_PREFIX = b"\xb5\x00\x31GA94\x03"  # United States, ATSC provider, ATSC user identifier, cc_data()

CC_TYPE_DTVCC_DATA = 2
CC_TYPE_DTVCC_START = 3

# extra parameter bytes of each C1 command, from 0x80 (CW0) to 0x9F (DF7)
C1_PARAMS = [0] * 8 + [1, 1, 1, 1, 1, 1, 0, 0] + [2, 3, 2, 0, 0, 0, 0, 4] + [6] * 8

G2 = {
    0x20: " ",  # transparent space
    0x21: "\u00a0",  # non-breaking transparent space
    0x25: "…",
    0x2A: "Š",
    0x2C: "Œ",
    0x30: "█",
    0x31: "‘",
    0x32: "’",
    0x33: "“",
    0x34: "”",
    0x35: "•",
    0x39: "™",
    0x3A: "š",
    0x3C: "œ",
    0x3D: "℠",
    0x3F: "Ÿ",
    0x76: "⅛",
    0x77: "⅜",
    0x78: "⅝",
    0x79: "⅞",
    0x7A: "│",
    0x7B: "┐",
    0x7C: "└",
    0x7D: "─",
    0x7E: "┘",
    0x7F: "┌",
}


@dataclass
class Cue:
    start: float
    end: float
    text: str


def service_number(instream_id: str | None) -> int | None:
    """The caption service an HLS ``INSTREAM-ID`` names (``SERVICE1`` to ``SERVICE63``), else None."""
    match = SERVICE_ID.fullmatch((instream_id or "").strip().strip('"'))
    return int(match.group(1)) if match else None


def unescape_rbsp(data: bytes) -> bytes:
    """Remove the emulation prevention byte from every ``00 00 03`` sequence of a NAL unit.

    An encoder escapes every ``00 00 0x`` (x <= 3) of the payload, so each ``00 00 03`` in a valid NAL unit is one.
    """
    return data.replace(b"\x00\x00\x03", b"\x00\x00")


def nal_units(packet: bytes) -> Iterator[bytes]:
    """Split an access unit into NAL units, from Annex B start codes or the 4, 2 or 1-byte length prefixes of MP4."""
    if packet.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
        for unit in re.split(b"\x00\x00\x01", packet):
            unit = unit.rstrip(b"\x00")
            if unit:
                yield unit
        return
    for length_size in (4, 2, 1):
        units = []
        pos = 0
        while pos + length_size <= len(packet):
            size = int.from_bytes(packet[pos : pos + length_size], "big")
            pos += length_size
            units.append(packet[pos : pos + size])
            pos += size
        if pos == len(packet) and all(units):
            yield from units
            return


def cc_triplets(nal: bytes, hevc: bool) -> list[tuple[int, int, int]]:
    """The valid ``(cc_type, cc_data_1, cc_data_2)`` triplets of an SEI NAL unit's A/53 ``GA94`` messages."""
    if not nal:
        return []
    if hevc:
        if (nal[0] >> 1) & 0x3F not in (HEVC_PREFIX_SEI, HEVC_SUFFIX_SEI):
            return []
        header = 2
    else:
        if nal[0] & 0x1F != AVC_SEI:
            return []
        header = 1
    rbsp = unescape_rbsp(nal[header:])
    triplets: list[tuple[int, int, int]] = []
    pos = 0
    while pos < len(rbsp) - 1:  # the last byte holds the rbsp trailing bits
        payload_type = payload_size = 0
        while pos < len(rbsp) and rbsp[pos] == 0xFF:
            payload_type += 255
            pos += 1
        if pos >= len(rbsp):
            break
        payload_type += rbsp[pos]
        pos += 1
        while pos < len(rbsp) and rbsp[pos] == 0xFF:
            payload_size += 255
            pos += 1
        if pos >= len(rbsp):
            break
        payload_size += rbsp[pos]
        pos += 1
        payload = rbsp[pos : pos + payload_size]
        pos += payload_size
        if payload_type == USER_DATA_REGISTERED_ITU_T_T35 and payload.startswith(ATSC_T35_PREFIX):
            triplets.extend(_cc_data(payload[len(ATSC_T35_PREFIX) :]))
    return triplets


def _cc_data(data: bytes) -> list[tuple[int, int, int]]:
    if len(data) < 2 or not data[0] & 0x40:  # process_cc_data_flag
        return []
    count = data[0] & 0x1F
    body = data[2 : 2 + count * 3]  # after the em_data byte
    return [
        (body[i] & 0x03, body[i + 1], body[i + 2])
        for i in range(0, len(body) - 2, 3)
        if body[i] & 0x04  # cc_valid
    ]


@dataclass
class _Window:
    visible: bool = False
    rows: int = 1
    anchor: int = 0
    lines: list[list[str]] = field(default_factory=lambda: [[]])
    row: int = 0
    col: int = 0

    def clear(self) -> None:
        self.lines = [[] for _ in range(self.rows)]
        self.row = self.col = 0

    def write(self, char: str) -> None:
        line = self.lines[self.row]
        line.extend(" " * (self.col - len(line)))
        if self.col < len(line):
            line[self.col] = char
        else:
            line.append(char)
        self.col += 1

    def carriage_return(self) -> None:
        # shortcut: assumes left-to-right, top-to-bottom print direction, the one US broadcasters use
        if self.row + 1 < self.rows:
            self.row += 1
        else:
            self.lines = [*self.lines[1:], []]
        self.col = 0

    def text(self) -> str:
        return "\n".join(t for t in ("".join(line).strip() for line in self.lines) if t)

    def shows(self) -> bool:
        return self.visible and bool(self.text())


class _Service:
    """One caption service's eight windows, and the cues its visible text makes over time."""

    def __init__(self) -> None:
        self.windows: dict[int, _Window] = {}
        self.current: int | None = None
        self.cues: list[Cue] = []
        self.shown = ""
        self.since = 0.0
        self.replaced = False  # a window showing text was hidden or cleared since the last settle

    def screen(self) -> str:
        visible = sorted((w.anchor, n) for n, w in self.windows.items() if w.visible)
        return "\n".join(t for t in (self.windows[n].text() for _, n in visible) if t)

    def settle(self, time: float) -> None:
        """Turn a change of the visible text at ``time`` into cues; text that only grows extends its cue."""
        text = self.screen()
        replaced, self.replaced = self.replaced, False
        if text == self.shown:
            return
        if self.shown and not replaced and text.startswith(self.shown):
            self.shown = text
            return
        if self.shown:
            self.cues.append(Cue(self.since, time, self.shown))
        self.shown, self.since = text, time

    def finish(self, time: float) -> None:
        if self.shown:
            self.cues.append(Cue(self.since, max(time, self.since), self.shown))
            self.shown = ""

    def _window(self) -> _Window | None:
        return self.windows.get(self.current) if self.current is not None else None

    def _each(self, bitmap: int) -> Iterator[tuple[int, _Window]]:
        return ((n, w) for n, w in list(self.windows.items()) if bitmap >> n & 1)

    def _text(self, char: str) -> None:
        if window := self._window():
            window.write(char)

    def block(self, data: bytes) -> None:
        """Run a service block's commands and text against the windows."""
        pos = 0
        while pos < len(data):
            code = data[pos]
            pos += 1
            if code == 0x10:  # EXT1
                if pos >= len(data):
                    return
                ext = data[pos]
                pos += 1
                if ext < 0x20:
                    pos += (ext >> 3) & 0x03  # C2: 0 to 3 parameter bytes
                elif ext < 0x80:
                    if char := G2.get(ext):
                        self._text(char)
                elif ext < 0x90:
                    pos += 4 if ext < 0x88 else 5  # C3
                elif ext < 0xA0:
                    if pos < len(data):
                        pos += 1 + (data[pos] & 0x3F)  # C3 variable length
                else:
                    self._text("[CC]" if ext == 0xA0 else "_")  # G3
            elif code < 0x20:
                pos = self._c0(code, data, pos)
            elif code < 0x80:
                self._text("♪" if code == 0x7F else chr(code))
            elif code < 0xA0:
                params = data[pos : pos + C1_PARAMS[code - 0x80]]
                pos += C1_PARAMS[code - 0x80]
                if len(params) == C1_PARAMS[code - 0x80]:
                    self._c1(code, params)
            else:
                self._text(chr(code))  # G1 is ISO 8859-1

    def _c0(self, code: int, data: bytes, pos: int) -> int:
        window = self._window()
        if code == 0x18:  # P16
            char = int.from_bytes(data[pos : pos + 2], "big")
            # a surrogate is no character (e.g. EUC-KR bytes), and UTF-8 cannot write it
            if pos + 2 <= len(data) and not 0xD800 <= char <= 0xDFFF:
                self._text(chr(char))
            return pos + 2
        if code >= 0x18:
            return pos + 2
        if code >= 0x11:
            return pos + 1
        if not window:
            return pos
        if code == 0x08 and window.col:  # BS
            window.col -= 1
            del window.lines[window.row][window.col : window.col + 1]
        elif code == 0x0C:  # FF
            self.replaced |= window.shows()
            window.clear()
        elif code == 0x0D:  # CR
            window.carriage_return()
        elif code == 0x0E:  # HCR
            window.lines[window.row] = []
            window.col = 0
        return pos

    def _c1(self, code: int, params: bytes) -> None:
        if code <= 0x87:  # CWx
            if code - 0x80 in self.windows:
                self.current = code - 0x80
        elif code == 0x88:  # CLW
            for _, window in self._each(params[0]):
                self.replaced |= window.shows()
                window.clear()
        elif code == 0x89:  # DSW
            for _, window in self._each(params[0]):
                window.visible = True
        elif code == 0x8A:  # HDW
            for _, window in self._each(params[0]):
                self.replaced |= window.shows()
                window.visible = False
        elif code == 0x8B:  # TGW
            for _, window in self._each(params[0]):
                self.replaced |= window.shows()
                window.visible = not window.visible
        elif code == 0x8C:  # DLW
            for n, window in self._each(params[0]):
                self.replaced |= window.shows()
                del self.windows[n]
                if self.current == n:
                    self.current = None
        elif code == 0x8F:  # RST
            self.replaced |= any(w.shows() for w in self.windows.values())
            self.windows.clear()
            self.current = None
        elif code == 0x92:  # SPL
            if current := self._window():
                current.row = min(params[0] & 0x0F, current.rows - 1)
                current.col = params[1] & 0x3F
        elif code >= 0x98:  # DFx
            n = code - 0x98
            window = self.windows.setdefault(n, _Window())
            window.visible = bool(params[0] & 0x20)
            window.anchor = params[1] & 0x7F
            rows = (params[3] & 0x0F) + 1
            if rows != window.rows:
                window.lines = (window.lines + [[] for _ in range(rows)])[:rows]
                window.rows = rows
                window.row = min(window.row, rows - 1)
            self.current = n
        # shortcut: DLY, DLC, SPA, SPC and SWA change timing or style only, so text output ignores them


def decode(
    access_units: Iterable[tuple[float, bytes]],
    hevc: bool,
    services: Collection[int] | None = None,
) -> dict[int, list[Cue]]:
    """Decode the cues of each service in ``services`` (every service the video carries when None).

    ``access_units`` are ``(presentation time, access unit bytes)`` pairs in any order: B-frames put decode
    order out of presentation order, and captions follow presentation order. Times count from the first one.
    """
    units = sorted(access_units, key=lambda unit: unit[0])
    decoders: dict[int, _Service] = {n: _Service() for n in services or ()}
    if not units:
        return {n: [] for n in decoders}
    origin = units[0][0]
    packet = bytearray()
    size = 0

    def run_packet(data: bytes) -> None:
        pos = 1
        while pos < len(data):
            number, block_size = data[pos] >> 5, data[pos] & 0x1F
            pos += 1
            if number == 0:
                return
            if number == 7:
                if pos >= len(data):
                    return
                number = data[pos] & 0x3F
                pos += 1
            block = bytes(data[pos : pos + block_size])
            pos += block_size
            if services is None and number not in decoders:
                decoders[number] = _Service()
            if number in decoders:
                decoders[number].block(block)

    for time, data in units:
        time = round(time - origin, 6)
        for nal in nal_units(data):
            for cc_type, first, second in cc_triplets(nal, hevc):
                if cc_type == CC_TYPE_DTVCC_START:
                    size = (first & 0x3F or 64) * 2
                    packet = bytearray((first, second))
                elif cc_type == CC_TYPE_DTVCC_DATA and packet:
                    packet += bytes((first, second))
                else:
                    continue
                if len(packet) >= size:
                    run_packet(packet[:size])
                    packet.clear()
        for decoder in decoders.values():
            decoder.settle(time)

    last = units[-1][0] - origin
    end = round(last + (last - (units[-2][0] - origin) if len(units) > 1 else 0), 6)
    for decoder in decoders.values():
        decoder.finish(end)
    return {n: d.cues for n, d in sorted(decoders.items())}


def to_srt(cues: Iterable[Cue]) -> str:
    def stamp(seconds: float) -> str:
        ms = round(seconds * 1000)
        return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"

    return "".join(
        f"{n}\n{stamp(cue.start)} --> {stamp(cue.end)}\n{cue.text}\n\n" for n, cue in enumerate(cues, start=1)
    )


def read_access_units(path: Path) -> tuple[bool, list[tuple[float, bytes]]]:
    """The first video stream's codec (True for HEVC) and the SEI NAL units of each access unit, with its presentation time.

    FFmpeg puts an access unit delimiter in every access unit and keeps only those and the SEI NAL units, so no
    access unit drops out and FFprobe dumps a few bytes per frame instead of the whole video. NUT keeps each
    packet and its timestamps as they are.
    """
    if not binaries.FFMPEG or not binaries.FFProbe:
        raise OSError("ffmpeg and ffprobe are required to extract CEA-708 Closed Captions.")
    probe = run_tool(
        "ffprobe",
        [
            binaries.FFProbe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "json",
            path,
        ],
        "ffprobe cea708 codec",
        timeout=PROBE_TIMEOUT,
    )
    streams = json.loads(probe.stdout or b"{}").get("streams") or [{}]
    codec = streams[0].get("codec_name")
    if codec not in ("h264", "hevc"):
        raise ValueError(f"CEA-708 extraction needs H.264 or H.265 video, not {codec!r}")
    hevc = codec == "hevc"
    bsf = (
        "hevc_metadata=aud=insert,filter_units=pass_types=35|39|40"
        if hevc
        else "h264_metadata=aud=insert,filter_units=pass_types=6|9"
    )
    with tempfile.TemporaryDirectory(prefix="unshackle-cea708-") as tmp:
        sei = Path(tmp) / "sei.nut"
        run_tool(
            "ffmpeg",
            [
                binaries.FFMPEG,
                "-v",
                "error",
                "-nostdin",
                "-i",
                path,
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-bsf:v",
                bsf,
                "-f",
                "nut",
                sei,
            ],
            "ffmpeg cea708 sei",
            timeout=EXTRACT_TIMEOUT,
        )
        packets = run_tool(
            "ffprobe",
            [
                binaries.FFProbe,
                "-v",
                "error",
                "-show_entries",
                "packet=pts_time,data",
                "-show_data",
                "-of",
                "json",
                sei,
            ],
            "ffprobe cea708 sei",
            timeout=EXTRACT_TIMEOUT,
        )
    units = []
    for packet in json.loads(packets.stdout or b"{}").get("packets", []):
        try:
            time = float(packet["pts_time"])
        except (KeyError, ValueError):
            continue
        units.append((time, _hexdump_bytes(packet.get("data", ""))))
    return hevc, units


def _hexdump_bytes(dump: str) -> bytes:
    """The bytes of an FFprobe ``-show_data`` dump: ``offset: hex groups  ascii`` per line."""
    return bytes.fromhex("".join(line[10:49].replace(" ", "") for line in dump.splitlines()))


def extract(path: Path, services: Collection[int] | None = None) -> dict[int, list[Cue]]:
    """Decode the cues of each CEA-708 service in ``services`` from a video file (every service when None)."""
    hevc, units = read_access_units(path)
    return decode(units, hevc, services)
