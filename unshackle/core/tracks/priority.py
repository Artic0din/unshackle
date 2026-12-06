"""Ordered fallback priority lists for AUTO track selection.

AUTO takes the highest-listed value a title has. A value the list leaves out is used only when
the title has no listed one, so a priority list never skips a title.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from unshackle.core.tracks.audio import Audio
from unshackle.core.tracks.video import Video
from unshackle.core.utilities import standard_resolution

ATMOS = "ATMOS"
OTHER_CODEC = "OTHER"

# The ranges a service is asked for, so that it can return a track of each listed entry.
RANGE_REQUESTS: dict[str, tuple[Video.Range, ...]] = {
    "DV+HDR10+": (Video.Range.DV, Video.Range.HDR10P),
    "DV+HDR10": (Video.Range.DV, Video.Range.HDR10),
    "DV": (Video.Range.DV,),
    "HDR10+": (Video.Range.HDR10P,),
    "HDR10": (Video.Range.HDR10,),
    "VIVID": (Video.Range.VIVID,),
    "HLG": (Video.Range.HLG,),
    "SDR": (Video.Range.SDR,),
}
RANGE_TOKENS = {Video.Range.HDR10P: "HDR10+", Video.Range.VIVID: "VIVID"}

VIDEO_CODEC_ALIASES = {"H264": "AVC", "H265": "HEVC", "H266": "VVC"}
AUDIO_CODEC_ALIASES = {"EAC3": "EC3", "DDP": "EC3", "VORBIS": "OGG"}


def split_tokens(values: Any) -> list[str]:
    """The stripped entries of a comma-separated string or a list. None is an unset list, "" and [] an empty one."""
    if values is None:
        return []
    if isinstance(values, str):
        values = values.split(",")
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"expected a list or a comma-separated string, not {values!r}")
    return [token for token in (str(v).strip() for v in values) if token]


def parse_list(values: Any, canonical: Callable[[str], str | None], kind: str, choices: Iterable[str]) -> list[str]:
    """Each entry as its canonical name, first position kept. Raises ValueError naming an unknown entry."""
    parsed: list[str] = []
    for token in split_tokens(values):
        name = canonical(token)
        if name is None:
            raise ValueError(f"'{token}' is not a {kind}. Choices: {', '.join(choices)}")
        if name not in parsed:
            parsed.append(name)
    return parsed


def parse_range_priority(values: Any) -> list[str]:
    def canonical(token: str) -> str | None:
        name = token.upper().replace("HDR10P", "HDR10+").replace("HDR VIVID", "VIVID")
        return name if name in RANGE_REQUESTS else None

    return parse_list(values, canonical, "dynamic range", RANGE_REQUESTS)


def parse_vcodec_priority(values: Any) -> list[str]:
    by_spelling = {s.upper(): c.name for c in Video.Codec for s in (c.name, c.value)}
    by_spelling.update(VIDEO_CODEC_ALIASES, OTHER=OTHER_CODEC)
    return parse_list(values, lambda t: by_spelling.get(t.upper()), "video codec", [*Video.Codec.__members__, "OTHER"])


def parse_acodec_priority(values: Any) -> list[str]:
    by_spelling = {s.upper(): c.name for c in Audio.Codec for s in (c.name, c.value)}
    by_spelling.update(AUDIO_CODEC_ALIASES, ATMOS=ATMOS)
    return parse_list(values, lambda t: by_spelling.get(t.upper()), "audio format", [ATMOS, *Audio.Codec.__members__])


def parse_channel_priority(values: Any) -> list[str]:
    def canonical(token: str) -> str | None:
        try:
            layout = Audio.parse_channels(token)
        except (NotImplementedError, ValueError):
            return None
        return str(layout) if Audio.channel_total(layout) > 0 else None

    return parse_list(values, canonical, "channel layout", ["7.1", "5.1", "2.0", "1.0", "5.1.4"])


# Each priority list's dl param, the config section and key it falls back to, and its parser.
PRIORITY_CONFIG: dict[str, tuple[str, str, Callable[[Any], list[str]]]] = {
    "range_priority": ("video", "range_priority", parse_range_priority),
    "vcodec_priority": ("video", "codec_priority", parse_vcodec_priority),
    "acodec_priority": ("audio", "codec_priority", parse_acodec_priority),
    "audio_quality_priority": ("audio", "channel_priority", parse_channel_priority),
}


def rank(priority: Sequence[str], label: str) -> int:
    """The position of a listed label, or len(priority) for an unlisted one, which ranks after every listed one."""
    return priority.index(label) if label in priority else len(priority)


def range_token(video: Video) -> str:
    """The range_priority entry a track ranks as. A DV track that carries an HDR10 or HDR10+ base is DV+HDR10(+)."""
    if video.range == Video.Range.DV or video.dv_compatible_bitstream:
        if video.carries_hdr10plus:
            return "DV+HDR10+"
        if video.hdr10_base or video.range == Video.Range.HDR10:
            return "DV+HDR10"
        return "DV"
    return RANGE_TOKENS.get(video.range, video.range.name)


def range_formats(video: Video) -> set[str]:
    """The range formats a track carries. An HDR10+ track also carries HDR10, and a DV track with a base carries both."""
    formats = set()
    if video.range == Video.Range.DV or video.dv_compatible_bitstream:
        formats.add("DV")
    if video.carries_hdr10plus:
        formats.add("HDR10+")
    if video.carries_hdr10plus or video.hdr10_base or video.range == Video.Range.HDR10:
        formats.add("HDR10")
    return formats


def requested_ranges(range_priority: Sequence[str]) -> list[Video.Range]:
    """Every range a service must fetch to offer each listed entry, in list order."""
    return list(dict.fromkeys(r for token in range_priority for r in RANGE_REQUESTS[token]))


def prefer_videos(
    videos: list[Video], range_priority: Sequence[str], codec_priority: Sequence[str] | None
) -> list[Video]:
    """Keep the tracks of the best listed range, then codec, among tracks that differ only in those.

    Each resolution is ranked on its own. ``select_videos`` ranks each language group, so a request for en
    ranks en-GB and en-AU together. An empty ``range_priority`` means the ranges were named, so each keeps
    its own pick: an explicit ``-r HDR10,SDR`` still gets one track of each range.
    ``codec_priority`` is None when ``-v`` named the codecs, which then keep one pick each. Otherwise every
    codec competes, an unlisted one ranking as OTHER, so with no codec list the best range wins before bitrate.
    """
    if not range_priority and not codec_priority:
        return videos
    codecs = codec_priority or []

    def group(v: Video) -> tuple[Any, ...]:
        return (
            standard_resolution(v.width, v.height) or v.height,
            None if range_priority else v.range,
            v.codec if codec_priority is None else None,
        )

    def key(v: Video) -> tuple[int, int]:
        codec = v.codec.name if v.codec and v.codec.name in codecs else OTHER_CODEC
        return rank(range_priority, range_token(v)), rank(codecs, codec)

    best: dict[tuple[Any, ...], tuple[int, int]] = {}
    for v in videos:
        best[group(v)] = min(best.get(group(v), key(v)), key(v))
    return [v for v in videos if key(v) == best[group(v)]]


def audio_format_rank(track: Audio, priority: Sequence[str]) -> int:
    """An Atmos track ranks where ATMOS is listed, or as unlisted when it is not; any other track by its codec."""
    return rank(priority, ATMOS if track.atmos else track.codec.name if track.codec else "")


def channel_rank(track: Audio, priority: Sequence[str]) -> int:
    """The first listed layout the track matches, 5.1 matching 6.0 as ``-c`` does."""
    if not track.channels:
        return len(priority)
    total = math.ceil(Audio.channel_total(track.channels))
    layouts: list[str | float] = [Audio.parse_channels(layout) for layout in priority]
    return next(
        (i for i, layout in enumerate(layouts) if math.ceil(Audio.channel_total(layout)) == total), len(priority)
    )
