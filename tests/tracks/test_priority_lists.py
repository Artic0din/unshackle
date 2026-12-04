"""Fallback priority lists: parsing, the range a track ranks by, and the AUTO picks they drive."""

from __future__ import annotations

import re
from typing import Any, Optional

import pytest

from unshackle.core.tracks import Audio, Tracks, Video
from unshackle.core.tracks.priority import (
    parse_acodec_priority,
    parse_channel_priority,
    parse_range_priority,
    parse_vcodec_priority,
    prefer_videos,
    range_token,
    requested_ranges,
)
from unshackle.core.tracks.tracks import select_videos


def video(
    id_: str,
    range_: Video.Range = Video.Range.SDR,
    codec: Video.Codec = Video.Codec.AVC,
    height: int = 1080,
    bitrate: int = 5_000_000,
    language: str = "en",
    **extra: Any,
) -> Video:
    return Video(
        id_=id_,
        url=f"https://x/{id_}",
        language=language,
        codec=codec,
        range_=range_,
        width=height * 16 // 9,
        height=height,
        bitrate=bitrate,
        **extra,
    )


def audio(
    id_: str,
    codec: Audio.Codec = Audio.Codec.EC3,
    bitrate: int = 640_000,
    channels: Optional[str] = "5.1",
    joc: Optional[int] = None,
) -> Audio:
    return Audio(
        id_=id_, url=f"https://x/{id_}", language="en", codec=codec, bitrate=bitrate, channels=channels, joc=joc
    )


def sorted_ids(tracks: list[Audio], **priorities: Any) -> list[str]:
    holder = Tracks()
    holder.audio = list(tracks)
    holder.sort_audio(**priorities)
    return [t.id for t in holder.audio]


# parsing


def test_range_priority_takes_both_spellings_and_returns_the_canonical_one() -> None:
    assert parse_range_priority("dv+hdr10p, DV+HDR10,dv,HDR10P,hdr10,HDR Vivid,hlg,SDR") == [
        "DV+HDR10+",
        "DV+HDR10",
        "DV",
        "HDR10+",
        "HDR10",
        "VIVID",
        "HLG",
        "SDR",
    ]


@pytest.mark.parametrize("junk", ["HYBRID", "HDR11", "DV+SDR"])
def test_range_priority_rejects_unknown_values(junk: str) -> None:
    with pytest.raises(ValueError, match=re.escape(junk)):
        parse_range_priority(["DV", junk])


def test_vcodec_priority_takes_codec_spellings_and_other() -> None:
    assert parse_vcodec_priority(["H.264", "hevc", "vp8", "VP9", "av1", "other"]) == [
        "AVC",
        "HEVC",
        "VP8",
        "VP9",
        "AV1",
        "OTHER",
    ]
    with pytest.raises(ValueError, match="MPEG2"):
        parse_vcodec_priority("AVC,MPEG2")


def test_acodec_priority_takes_atmos_and_codec_aliases() -> None:
    assert parse_acodec_priority(["Atmos", "EAC3", "DD", "aac", "flac", "opus", "dts"]) == [
        "ATMOS",
        "EC3",
        "AC3",
        "AAC",
        "FLAC",
        "OPUS",
        "DTS",
    ]
    with pytest.raises(ValueError, match="TRUEHD"):
        parse_acodec_priority(["TRUEHD"])


def test_channel_priority_takes_layouts() -> None:
    assert parse_channel_priority(["7.1", "5.1", "2.0", "1", "5.1.4"]) == ["7.1", "5.1", "2.0", "1.0", "5.1.4"]
    with pytest.raises(ValueError, match="surround"):
        parse_channel_priority(["surround"])
    with pytest.raises(ValueError, match="0"):
        parse_channel_priority(["0"])


@pytest.mark.parametrize(
    "parse", [parse_range_priority, parse_vcodec_priority, parse_acodec_priority, parse_channel_priority]
)
def test_an_unset_list_parses_empty_and_repeats_drop(parse: Any) -> None:
    assert parse(None) == []
    assert parse("") == []
    assert parse([]) == []
    for junk in (42, 0, False, {"a": 1}):
        with pytest.raises(ValueError):
            parse(junk)


def test_repeats_keep_the_first_position() -> None:
    assert parse_range_priority(["HDR10", "SDR", "hdr10"]) == ["HDR10", "SDR"]


# what a track ranks as, and what a service is asked for


@pytest.mark.parametrize(
    "track, token",
    [
        (video("a", Video.Range.DV, hdr10plus=True), "DV+HDR10+"),
        (video("b", Video.Range.HDR10P, dv_compatible_bitstream=True), "DV+HDR10+"),
        (video("c", Video.Range.DV, hdr10_base=True), "DV+HDR10"),
        (video("d", Video.Range.HDR10, dv_compatible_bitstream=True), "DV+HDR10"),
        (video("e", Video.Range.DV), "DV"),
        (video("f", Video.Range.HDR10P), "HDR10+"),
        (video("g", Video.Range.HDR10), "HDR10"),
        (video("h", Video.Range.VIVID), "VIVID"),
        (video("i", Video.Range.HLG), "HLG"),
        (video("j", Video.Range.SDR), "SDR"),
    ],
)
def test_range_token(track: Video, token: str) -> None:
    assert range_token(track) == token


def test_requested_ranges_ask_for_every_range_a_listed_entry_can_come_from() -> None:
    assert requested_ranges(["DV+HDR10+", "DV+HDR10", "HDR10", "SDR"]) == [
        Video.Range.DV,
        Video.Range.HDR10P,
        Video.Range.HDR10,
        Video.Range.SDR,
    ]


# video AUTO picks


def test_range_priority_picks_the_best_listed_range_at_each_resolution() -> None:
    pool = [
        video("2160-hdr10", Video.Range.HDR10, height=2160),
        video("2160-dv", Video.Range.DV, height=2160),
        video("1080-sdr", Video.Range.SDR),
        video("1080-hdr10", Video.Range.HDR10),
    ]
    kept = prefer_videos(pool, ["DV", "HDR10", "SDR"], [])
    assert [v.id for v in kept] == ["2160-dv", "1080-hdr10"]


def test_an_omitted_range_is_skipped_while_a_listed_one_exists() -> None:
    pool = [video("dv", Video.Range.DV, bitrate=9_000_000), video("sdr", Video.Range.SDR)]
    assert [v.id for v in prefer_videos(pool, ["SDR"], [])] == ["sdr"]


def test_with_no_listed_range_available_every_track_stays_as_the_fallback() -> None:
    pool = [video("dv", Video.Range.DV), video("hlg", Video.Range.HLG)]
    assert [v.id for v in prefer_videos(pool, ["HDR10", "SDR"], [])] == ["dv", "hlg"]


def test_codec_priority_ranks_within_the_range_and_other_covers_unlisted_codecs() -> None:
    pool = [
        video("avc", codec=Video.Codec.AVC),
        video("hevc", codec=Video.Codec.HEVC),
        video("vvc", codec=Video.Codec.VVC),
    ]
    assert [v.id for v in prefer_videos(pool, [], ["HEVC", "AVC"])] == ["hevc"]
    assert [v.id for v in prefer_videos(pool, [], ["OTHER", "AVC"])] == ["hevc", "vvc"]


def test_range_outranks_codec() -> None:
    pool = [
        video("hdr-avc", Video.Range.HDR10, Video.Codec.AVC),
        video("sdr-hevc", Video.Range.SDR, Video.Codec.HEVC),
    ]
    assert [v.id for v in prefer_videos(pool, ["HDR10", "SDR"], ["HEVC", "AVC"])] == ["hdr-avc"]


def test_codec_priority_alone_keeps_each_explicit_range() -> None:
    pool = [
        video("hdr-avc", Video.Range.HDR10, Video.Codec.AVC),
        video("hdr-hevc", Video.Range.HDR10, Video.Codec.HEVC),
        video("sdr-avc", Video.Range.SDR, Video.Codec.AVC),
    ]
    assert [v.id for v in prefer_videos(pool, [], ["HEVC", "AVC"])] == ["hdr-hevc", "sdr-avc"]


def pick(pool: list[Video], requests: Optional[list[str]], **priorities: Any) -> list[str]:
    return [v.id for v in select_videos(pool, [], [], [], requests, False, False, **priorities)]


def test_a_language_request_ranks_its_regional_tracks_together() -> None:
    ranged = [
        video("gb-hdr10", Video.Range.HDR10, Video.Codec.HEVC, bitrate=8_000_000, language="en-GB"),
        video("au-sdr", Video.Range.SDR, Video.Codec.HEVC, bitrate=15_000_000, language="en-AU"),
    ]
    assert pick(ranged, ["en"], range_priority=["HDR10", "SDR"], codec_priority=[]) == ["gb-hdr10"]
    coded = [
        video("gb-hevc", codec=Video.Codec.HEVC, bitrate=8_000_000, language="en-GB"),
        video("au-avc", codec=Video.Codec.AVC, bitrate=15_000_000, language="en-AU"),
    ]
    assert pick(coded, ["en"], codec_priority=["HEVC", "AVC"]) == ["gb-hevc"]
    assert pick(coded, ["en"]) == ["au-avc"]


def test_each_requested_language_keeps_its_own_pick() -> None:
    pool = [
        video("en-hdr10", Video.Range.HDR10, language="en"),
        video("de-sdr", Video.Range.SDR, language="de"),
    ]
    assert pick(pool, ["en", "de"], range_priority=["HDR10", "SDR"], codec_priority=[]) == ["en-hdr10", "de-sdr"]
    assert pick(pool, None, range_priority=["HDR10", "SDR"], codec_priority=[]) == ["en-hdr10", "de-sdr"]


def test_a_range_list_without_a_codec_list_ranks_range_before_bitrate_across_codecs() -> None:
    pool = [
        video("sdr-avc", Video.Range.SDR, Video.Codec.AVC, bitrate=15_000_000),
        video("hdr10-hevc", Video.Range.HDR10, Video.Codec.HEVC, bitrate=8_000_000),
    ]
    assert [v.id for v in prefer_videos(pool, ["HDR10", "SDR"], [])] == ["hdr10-hevc"]


def test_explicit_codecs_keep_the_best_listed_range_of_each() -> None:
    pool = [
        video("sdr-avc", Video.Range.SDR, Video.Codec.AVC),
        video("hdr10-hevc", Video.Range.HDR10, Video.Codec.HEVC),
        video("sdr-hevc", Video.Range.SDR, Video.Codec.HEVC),
    ]
    assert [v.id for v in prefer_videos(pool, ["HDR10", "SDR"], None)] == ["sdr-avc", "hdr10-hevc"]


def test_no_lists_change_nothing() -> None:
    pool = [video("dv", Video.Range.DV), video("sdr")]
    assert prefer_videos(pool, [], []) == pool


# audio AUTO picks


def test_atmos_ranks_where_the_list_puts_it() -> None:
    tracks = [
        audio("ec3", bitrate=640_000),
        audio("atmos", bitrate=768_000, joc=16),
        audio("aac", Audio.Codec.AAC, bitrate=256_000, channels="2.0"),
    ]
    assert sorted_ids(tracks, codec_priority=["ATMOS", "EC3", "AAC"])[0] == "atmos"
    assert sorted_ids(tracks, codec_priority=["EC3", "ATMOS", "AAC"])[0] == "ec3"
    assert sorted_ids(tracks, codec_priority=["AAC", "ATMOS"])[:2] == ["aac", "atmos"]


def test_a_list_without_atmos_ranks_atmos_after_every_listed_format() -> None:
    tracks = [
        audio("atmos", bitrate=768_000, joc=16),
        audio("aac", Audio.Codec.AAC, bitrate=256_000, channels="2.0"),
        audio("ec3", bitrate=640_000),
    ]
    assert sorted_ids(tracks, codec_priority=["EC3", "AC3", "AAC"]) == ["ec3", "aac", "atmos"]


def test_without_a_list_atmos_still_wins_as_before() -> None:
    tracks = [audio("ec3", bitrate=896_000), audio("atmos", bitrate=768_000, joc=16)]
    assert sorted_ids(tracks)[0] == "atmos"
    assert sorted_ids(tracks, codec_priority=[])[0] == "atmos"


def test_a_hybrid_dv_track_keeps_its_own_signature() -> None:
    plain = video("dv", Video.Range.DV)
    assert Tracks.signature(plain) != Tracks.signature(video("dv-hdr10p", Video.Range.DV, hdr10plus=True))
    assert Tracks.signature(plain) != Tracks.signature(video("dv-hdr10", Video.Range.DV, hdr10_base=True))
    assert Tracks.signature(plain) == Tracks.signature(video("dv-again", Video.Range.DV))


@pytest.mark.parametrize("held_range", [Video.Range.DV, Video.Range.HDR10])
def test_a_shared_id_takes_the_track_that_names_more_range_formats(held_range: Video.Range) -> None:
    plain = video("shared", held_range)
    hybrid = video("shared", Video.Range.DV, hdr10_base=True)
    for first, second in ((plain, hybrid), (hybrid, plain)):
        tracks = Tracks(first)
        tracks.add(second, warn_only=True)
        assert tracks.videos == [hybrid] and tracks.videos[0] is hybrid
    with pytest.raises(ValueError, match="Duplicate track ID"):
        Tracks(plain).add(hybrid)


def test_a_shared_id_keeps_the_held_track_when_neither_names_more() -> None:
    dv = video("shared", Video.Range.DV)
    tracks = Tracks(dv)
    tracks.add(video("shared", Video.Range.HDR10), warn_only=True)
    assert tracks.videos[0] is dv and len(tracks.videos) == 1
    hdr10p = video("other", Video.Range.HDR10P)
    tracks = Tracks(video("other", Video.Range.DV, hdr10plus=True))
    tracks.add(hdr10p, warn_only=True)
    assert tracks.videos[0] is not hdr10p


def test_channel_priority_picks_the_layout_and_bitrate_breaks_ties() -> None:
    tracks = [
        audio("51-low", bitrate=384_000, channels="5.1"),
        audio("20", bitrate=640_000, channels="2.0"),
        audio("51-high", bitrate=640_000, channels="6"),
        audio("unknown", bitrate=999_000, channels=None),
    ]
    assert sorted_ids(tracks, channel_priority=["5.1", "2.0"]) == ["51-high", "51-low", "20", "unknown"]
    assert sorted_ids(tracks, channel_priority=["2.0"])[0] == "20"


def test_format_outranks_channel_layout() -> None:
    tracks = [audio("ec3-20", channels="2.0"), audio("aac-51", Audio.Codec.AAC, channels="5.1")]
    assert sorted_ids(tracks, codec_priority=["EC3", "AAC"], channel_priority=["5.1", "2.0"])[0] == "ec3-20"


def test_unset_audio_lists_keep_the_bitrate_order() -> None:
    tracks = [audio("low", bitrate=128_000), audio("high", bitrate=640_000, channels="2.0")]
    assert sorted_ids(tracks, codec_priority=[], channel_priority=[]) == ["high", "low"]
