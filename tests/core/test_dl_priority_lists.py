"""Fallback priority lists through dl, the service fetch helper, the remote session, and /api/download."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import click
import pytest
from click.core import ParameterSource

import unshackle.commands.dl as dl_module
from tests.admission import refusal
from tests.lang_selection import test_kind_only_selection as harness
from tests.remote.unit.test_remote_service_helpers import _sent_create_data
from unshackle.commands.dl import apply_priority_lists, dl
from unshackle.core.api import download_manager, handlers
from unshackle.core.config import config
from unshackle.core.dl_options import cast_dl_params
from unshackle.core.run_plan import served_plan
from unshackle.core.service import Service, TrackRequest
from unshackle.core.services import Services
from unshackle.core.titles import Episode
from unshackle.core.tracks import Audio, Tracks, Video

ALL_RANGES = ["DV+HDR10+", "DV+HDR10", "DV", "HDR10+", "HDR10", "HLG", "SDR"]


class PoolService(harness.FakeService):
    """The harness episode with the given videos and audio."""

    def __init__(self, videos: list[Video], audio: list[Audio] | None = None) -> None:
        super().__init__({1: {}})
        self.videos, self.audio = videos, audio

    def get_tracks(self, title: Episode) -> Tracks:
        tracks = super().get_tracks(title)
        tracks.videos = list(self.videos)
        if self.audio is not None:
            tracks.audio = list(self.audio)
        return tracks


def video(
    id_: str, range_: Video.Range, codec: Video.Codec = Video.Codec.HEVC, height: int = 2160, bitrate: int = 9_000_000
) -> Video:
    return Video(
        id_=id_,
        url=f"https://x/{id_}",
        language="en",
        codec=codec,
        range_=range_,
        width=height * 16 // 9,
        height=height,
        bitrate=bitrate,
    )


def audio(id_: str, codec: Audio.Codec, channels: str, bitrate: int, joc: int | None = None) -> Audio:
    return Audio(
        id_=id_, url=f"https://x/{id_}", language="en", codec=codec, channels=channels, bitrate=bitrate, joc=joc
    )


POOL = [
    video("hdr10", Video.Range.HDR10),
    video("dv", Video.Range.DV, bitrate=12_000_000),
    video("sdr", Video.Range.SDR, Video.Codec.AVC, 1080),
]


def run(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, service: PoolService, **flags: Any) -> Any:
    return harness.run(monkeypatch, caplog, {1: {}}, service=service, **flags)


# dl selection


def test_auto_range_takes_one_track_of_the_best_listed_range(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ranges = [Video.Range.DV, Video.Range.HDR10, Video.Range.SDR]
    picked = run(
        monkeypatch,
        caplog,
        PoolService(POOL),
        range_=ranges,
        range_priority=["HDR10", "DV", "SDR"],
        range_fallback=True,
    )
    assert picked["video"] == ["hdr10"]


def test_an_explicit_range_list_still_takes_one_track_of_each(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ranges = [Video.Range.DV, Video.Range.HDR10, Video.Range.SDR]
    picked = run(monkeypatch, caplog, PoolService(POOL), range_=ranges, range_priority=["HDR10"])
    assert sorted(picked["video"]) == ["dv", "hdr10", "sdr"]


def test_auto_range_with_no_listed_range_falls_back_to_the_best_track(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    picked = run(
        monkeypatch,
        caplog,
        PoolService(POOL),
        range_=[Video.Range.HLG],
        range_priority=["HLG"],
        range_fallback=True,
    )
    assert picked["video"] == ["dv"]


def test_auto_codec_takes_the_best_listed_codec_and_an_explicit_vcodec_keeps_each(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pool = [video("avc", Video.Range.SDR, Video.Codec.AVC), video("hevc", Video.Range.SDR, Video.Codec.HEVC)]
    sdr = [Video.Range.SDR]
    auto = run(monkeypatch, caplog, PoolService(pool), range_=sdr, vcodec_priority=["AVC", "HEVC"])
    assert auto["video"] == ["avc"]
    explicit = run(
        monkeypatch,
        caplog,
        PoolService(pool),
        range_=sdr,
        vcodec=[Video.Codec.AVC, Video.Codec.HEVC],
        vcodec_priority=["AVC"],
    )
    assert sorted(explicit["video"]) == ["avc", "hevc"]


def test_auto_range_without_a_codec_list_takes_the_listed_range_over_a_higher_bitrate_codec(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pool = [
        video("sdr-avc", Video.Range.SDR, Video.Codec.AVC, bitrate=20_000_000),
        video("hdr10-hevc", Video.Range.HDR10, Video.Codec.HEVC),
    ]
    picked = run(
        monkeypatch,
        caplog,
        PoolService(pool),
        range_=[Video.Range.HDR10, Video.Range.SDR],
        range_priority=["HDR10", "SDR"],
        range_fallback=True,
    )
    assert picked["video"] == ["hdr10-hevc"]


def test_a_format_list_without_atmos_takes_plain_ec3_over_atmos(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tracks = [audio("atmos", Audio.Codec.EC3, "5.1", 768_000, joc=16), audio("ec3", Audio.Codec.EC3, "5.1", 640_000)]
    picked = run(
        monkeypatch,
        caplog,
        PoolService(POOL[:1], tracks),
        range_=[Video.Range.HDR10],
        acodec_priority=["EC3", "AC3", "AAC"],
    )
    assert picked["audio"] == ["ec3"]


def test_auto_audio_follows_the_format_then_the_channel_priority(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tracks = [
        audio("atmos", Audio.Codec.EC3, "5.1", 768_000, joc=16),
        audio("ec3-51", Audio.Codec.EC3, "5.1", 640_000),
        audio("ec3-20", Audio.Codec.EC3, "2.0", 640_000),
        audio("aac-20", Audio.Codec.AAC, "2.0", 256_000),
    ]
    service = PoolService(POOL[:1], tracks)
    sdr = {"range_": [Video.Range.HDR10]}
    assert run(monkeypatch, caplog, service, **sdr, acodec_priority=["ATMOS", "EC3"])["audio"] == ["atmos"]
    picked = run(monkeypatch, caplog, service, **sdr, acodec_priority=["EC3", "ATMOS"], audio_quality_priority=["2.0"])
    assert picked["audio"] == ["ec3-20"]
    assert run(monkeypatch, caplog, service, **sdr, acodec_priority=["AAC", "ATMOS"])["audio"] == ["aac-20"]


# config, flags and the AUTO range request


@pytest.fixture
def lists(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    sections: dict[str, dict[str, Any]] = {"video": {}, "audio": {}}
    monkeypatch.setattr(config, "video", sections["video"], raising=False)
    monkeypatch.setattr(config, "audio", sections["audio"])
    return sections


def params(**values: Any) -> dict[str, Any]:
    return {
        "range_": [Video.Range.SDR],
        "generate_dv": False,
        "range_priority": None,
        "vcodec_priority": None,
        "acodec_priority": None,
        "audio_quality_priority": None,
        **values,
    }


def test_unset_lists_come_from_the_config(lists: dict[str, dict[str, Any]]) -> None:
    lists["video"].update(range_priority=["HDR10+", "SDR"], codec_priority=["HEVC"])
    lists["audio"].update(codec_priority=["Atmos", "EAC3"], channel_priority=["5.1"])
    got = params()
    apply_priority_lists(got, range_auto=False)
    assert got["range_priority"] == ["HDR10+", "SDR"]
    assert got["vcodec_priority"] == ["HEVC"]
    assert got["acodec_priority"] == ["ATMOS", "EC3"]
    assert got["audio_quality_priority"] == ["5.1"]
    assert got["range_"] == [Video.Range.SDR] and got["range_fallback"] is False


def test_an_explicit_empty_list_clears_the_config(lists: dict[str, dict[str, Any]]) -> None:
    lists["video"].update(range_priority=["DV"], codec_priority=["HEVC"])
    lists["audio"].update(codec_priority=["AAC"], channel_priority=["2.0"])
    got = params(range_priority=[], vcodec_priority=[], acodec_priority=[], audio_quality_priority=[])
    apply_priority_lists(got, range_auto=True)
    assert [got[k] for k in ("range_priority", "vcodec_priority", "acodec_priority", "audio_quality_priority")] == [
        [],
        [],
        [],
        [],
    ]
    assert got["range_"] == [Video.Range.SDR] and got["range_fallback"] is False


def test_an_empty_cli_flag_is_an_explicit_empty_list() -> None:
    option = next(p for p in dl.cli.params if p.name == "range_priority")
    assert option.type_cast_value(click.Context(dl.cli), "") == []


def test_a_flag_wins_over_the_config(lists: dict[str, dict[str, Any]]) -> None:
    lists["video"]["codec_priority"] = ["HEVC"]
    got = params(vcodec_priority=["AVC"])
    apply_priority_lists(got, range_auto=False)
    assert got["vcodec_priority"] == ["AVC"]


def test_an_unknown_config_value_is_rejected(lists: dict[str, dict[str, Any]]) -> None:
    lists["audio"]["channel_priority"] = ["5.1", "loud"]
    with pytest.raises(click.UsageError, match=r"audio\.channel_priority.*loud"):
        apply_priority_lists(params(), range_auto=False)


def test_an_auto_range_asks_the_service_for_every_listed_range(lists: dict[str, dict[str, Any]]) -> None:
    got = params(range_priority=["DV+HDR10", "SDR"])
    apply_priority_lists(got, range_auto=True)
    assert got["range_"] == [Video.Range.DV, Video.Range.HDR10, Video.Range.SDR]
    assert got["range_fallback"] is True


@pytest.mark.parametrize("values", [{}, {"generate_dv": True}], ids=["no-list", "generate-dv"])
def test_an_auto_range_without_a_list_or_with_generate_dv_stays_sdr(
    lists: dict[str, dict[str, Any]], values: dict[str, Any]
) -> None:
    got = params(**values, range_priority=["DV"] if values else None)
    apply_priority_lists(got, range_auto=True)
    assert got["range_"] == [Video.Range.SDR] and got["range_fallback"] is False


def test_the_cli_flags_parse_and_reject() -> None:
    options = {p.name: p for p in dl.cli.params}
    ctx = click.Context(dl.cli)
    assert options["range_priority"].type_cast_value(ctx, "DV,HDR10P") == ["DV", "HDR10+"]
    assert options["audio_quality_priority"].type_cast_value(ctx, "7.1,2") == ["7.1", "2.0"]
    assert [o for name in ("range_priority", "vcodec_priority", "acodec_priority") for o in options[name].opts] == [
        "--range-priority",
        "--vcodec-priority",
        "--acodec-priority",
    ]
    assert options["audio_quality_priority"].opts == ["--audio-quality-priority"]
    with pytest.raises(click.BadParameter, match="HDR11"):
        options["range_priority"].type_cast_value(ctx, "HDR11")


# the service fetch helper and the remote session


def test_the_fetch_helper_skips_a_listed_range_the_title_lacks() -> None:
    def fetch(title: Any, codec: Any, range_: Video.Range) -> Tracks:
        if range_ == Video.Range.DV:
            raise ValueError("DV requested but unavailable")
        tracks = Tracks()
        tracks.add(video(range_.name, range_))
        return tracks

    service = SimpleNamespace(
        track_request=TrackRequest(ranges=[Video.Range.DV, Video.Range.SDR], range_fallback=True),
        log=logging.getLogger("priority-test"),
    )
    tracks = Service.get_tracks_for_variants(service, None, fetch)  # type: ignore[arg-type]
    assert [v.id for v in tracks.videos] == ["SDR"]

    service.track_request.range_fallback = False
    with pytest.raises(ValueError, match="DV"):
        Service.get_tracks_for_variants(service, None, fetch)  # type: ignore[arg-type]


def test_the_fetch_helper_falls_back_to_sdr_when_no_listed_range_exists() -> None:
    asked: list[Video.Range] = []

    def fetch(title: Any, codec: Any, range_: Video.Range) -> Tracks:
        asked.append(range_)
        if range_ != Video.Range.SDR:
            raise ValueError(f"{range_.name} requested but unavailable")
        tracks = Tracks()
        tracks.add(video("sdr", range_))
        return tracks

    service = SimpleNamespace(
        track_request=TrackRequest(ranges=[Video.Range.DV, Video.Range.HDR10], range_fallback=True),
        log=logging.getLogger("priority-test"),
    )
    tracks = Service.get_tracks_for_variants(service, None, fetch)  # type: ignore[arg-type]
    assert [v.id for v in tracks.videos] == ["sdr"]
    assert asked == [Video.Range.DV, Video.Range.HDR10, Video.Range.SDR]


def test_the_fetch_helper_falls_back_to_sdr_for_a_requested_resolution_no_listed_range_has() -> None:
    asked: list[Video.Range] = []

    def fetch(title: Any, codec: Any, range_: Video.Range) -> Tracks:
        asked.append(range_)
        if range_ == Video.Range.SDR:
            return Tracks(video("sdr-2160", range_, height=2160))
        return Tracks(video("hdr10-1080", range_, height=1080))

    service = SimpleNamespace(
        track_request=TrackRequest(ranges=[Video.Range.HDR10], range_fallback=True, qualities=[2160]),
        log=logging.getLogger("priority-test"),
    )
    tracks = Service.get_tracks_for_variants(service, None, fetch)  # type: ignore[arg-type]
    assert [v.id for v in tracks.videos] == ["hdr10-1080", "sdr-2160"]

    asked.clear()
    service.track_request.qualities = [1080]
    tracks = Service.get_tracks_for_variants(service, None, fetch)  # type: ignore[arg-type]
    assert [v.id for v in tracks.videos] == ["hdr10-1080"]
    assert asked == [Video.Range.HDR10]


def test_auto_range_takes_an_sdr_track_at_the_requested_resolution_no_listed_range_has(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pool = [video("hdr10-1080", Video.Range.HDR10, height=1080), video("sdr-2160", Video.Range.SDR, height=2160)]
    picked = run(
        monkeypatch,
        caplog,
        PoolService(pool),
        quality=[2160],
        range_=[Video.Range.HDR10],
        range_priority=["HDR10"],
        range_fallback=True,
    )
    assert picked["video"] == ["sdr-2160"]


def test_the_fetch_helper_takes_the_hybrid_description_of_a_shared_track_id() -> None:
    def fetch(title: Any, codec: Any, range_: Video.Range) -> Tracks:
        shared = video("shared", Video.Range.DV)
        shared.hdr10_base = range_ == Video.Range.HDR10
        return Tracks(shared)

    for ranges in ([Video.Range.DV, Video.Range.HDR10], [Video.Range.HDR10, Video.Range.DV]):
        service = SimpleNamespace(
            track_request=TrackRequest(ranges=ranges, range_fallback=True),
            log=logging.getLogger("priority-test"),
        )
        tracks = Service.get_tracks_for_variants(service, None, fetch)  # type: ignore[arg-type]
        assert [(v.id, v.range_label) for v in tracks.videos] == [("shared", "DV+HDR10")]


def test_the_fetch_helper_keeps_a_hybrid_dv_track_after_plain_dv() -> None:
    def fetch(title: Any, codec: Any, range_: Video.Range) -> Tracks:
        dv = video(range_.name, Video.Range.DV)
        dv.hdr10plus = range_ == Video.Range.HDR10P
        return Tracks(dv)

    service = SimpleNamespace(
        track_request=TrackRequest(ranges=[Video.Range.DV, Video.Range.HDR10P], range_fallback=True),
        log=logging.getLogger("priority-test"),
    )
    tracks = Service.get_tracks_for_variants(service, None, fetch)  # type: ignore[arg-type]
    assert [v.id for v in tracks.videos] == ["DV", "HDR10P"]


@pytest.mark.parametrize("fallback", [False, True])
def test_the_remote_client_forwards_the_range_fallback_flag(fallback: bool) -> None:
    data = _sent_create_data({"range_fallback": fallback}, {})
    assert data.get("range_fallback", False) is fallback


@pytest.mark.parametrize(
    "sent, expected", [({}, False), ({"range_fallback": True}, True), ({"range_fallback": 1}, False)]
)
def test_a_remote_session_gives_the_range_fallback_flag_to_the_service(sent: dict[str, Any], expected: bool) -> None:
    assert served_plan(sent).params["range_fallback"] is expected


def test_a_relay_session_is_pooled_per_range_fallback() -> None:
    def key(**extra: Any) -> tuple:
        data = {"service": "EXAMPLE", "service_params": {}, "range_": ["HDR10", "SDR"], **extra}
        return handlers.remote_pool_key(data, "server", {}, None, "t", None)

    assert key(range_fallback=True) != key()
    assert key(range_fallback=1) == key()  # the session reads only a JSON true as the flag


class _Captured(Exception):
    pass


def test_a_serve_range_counts_as_configured_and_a_sent_one_as_explicit(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeDl:
        cli = dl_module.dl.cli

        def __init__(self, ctx: click.Context, **kwargs: object) -> None:
            raise _Captured(ctx.get_parameter_source("range_"), ctx.get_parameter_source("workers"))

    monkeypatch.setattr(dl_module, "dl", FakeDl)
    monkeypatch.setattr(Services, "get_path", staticmethod(lambda s: tmp_path))
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *a: None)
    monkeypatch.setattr(config, "serve", {"range": ["SDR"]}, raising=False)

    def sources(params: dict[str, Any]) -> tuple[Any, ...]:
        with pytest.raises(_Captured) as exc:
            download_manager.perform_download("job-1", "EXAMPLE", "t1", params)
        return exc.value.args

    job = {"range": ["SDR"], "client_keys": []}
    assert sources(job) == (ParameterSource.DEFAULT_MAP, ParameterSource.DEFAULT)
    assert sources({**job, "client_keys": ["range"]})[0] == ParameterSource.COMMANDLINE


def test_a_null_range_leaves_the_job_range_auto(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from unshackle.core.api.job_admission import job_spec

    class FakeDl:
        cli = dl_module.dl.cli

        def __init__(self, ctx: click.Context, **kwargs: object) -> None:
            raise _Captured(ctx.get_parameter_source("range_"))

    monkeypatch.setattr(dl_module, "dl", FakeDl)
    monkeypatch.setattr(Services, "get_path", staticmethod(lambda s: tmp_path))
    monkeypatch.setattr(Services, "load", staticmethod(lambda s: SimpleNamespace()))
    monkeypatch.setattr(handlers, "load_full_cdm", lambda *a: None)

    def range_source(body: dict[str, Any]) -> Any:
        spec = job_spec(
            {"service": "EXAMPLE", "title_id": "t1", "range_priority": ["HDR10", "SDR"], **body}, None, None
        )
        with pytest.raises(_Captured) as exc:
            download_manager.perform_download("job-1", spec.service, spec.title_id, spec.params)
        return exc.value.args[0]

    assert range_source({}) == ParameterSource.DEFAULT
    assert range_source({"range": None}) == ParameterSource.DEFAULT
    assert range_source({"range": ["SDR"]}) == ParameterSource.COMMANDLINE


# /api/download


def test_the_api_takes_each_list_by_its_api_name() -> None:
    cast = cast_dl_params(
        dl.cli,
        {
            "range_priority": ["DV+HDR10+", "SDR"],
            "vcodec_priority": "H.265,other",
            "acodec_priority": ["ATMOS", "DD+"],
            "audio_quality_priority": ["5.1", "2.0"],
        },
    )
    assert cast["range_priority"] == ["DV+HDR10+", "SDR"]
    assert cast["vcodec_priority"] == ["HEVC", "OTHER"]
    assert cast["acodec_priority"] == ["ATMOS", "EC3"]
    assert cast["audio_quality_priority"] == ["5.1", "2.0"]
    assert cast_dl_params(dl.cli, {})["range_priority"] is None


@pytest.mark.parametrize(
    "data, fragment",
    [
        ({"range_priority": ["DV", "HYBRID"]}, "Invalid range_priority"),
        ({"vcodec_priority": ["MPEG2"]}, "Invalid vcodec_priority"),
        ({"acodec_priority": ["TRUEHD"]}, "Invalid acodec_priority"),
        ({"audio_quality_priority": ["loud"]}, "Invalid audio_quality_priority"),
        ({"range_priority": 7}, "range_priority must be"),
        ({"range_priority": False}, "range_priority must be"),
        ({"vcodec_priority": 0}, "vcodec_priority must be"),
        ({"audio_quality_priority": [5.1]}, "audio_quality_priority must be"),
        ({"acodec_priority": {"a": "EC3"}}, "acodec_priority must be"),
    ],
)
def test_the_api_rejects_unknown_values(data: dict[str, Any], fragment: str) -> None:
    error = refusal(data)
    assert error is not None and fragment in error


def test_the_api_accepts_the_issue_defaults() -> None:
    assert (
        refusal(
            {
                "range_priority": ALL_RANGES,
                "vcodec_priority": ["AVC", "HEVC", "VP8", "VP9", "AV1", "OTHER"],
                "acodec_priority": ["ATMOS", "EAC3", "AC3", "AAC"],
                "audio_quality_priority": ["7.1", "5.1", "2.0", "1.0"],
            }
        )
        is None
    )


def test_the_api_keeps_an_empty_list_or_string_as_an_explicit_clear() -> None:
    cast = cast_dl_params(dl.cli, {"range_priority": [], "acodec_priority": ""})
    assert cast["range_priority"] == [] and cast["acodec_priority"] == []
    assert cast["vcodec_priority"] is None
