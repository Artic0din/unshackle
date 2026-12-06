"""A video AdaptationSet's CEA-608/708 Accessibility descriptors become Video.closed_captions entries."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import pytest

from unshackle.core.manifests import DASH
from unshackle.core.tracks import cea708

CEA608 = "urn:scte:dash:cc:cea-608:2015"
CEA708 = "urn:scte:dash:cc:cea-708:2015"


def accessibility(scheme: str, value: str) -> str:
    return f'<Accessibility schemeIdUri="{scheme}" value="{value}"/>'


def captions(adaptation_set: str, representation: str = "") -> list[dict[str, Any]]:
    element = ET.fromstring(
        f"<AdaptationSet>{adaptation_set}<Representation>{representation}</Representation></AdaptationSet>"
    )
    return DASH.get_closed_captions(element, element.find("Representation"))


def entry(instream_id: str, language: str | None) -> dict[str, Any]:
    return {"language": language, "name": None, "instream_id": instream_id, "characteristics": None}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1=lang:eng;2=lang:spa", [entry("SERVICE1", "en"), entry("SERVICE2", "es")]),
        ("1=lang:eng,war:1,er:1", [entry("SERVICE1", "en")]),
        ("1=lang:eng,war:1,er:1;2=lang:spa,war:0", [entry("SERVICE1", "en"), entry("SERVICE2", "es")]),
        ("1=war:1,lang:fra,er:1", [entry("SERVICE1", "fr")]),
        ("1=eng", [entry("SERVICE1", "en")]),
        ("SERVICE3=eng", [entry("SERVICE3", "en")]),
        ("service63=lang:deu", [entry("SERVICE63", "de")]),
        ("eng", [entry("SERVICE1", "en")]),
        ("eng;spa", [entry("SERVICE1", "en"), entry("SERVICE2", "es")]),
        (" 1 = lang:eng ; 2 = lang:spa ; ", [entry("SERVICE1", "en"), entry("SERVICE2", "es")]),
        ("1=war:1", [entry("SERVICE1", None)]),
        ("1=lang:und", [entry("SERVICE1", None)]),
        ("1=lang:UND", [entry("SERVICE1", None)]),
        ("eng;;spa", [entry("SERVICE1", "en"), entry("SERVICE3", "es")]),
    ],
)
def test_cea708_values(value: str, expected: list[dict[str, Any]]) -> None:
    assert captions(accessibility(CEA708, value)) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("CC1=eng;CC3=spa", [entry("CC1", "en"), entry("CC3", "es")]),
        ("cc2=eng", [entry("CC2", "en")]),
        ("1=eng;3=spa", [entry("CC1", "en"), entry("CC3", "es")]),
        ("1=lang:eng", [entry("CC1", "en")]),
        ("eng", [entry("CC1", "en")]),
        ("eng;spa", [entry("CC1", "en"), entry("CC2", "es")]),
    ],
)
def test_cea608_values(value: str, expected: list[dict[str, Any]]) -> None:
    assert captions(accessibility(CEA608, value)) == expected


@pytest.mark.parametrize(
    "value",
    ["CC5=eng", "CC0=eng", "0=eng", "SERVICE1=eng", "x=eng", "=eng", "CC1=", "CC1=not a tag", "", ";;"],
)
def test_cea608_malformed_entries_skipped(value: str) -> None:
    assert captions(accessibility(CEA608, value)) == []


@pytest.mark.parametrize(
    "value",
    ["64=eng", "0=lang:eng", "SERVICE64=eng", "CC1=eng", "abc=lang:eng", "1=lang:not a tag", "9" * 5000 + "=eng"],
)
def test_cea708_malformed_entries_skipped(value: str) -> None:
    assert captions(accessibility(CEA708, value)) == []


def test_malformed_entry_keeps_the_others() -> None:
    assert captions(accessibility(CEA708, "99=lang:eng;2=lang:spa")) == [entry("SERVICE2", "es")]


@pytest.mark.parametrize(
    "element",
    [
        accessibility("urn:tva:metadata:cs:AudioPurposeCS:2007", "2"),
        accessibility("urn:mpeg:dash:role:2011", "caption"),
        accessibility("urn:scte:dash:cc:cea-999:2015", "1=lang:eng"),
        '<Accessibility value="1=lang:eng"/>',
        f'<Role schemeIdUri="{CEA708}" value="1=lang:eng"/>',
    ],
)
def test_unrelated_descriptors_ignored(element: str) -> None:
    assert captions(element) == []


def test_representation_level_descriptor() -> None:
    assert captions("", accessibility(CEA708, "1=lang:eng")) == [entry("SERVICE1", "en")]


def test_representation_entry_wins_over_adaptation_set_duplicate() -> None:
    result = captions(
        accessibility(CEA708, "1=lang:spa;2=lang:fra"),
        accessibility(CEA708, "1=lang:eng"),
    )
    assert result == [entry("SERVICE1", "en"), entry("SERVICE2", "fr")]


def test_duplicates_across_descriptors_collapse_in_first_seen_order() -> None:
    result = captions(
        accessibility(CEA608, "CC1=eng")
        + accessibility(CEA708, "2=lang:spa;1=lang:eng")
        + accessibility(CEA708, "1=lang:eng")
        + accessibility(CEA608, "CC1=eng"),
    )
    assert result == [entry("CC1", "en"), entry("SERVICE2", "es"), entry("SERVICE1", "en")]


def test_scheme_match_ignores_case() -> None:
    assert captions(accessibility(CEA708.upper(), "1=lang:eng")) == [entry("SERVICE1", "en")]


MPD = f"""<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT10M">
  <Period id="1">
    <AdaptationSet contentType="video" mimeType="video/mp4" lang="en">
      {accessibility(CEA608, "CC1=eng")}
      {accessibility(CEA708, "1=lang:eng,war:1,er:1;2=lang:spa")}
      <Representation id="v1" codecs="avc1.640028" bandwidth="5000000" width="1920" height="1080">
        <BaseURL>v.mp4</BaseURL><SegmentBase indexRange="0-1"/>
      </Representation>
    </AdaptationSet>
    <AdaptationSet contentType="audio" mimeType="audio/mp4" lang="en">
      {accessibility(CEA708, "1=lang:eng")}
      <Representation id="a1" codecs="mp4a.40.2" bandwidth="128000">
        <BaseURL>a.mp4</BaseURL><SegmentBase indexRange="0-1"/>
      </Representation>
    </AdaptationSet>
    <AdaptationSet contentType="video" mimeType="video/mp4" lang="en">
      <Representation id="v2" codecs="avc1.640028" bandwidth="3000000" width="1280" height="720">
        <BaseURL>v2.mp4</BaseURL><SegmentBase indexRange="0-1"/>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>"""


def test_to_tracks_fills_video_closed_captions_in_extract_cea708_shape() -> None:
    tracks = DASH.from_text(MPD, "https://example.invalid/m.mpd").to_tracks("en")
    by_id = {v.data["dash"]["representation_id"]: v for v in tracks.videos}

    assert by_id["v1"].closed_captions == [entry("CC1", "en"), entry("SERVICE1", "en"), entry("SERVICE2", "es")]
    assert by_id["v2"].closed_captions == []
    assert not hasattr(tracks.audio[0], "closed_captions")

    # extract_cea708 picks the services by instream_id and ignores the CEA-608 channel
    declared = {n: cc for cc in by_id["v1"].closed_captions if (n := cea708.service_number(cc.get("instream_id")))}
    assert sorted(declared) == [1, 2]
    assert declared[2]["language"] == "es"


def test_closed_captions_do_not_change_track_ids() -> None:
    plain = MPD.replace(accessibility(CEA608, "CC1=eng"), "").replace(
        accessibility(CEA708, "1=lang:eng,war:1,er:1;2=lang:spa"), ""
    )
    with_cc = DASH.from_text(MPD, "https://example.invalid/m.mpd").to_tracks("en")
    without_cc = DASH.from_text(plain, "https://example.invalid/m.mpd").to_tracks("en")
    assert [v.id for v in with_cc.videos] == [v.id for v in without_cc.videos]


def test_valueless_cea_descriptor_emits_default_channel_unless_specified() -> None:
    assert captions(f'<Accessibility schemeIdUri="{CEA608}"/>') == [entry("CC1", None)]
    assert captions(f'<Accessibility schemeIdUri="{CEA708}"/>') == [entry("SERVICE1", None)]
    # Specific channel entries suppress the default fallback for the same scheme.
    assert captions(f'<Accessibility schemeIdUri="{CEA608}"/>' + accessibility(CEA608, "CC3=spa")) == [
        entry("CC3", "es")
    ]


def test_valueless_708_does_not_displace_explicit_608() -> None:
    """A presence-only CEA-708 descriptor must not synthesize SERVICE1 when explicit CEA-608 captions are declared."""
    assert captions(accessibility(CEA608, "CC1=spa") + f'<Accessibility schemeIdUri="{CEA708}"/>') == [
        entry("CC1", "es"),
    ]
