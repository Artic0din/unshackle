import logging
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pymediainfo import MediaInfo

from tests.admission import refusal
from unshackle.commands.dl import dl
from unshackle.core.config import config
from unshackle.core.dl_options import cast_dl_params
from unshackle.core.placement import Placement, track_file_stem, unique_path
from unshackle.core.run_plan import PlanError, check_options
from unshackle.core.titles.movie import Movie
from unshackle.core.tracks import Audio, Subtitle, subtitle_template
from unshackle.core.tracks.subtitle_template import (
    TemplateError,
    check_file_name_template,
    check_track_name_template,
    render_file_stem,
    render_track_name,
    run_templates,
)

BASE = "Example.S01E01.1080p.WEB"


def sub(lang: str = "en", **flags: bool) -> Subtitle:
    return Subtitle(id_="s", url="https://x/s", codec=Subtitle.Codec.SubRip, language=lang, **flags)


VARIANTS = [({}, "Full"), ({"sdh": True}, "SDH"), ({"cc": True}, "CC"), ({"forced": True}, "Forced")]


@pytest.fixture
def subtitle_config(monkeypatch: pytest.MonkeyPatch) -> dict:
    settings: dict = {}
    monkeypatch.setattr(config, "subtitle", settings)
    return settings


@pytest.mark.parametrize(("flags", "variant"), VARIANTS)
def test_track_name_template_names_each_variant(subtitle_config: dict, flags: dict, variant: str) -> None:
    subtitle_config["track_name_template"] = "{name} [{variant}]"
    assert sub(**flags).get_track_name() == f"English [{variant}]"


def test_track_name_template_variables() -> None:
    template = "{name}|{native}|{tag}|{code}|{CODE}|{region}|{variant}"
    assert render_track_name(template, sub("es-419", sdh=True)) == (
        "Spanish (Latin America)|español (Latinoamérica)|ES-419|es|ES|419|SDH"
    )
    assert render_track_name(template, sub("ja")) == "Japanese|日本語|JA|ja|JA||Full"


def test_unset_track_name_template_keeps_the_existing_names(subtitle_config: dict) -> None:
    assert sub(sdh=True).get_track_name() == "English (SDH)"
    subtitle_config["track_name_template"] = ""
    assert sub(forced=True).get_track_name() == "English (Forced)"


def test_file_name_template_variables() -> None:
    template = "{base}_{tag}_{code}_{CODE}_{name}_{region}_{flag}_{bracket}_{variant}"
    assert render_file_stem(template, sub("en-US", cc=True), BASE) == (
        f"{BASE}_EN-US_en_EN_English (United States)_US_.cc_[CC]_CC"
    )


@pytest.mark.parametrize(
    ("flags", "stem"),
    [
        ({}, f"{BASE}.EN"),
        ({"sdh": True}, f"{BASE}.EN.sdh"),
        ({"cc": True}, f"{BASE}.EN.cc"),
        ({"forced": True}, f"{BASE}.EN.forced"),
    ],
)
def test_file_name_template_names_sidecar_and_no_mux_files(
    subtitle_config: dict, tmp_path: Path, flags: dict, stem: str
) -> None:
    subtitle_config["file_name_template"] = "{base}.{tag}{flag}"
    subtitle = sub(**flags)
    path = dl.generate_sidecar_subtitle_path(dl.__new__(dl), subtitle, BASE, tmp_path, Subtitle.Codec.SubStationAlphav4)
    assert path == tmp_path / f"{stem}.ass"
    assert track_file_stem(subtitle, BASE) == stem


def test_unset_file_name_template_keeps_the_existing_file_names(subtitle_config: dict, tmp_path: Path) -> None:
    subtitle = sub(cc=True)
    path = dl.generate_sidecar_subtitle_path(dl.__new__(dl), subtitle, BASE, tmp_path, Subtitle.Codec.SubRip)
    assert path.name == f"{BASE}.en.sdh.srt"
    assert track_file_stem(subtitle, BASE) == f"{BASE}.en"
    assert track_file_stem(sub(forced=True), BASE) == f"{BASE}.en.forced"


def test_file_name_template_leaves_other_tracks_alone(subtitle_config: dict) -> None:
    subtitle_config["file_name_template"] = "{base}.{tag}{flag}"
    audio = Audio(id_="a", url="https://x/a", codec=Audio.Codec.AAC, language="en")
    assert track_file_stem(audio, BASE) == f"{BASE}.en.AAC"


@pytest.mark.parametrize(
    "template",
    [
        "{unknown}",
        "{}",
        "{0}",
        "{name.__class__}",
        "{name[0]}",
        "{name:>10}",
        "{name!r}",
        "{name",
        "name}",
    ],
)
def test_both_templates_refuse_bad_fields(template: str) -> None:
    with pytest.raises(TemplateError):
        check_track_name_template(template)
    with pytest.raises(TemplateError):
        check_file_name_template(template)


@pytest.mark.parametrize(
    "template",
    [
        "{base}/{tag}",
        "{base}\\{tag}",
        "../{base}",
        "{base}..{tag}",
        "{base}\0",
        "C:{base}",
        "{base}:{tag}",
        "{base}\t{tag}",
        "{base}\r",
        "{base}\n",
        "{base}\x1f",
        "{base}\x7f",
    ],
)
def test_file_name_template_refuses_paths(template: str) -> None:
    with pytest.raises(TemplateError):
        check_file_name_template(template)


def test_each_template_takes_only_its_own_variables() -> None:
    with pytest.raises(TemplateError, match="base"):
        check_track_name_template("{base}")
    with pytest.raises(TemplateError, match="native"):
        check_file_name_template("{base}.{native}")


def test_file_name_template_refuses_an_empty_name() -> None:
    with pytest.raises(TemplateError):
        render_file_stem("{region}", sub("en"), BASE)


def test_file_name_template_strips_separators_from_values() -> None:
    assert "/" not in render_file_stem("{base}.{tag}", sub("en"), "a/b")


def apply_subtitle_templates(track_name_template: str | None, file_name_template: str | None) -> None:
    """What dl does with the typed templates: put them over the config ones, after checking both."""
    typed = {
        "subtitle_track_name_template": track_name_template,
        "subtitle_file_name_template": file_name_template,
    }
    config.subtitle.update(run_templates(config.subtitle, typed))


def test_typed_templates_override_the_config(subtitle_config: dict) -> None:
    subtitle_config.update(track_name_template="{name}", file_name_template="{base}.{tag}")
    apply_subtitle_templates("{tag} {variant}", None)
    assert subtitle_config == {"track_name_template": "{tag} {variant}", "file_name_template": "{base}.{tag}"}
    apply_subtitle_templates(None, "")
    assert subtitle_config["file_name_template"] == ""


@pytest.mark.parametrize(("key", "value"), [("file_name_template", "{base}/{tag}"), ("track_name_template", 123)])
def test_a_bad_config_template_is_refused(subtitle_config: dict, key: str, value: object) -> None:
    """dl checks them as it starts, and both front doors refuse them before the run."""
    subtitle_config[key] = value
    with pytest.raises(TemplateError, match=key):
        apply_subtitle_templates(None, None)
    with pytest.raises(PlanError, match=f"subtitle.{key}"):
        check_options({})


def test_api_takes_and_checks_both_templates() -> None:
    data = {"subtitle_track_name_template": "{name} [{variant}]", "subtitle_file_name_template": "{base}.{tag}{flag}"}
    assert refusal(data) is None
    assert cast_dl_params(dl.cli, data).items() >= data.items()
    error = refusal({"subtitle_file_name_template": "{base}/{nope}"})
    assert (error or "").startswith("Invalid subtitle_file_name_template")
    error = refusal({"subtitle_track_name_template": "{name.__class__}"})
    assert (error or "").startswith("Invalid subtitle_track_name_template")


@pytest.mark.parametrize("template", ["{name}\0", "{name}\t[{variant}]", "{name}\n", "\x1b{name}", "{name}\x7f"])
def test_track_name_template_refuses_control_characters(template: str) -> None:
    with pytest.raises(TemplateError, match="control character"):
        check_track_name_template(template)


def test_track_name_template_strips_control_characters_from_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subtitle_template, "variables", lambda _: {"name": "Eng\0lish\t", "variant": "S\x7fDH"})
    assert render_track_name("{name} [{variant}]", sub()) == "English [SDH]"


@pytest.mark.parametrize("base", ["C:evil", "D:\\..\\..\\x", "../../x", "a/b", "tab\there", "nul\0byte", "line\nbreak"])
def test_file_name_stays_one_name_inside_any_output_directory(base: str) -> None:
    stem = render_file_stem("{base}.{tag}{flag}", sub(sdh=True), base)
    assert not any(c in stem for c in "/\\:") and stem.isprintable()
    for directory in (PureWindowsPath("D:/out"), PurePosixPath("/out")):
        joined = directory / f"{stem}.srt"
        assert joined.parent == directory and joined.name == f"{stem}.srt"


def saved_sub(tmp_path: Path, text: str, **flags: bool) -> Subtitle:
    subtitle = sub(**flags)
    subtitle.id = text
    subtitle.path = tmp_path / f"{text}.srt"
    subtitle.path.write_text(text)
    return subtitle


@pytest.fixture
def downloader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dl:
    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    downloader = dl.__new__(dl)
    downloader.log = logging.getLogger("test")
    return downloader


def test_sidecars_a_template_names_alike_keep_both_files(subtitle_config: dict, downloader: dl, tmp_path: Path) -> None:
    subtitle_config["file_name_template"] = "{base}.{tag}"
    subs = [saved_sub(tmp_path, "full"), saved_sub(tmp_path, "sdh", sdh=True)]
    out = tmp_path / "out"
    saved = downloader.output_subtitle_sidecars(subs, [(None, BASE, out)], "srt")
    assert saved == {None: [out / f"{BASE}.EN.srt", out / f"{BASE}.EN.2.srt"]}
    assert [path.read_text() for path in saved[None]] == ["full", "sdh"]


def test_no_mux_files_a_template_names_alike_keep_both_names(subtitle_config: dict, tmp_path: Path) -> None:
    subtitle_config["file_name_template"] = "{base}.{tag}"
    media_info = cast(MediaInfo, SimpleNamespace(general_tracks=[]))
    title = Movie(id_="movie-0001", service=type("EXAMPLE", (), {}), name="Some Movie", year=2024)
    placement = Placement(title, root=tmp_path, no_folder=True, no_source=True, sample=False)
    tracks = [sub(), sub(sdh=True), sub(forced=True)]
    for i, track in enumerate(tracks):
        track.path = tmp_path / f"{i}.srt"
    paths = [placement.track_file(tmp_path, track, media_info, stem=BASE) for track in tracks]
    sep = config.get_template_separator("movies")
    assert paths == [tmp_path / f"{BASE}.EN.srt", tmp_path / f"{BASE}.EN{sep}2.srt", tmp_path / f"{BASE}.EN{sep}3.srt"]


def test_each_mux_output_names_its_sidecars_from_its_own_base(
    subtitle_config: dict, downloader: dl, tmp_path: Path
) -> None:
    subtitle_config["file_name_template"] = "{tag}.{base}{flag}"
    subs = [saved_sub(tmp_path, "full"), saved_sub(tmp_path, "sdh", sdh=True)]
    first, second = tmp_path / "1080p", tmp_path / "720p"
    targets: list[tuple[Any, str, Path]] = [
        (Path("a.mkv"), "Show.1080p.WEB", first),
        (Path("b.mkv"), "Show.720p", second),
    ]
    saved = downloader.output_subtitle_sidecars(subs, targets, "srt")
    assert saved == {
        Path("a.mkv"): [first / "EN.Show.1080p.WEB.srt", first / "EN.Show.1080p.WEB.sdh.srt"],
        Path("b.mkv"): [second / "EN.Show.720p.srt", second / "EN.Show.720p.sdh.srt"],
    }
    assert all(path.exists() for paths in saved.values() for path in paths)


def test_api_empty_template_turns_the_config_template_off(subtitle_config: dict) -> None:
    subtitle_config.update(track_name_template="{name} [{variant}]", file_name_template="{base}.{tag}")
    data = {"subtitle_track_name_template": "", "subtitle_file_name_template": ""}
    assert refusal(data) is None
    params = cast_dl_params(dl.cli, data)
    apply_subtitle_templates(params["subtitle_track_name_template"], params["subtitle_file_name_template"])
    assert sub(sdh=True).get_track_name() == "English (SDH)"
    assert track_file_stem(sub(sdh=True), BASE) == f"{BASE}.en.sdh"


def test_api_omitted_template_keeps_the_config_template(subtitle_config: dict) -> None:
    subtitle_config["track_name_template"] = "{name} [{variant}]"
    params = cast_dl_params(dl.cli, {"subtitle_track_name_template": None})
    apply_subtitle_templates(params["subtitle_track_name_template"], params["subtitle_file_name_template"])
    assert sub(sdh=True).get_track_name() == "English [SDH]"


@pytest.mark.parametrize("value", [42, False, True, 1.5, ["{name}"], {"t": "{name}"}])
@pytest.mark.parametrize("key", ["subtitle_track_name_template", "subtitle_file_name_template"])
def test_api_refuses_a_template_that_is_not_a_string(key: str, value: object) -> None:
    assert refusal({key: value}) == f"{key} must be a string"


@pytest.mark.parametrize(
    "bad", ["CON", "con.en", "NUL", "COM1", "LPT1", "{base}?{tag}", "{base}*{tag}", "{base}<{tag}"]
)
def test_file_template_refuses_windows_reserved_and_invalid_characters(bad: str) -> None:
    with pytest.raises(TemplateError):
        render_file_stem(bad, sub(), BASE)


def test_both_templates_refuse_and_strip_unicode_control_characters() -> None:
    with pytest.raises(TemplateError):
        render_track_name("{name}\u0085", sub())
    with pytest.raises(TemplateError):
        render_file_stem("{base}\u0085{tag}", sub(), BASE)
    assert render_file_stem("{base}.{tag}", sub(), "Show\u0085S01E01") == "ShowS01E01.EN"


def test_shared_directory_sidecars_across_mux_targets_do_not_overwrite_each_other(
    subtitle_config: dict, downloader: dl, tmp_path: Path
) -> None:
    subtitle_config["file_name_template"] = "{tag}.{base}{flag}"
    subs = [saved_sub(tmp_path, "full"), saved_sub(tmp_path, "sdh", sdh=True)]
    out = tmp_path / "out"
    targets: list[tuple[Any, str, Path]] = [
        (Path("a.mkv"), "Show", out),
        (Path("b.mkv"), "Show.sdh", out),
    ]
    saved = downloader.output_subtitle_sidecars(subs, targets, "srt")
    all_paths = [p for paths in saved.values() for p in paths]
    assert len(all_paths) == 4
    assert len(set(all_paths)) == 4
    assert (out / "EN.Show.sdh.srt").read_text() == "sdh"
    assert (out / "EN.Show.sdh.2.srt").read_text() == "full"


def test_dynamic_reserved_device_name_is_disambiguated_instead_of_crashing() -> None:
    cofan = Subtitle(url="https://example.test/s.srt", language="con", codec=Subtitle.Codec.SubRip, id_="c1")
    cofan_sdh = Subtitle(
        url="https://example.test/s2.srt", language="con", codec=Subtitle.Codec.SubRip, sdh=True, id_="c2"
    )
    assert render_file_stem("{code}", cofan, BASE) == "con_"
    assert render_file_stem("{code}{flag}", cofan_sdh, BASE) == "con_.sdh"


@pytest.mark.parametrize("bad", [".", "   ", " . ", "\u00a0", "\u2003"])
def test_file_template_refuses_whitespace_or_dot_only_templates_at_validation(bad: str) -> None:
    from unshackle.core.tracks.subtitle_template import check_file_name_template

    with pytest.raises(TemplateError):
        check_file_name_template(bad)


def test_unique_path_treats_case_variants_as_collisions(tmp_path: Path) -> None:
    used: set[Path] = set()
    first = unique_path(tmp_path / "en.srt", used)
    second = unique_path(tmp_path / "EN.srt", used)
    assert first == tmp_path / "en.srt"
    assert second == tmp_path / "EN.2.srt"


def test_mux_outputs_with_one_base_and_folder_each_get_their_own_sidecars(downloader: dl, tmp_path: Path) -> None:
    subs = [saved_sub(tmp_path, "full")]
    out = tmp_path / "out"
    targets: list[tuple[Any, str, Path]] = [(Path("a.mkv"), BASE, out), (Path("b.mkv"), BASE, out)]
    saved = downloader.output_subtitle_sidecars(subs, targets, "srt")
    assert saved == {Path("a.mkv"): [out / f"{BASE}.en.srt"], Path("b.mkv"): [out / f"{BASE}.en.2.srt"]}
    assert [p.read_text() for p in sorted(out.iterdir())] == ["full", "full"]


def test_a_counter_on_a_full_length_sidecar_name_trims_the_base_and_keeps_the_language(
    subtitle_config: dict, downloader: dl, tmp_path: Path
) -> None:
    base = "A" * (255 - len(".en.srt"))
    out = tmp_path / "out"
    saved = downloader.output_subtitle_sidecars(
        [saved_sub(tmp_path, "full"), saved_sub(tmp_path, "sdh")], [(None, base, out)], "srt"
    )
    assert saved == {None: [out / f"{base}.en.srt", out / f"{base[:-2]}.en.2.srt"]}
    assert [p.read_text() for p in saved[None]] == ["full", "sdh"]


def test_a_counter_keeps_a_track_files_tail_unless_a_claim_counter_follows_it(tmp_path: Path) -> None:
    full = tmp_path / ("A" * (255 - len(".en.AAC.m4a")) + ".en.AAC.m4a")
    assert unique_path(full, {full}, ".en.AAC").name == "A" * (255 - len(".en.AAC.2.m4a")) + ".en.AAC.2.m4a"
    claimed = tmp_path / "Example.en.AAC 2.m4a"
    assert unique_path(claimed, {claimed}, ".en.AAC").name == "Example.en.AAC 2.2.m4a"
