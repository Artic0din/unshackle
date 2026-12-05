"""What a finished download does when its destination file already exists.

Muxed outputs and ``--no-mux`` track files reach their folder through ``place_output`` (a move), and
sidecar subtitles through ``dl.output_target_sidecars`` (a copy). These drive both seams with the
arguments ``dl.result()`` hands them, plus the config, CLI and ``/api/download`` entry points.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest
from click.testing import CliRunner

from tests.admission import refusal
from unshackle.commands.dl import dl
from unshackle.core.config import Config, config
from unshackle.core.dl_options import cast_dl_params
from unshackle.core.placement import SAMPLE_DIR, Placement, place_output, sample_name
from unshackle.core.tracks import Audio, Subtitle


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def existing(tmp_path: Path) -> Path:
    return write(tmp_path / "Show.S01E01.mkv", "old")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    temp = tmp_path / "temp"
    temp.mkdir()
    return write(temp / "muxed.mkv", "new")


def test_replace_overwrites_the_existing_file(existing: Path, source: Path) -> None:
    assert place_output(source, existing, "replace") == existing
    assert existing.read_text() == "new"
    assert not source.exists()


def test_skip_leaves_the_existing_file_and_drops_the_temp_output(existing: Path, source: Path) -> None:
    assert place_output(source, existing, "skip") is None
    assert existing.read_text() == "old"
    assert not source.exists(), "a skipped move must not leak its temp file"
    assert sorted(p.name for p in existing.parent.iterdir()) == ["Show.S01E01.mkv", "temp"]


def test_skip_writes_when_nothing_is_there(tmp_path: Path, source: Path) -> None:
    target = tmp_path / "Movie.mkv"
    assert place_output(source, target, "skip") == target
    assert target.read_text() == "new"


def test_keep_both_takes_the_first_unused_numbered_name(existing: Path, source: Path) -> None:
    write(existing.with_name("Show.S01E01 (1).mkv"), "older")

    placed = place_output(source, existing, "keep_both")

    assert placed == existing.with_name("Show.S01E01 (2).mkv")
    assert placed.read_text() == "new"
    assert existing.read_text() == "old"
    assert existing.with_name("Show.S01E01 (1).mkv").read_text() == "older"


def test_keep_both_uses_the_plain_name_when_it_is_free(tmp_path: Path, source: Path) -> None:
    target = tmp_path / "Movie.mkv"
    assert place_output(source, target, "keep_both") == target


def test_copy_keeps_the_source(existing: Path, source: Path) -> None:
    placed = place_output(source, existing, "keep_both", copy=True)
    assert placed == existing.with_name("Show.S01E01 (1).mkv")
    assert source.read_text() == "new"


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("policy", ["replace", "skip", "keep_both"])
def test_a_file_already_at_its_target_stays_there(existing: Path, policy: str, copy: bool) -> None:
    assert place_output(existing, existing, policy, copy=copy) == existing
    assert existing.read_text() == "old"
    assert [p.name for p in existing.parent.iterdir()] == [existing.name]


def test_a_failed_move_releases_the_claimed_name(tmp_path: Path) -> None:
    target = tmp_path / "Movie.mkv"
    with pytest.raises(FileNotFoundError):
        place_output(tmp_path / "missing.mkv", target, "keep_both")
    assert not target.exists(), "a later run must not see an empty placeholder as an existing file"


def sidecar_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str) -> tuple[list[Path], Path]:
    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    subtitle = Subtitle("https://example.test/s.srt", "en", codec=Subtitle.Codec.SubRip, id_="s1")
    subtitle.path = write(tmp_path / "Subtitle_s1.srt", "new")
    out = tmp_path / "out"
    out.mkdir()
    existing = write(out / "Movie.en.srt", "old")
    command = dl.__new__(dl)
    command.log = logging.getLogger("download")
    created = command.output_target_sidecars([subtitle], "Movie", out, "srt", policy=policy)
    return created, existing


def test_a_sidecar_replaces_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created, existing = sidecar_run(tmp_path, monkeypatch, "replace")
    assert created == [existing]
    assert existing.read_text() == "new"


def test_a_skipped_sidecar_is_left_and_not_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created, existing = sidecar_run(tmp_path, monkeypatch, "skip")
    assert created == []
    assert existing.read_text() == "old"


def test_a_kept_sidecar_gets_a_numbered_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created, existing = sidecar_run(tmp_path, monkeypatch, "keep_both")
    assert created == [existing.with_name("Movie.en (1).srt")]
    assert existing.read_text() == "old"
    assert created[0].read_text() == "new"


def test_config_defaults_to_replace_and_refuses_an_unknown_policy() -> None:
    assert Config().existing_file_policy == "replace"
    assert Config(existing_file_policy=None).existing_file_policy == "replace", "a null key takes the default"
    assert Config(existing_file_policy="keep_both").existing_file_policy == "keep_both"
    with pytest.raises(SystemExit, match="existing_file_policy"):
        Config(existing_file_policy="overwrite")


def test_the_cli_refuses_an_unknown_policy() -> None:
    result = CliRunner().invoke(dl.cli, ["--existing-file-policy", "overwrite", "EXAMPLE"])
    assert result.exit_code == 2
    assert "--existing-file-policy" in result.output


@pytest.mark.parametrize("policy", ["replace", "skip", "keep_both"])
def test_the_api_passes_a_valid_policy_to_dl(policy: str) -> None:
    assert refusal({"existing_file_policy": policy}) is None
    assert cast_dl_params(dl.cli, {"existing_file_policy": policy})["existing_file_policy"] == policy


def test_the_api_leaves_an_unsent_policy_to_the_config() -> None:
    assert cast_dl_params(dl.cli, {})["existing_file_policy"] is None


def test_the_api_refuses_an_unknown_policy() -> None:
    error = refusal({"existing_file_policy": "overwrite"})
    assert error is not None and error.startswith("Invalid existing_file_policy")
    with pytest.raises(click.BadParameter):
        cast_dl_params(dl.cli, {"existing_file_policy": "overwrite"})


def test_the_api_takes_a_null_policy_as_unsent() -> None:
    assert refusal({"existing_file_policy": None}) is None


@pytest.mark.parametrize("value", ["", False, 0, [], {}])
def test_the_api_refuses_an_empty_or_non_string_policy(value: Any) -> None:
    error = refusal({"existing_file_policy": value})
    assert error is not None and error.startswith("Invalid existing_file_policy")


@pytest.mark.parametrize("value", [False, 0, [], {}, ""])
def test_config_refuses_a_falsy_policy_instead_of_defaulting(value: Any) -> None:
    with pytest.raises(SystemExit, match="existing_file_policy"):
        Config(existing_file_policy=value)


def cross_device(monkeypatch: pytest.MonkeyPatch, source: Path) -> None:
    """Make a rename or link of ``source`` fail as it does when ``source`` is on another filesystem."""
    for name in ("replace", "rename", "link"):
        real = getattr(os, name)

        def fake(src: Any, dst: Any, *args: Any, _real: Any = real, **kwargs: Any) -> Any:
            if Path(src) == source:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return _real(src, dst, *args, **kwargs)

        monkeypatch.setattr(os, name, fake)


@pytest.mark.parametrize("policy", ["replace", "keep_both"])
def test_a_cross_device_move_never_writes_through_a_symlink(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    victim = write(tmp_path / "victim.txt", "precious")
    target = tmp_path / "Movie.mkv"
    target.symlink_to(victim)
    cross_device(monkeypatch, source)

    placed = place_output(source, target, policy)

    assert victim.read_text() == "precious"
    assert placed is not None and not placed.is_symlink() and placed.read_text() == "new"
    assert not source.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")], "the staged temp file is left behind"


def test_a_cross_device_keep_both_lands_on_a_numbered_name(
    existing: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cross_device(monkeypatch, source)
    assert place_output(source, existing, "keep_both") == existing.with_name("Show.S01E01 (1).mkv")
    assert existing.read_text() == "old"


@pytest.mark.parametrize("policy", ["replace", "skip", "keep_both"])
def test_a_directory_at_the_target_is_refused(tmp_path: Path, source: Path, policy: str) -> None:
    target = tmp_path / "Movie.mkv"
    target.mkdir()
    write(target / "inside.txt", "kept")
    with pytest.raises(IsADirectoryError):
        place_output(source, target, policy)
    assert (target / "inside.txt").read_text() == "kept"
    assert source.read_text() == "new", "a refused move keeps its source"


def test_replace_swaps_a_symlink_for_the_file(tmp_path: Path, source: Path) -> None:
    victim = write(tmp_path / "victim.txt", "precious")
    target = tmp_path / "Movie.mkv"
    target.symlink_to(victim)
    assert place_output(source, target, "replace") == target
    assert not target.is_symlink() and target.read_text() == "new"
    assert victim.read_text() == "precious"


def test_skip_leaves_a_dangling_symlink(tmp_path: Path, source: Path) -> None:
    target = tmp_path / "Movie.mkv"
    target.symlink_to(tmp_path / "gone.mkv")
    assert place_output(source, target, "skip") is None
    assert target.is_symlink()


def test_keep_both_never_leaves_an_empty_file_when_the_copy_fails(
    existing: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(*_: Any, **__: Any) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    def broken_copy(*_: Any, **__: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(shutil, "copy2", broken_copy)

    with pytest.raises(OSError, match="No space"):
        place_output(source, existing, "keep_both", copy=True)

    assert sorted(p.name for p in existing.parent.iterdir()) == ["Show.S01E01.mkv", "temp"]
    assert existing.read_text() == "old", "a failed keep_both must not touch the file already there"
    assert source.read_text() == "new"


def test_keep_both_works_where_hard_links_are_refused(
    existing: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.directories, "temp", existing.parent / "temp")

    def no_links(*_: Any, **__: Any) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    placed = place_output(source, existing, "keep_both")
    assert placed == existing.with_name("Show.S01E01 (1).mkv")
    assert placed.read_text() == "new" and existing.read_text() == "old"
    assert not source.exists()


def test_keep_both_fallback_never_unlinks_a_concurrent_replacement(
    existing: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.directories, "temp", existing.parent / "temp")
    numbered = existing.with_name("Show.S01E01 (1).mkv")

    def no_links(*_: Any, **__: Any) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    def failing_replace(src: Any, dst: Any) -> None:
        write(Path(dst), "concurrent-replace")
        raise OSError(errno.EIO, "Simulated rename failure")

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="Simulated rename failure"):
        place_output(source, existing, "keep_both")

    assert numbered.read_text() == "concurrent-replace"
    assert existing.read_text() == "old"
    assert source.read_text() == "new"


def test_staging_handles_255_character_destination_names(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long_name = "A" * 251 + ".mkv"
    assert len(long_name) == 255
    target = tmp_path / long_name
    assert place_output(source, target, "replace", copy=True) == target
    assert target.read_text() == "new"

    source2 = write(tmp_path / "temp" / "muxed2.mkv", "updated")
    cross_device(monkeypatch, source2)
    assert place_output(source2, target, "replace") == target
    assert target.read_text() == "updated"

    source3 = write(tmp_path / "temp" / "muxed3.mkv", "kept")
    kept = place_output(source3, target, "keep_both")
    assert kept is not None and kept != target
    assert len(kept.name.encode("utf-8")) <= 255
    assert kept.name.endswith(" (1).mkv") and kept.read_text() == "kept"
    assert target.read_text() == "updated"

    long_ext_target = write(tmp_path / ("A." + "x" * 253), "old")
    source4 = write(tmp_path / "temp" / "muxed4.mkv", "new")
    kept_ext = place_output(source4, long_ext_target, "keep_both")
    assert kept_ext is not None and kept_ext != long_ext_target
    assert len(kept_ext.name.encode("utf-8")) <= 255
    assert " (1)." in kept_ext.name and kept_ext.read_text() == "new"

    command = dl.__new__(dl)
    command.log = logging.getLogger("download")
    sub = Subtitle("https://example.test/s.srt", "en", codec=Subtitle.Codec.SubRip, id_="s1")
    sidecar = command.generate_sidecar_subtitle_path(sub, "B" * 248 + " (1)", tmp_path, Subtitle.Codec.SubRip)
    assert len(sidecar.name.encode("utf-8")) <= 255
    assert sidecar.name.endswith(".en.srt")


def muxed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, existing_names: tuple[str, ...]
) -> tuple[dl, Path, Subtitle, Audio, list[tuple[Path | None, list[Path]]]]:
    """Place two muxed outputs of one title in turn, as ``dl.result()`` does, with one sidecar subtitle and one
    Audio Vivid track, after ``existing_names`` are already in the output folder."""
    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    (tmp_path / "temp").mkdir(exist_ok=True)
    out = tmp_path / "out"
    out.mkdir()
    for name in existing_names:
        write(out / name, "old")
    subtitle = Subtitle("https://example.test/s.srt", "en", codec=Subtitle.Codec.SubRip, id_="s1")
    subtitle.path = write(tmp_path / "temp" / "Subtitle_s1.srt", "sub")
    vivid = Audio("https://example.test/a.m3u8", "zh", codec=Audio.Codec.AV3A, id_="a1")
    vivid.path = write(tmp_path / "temp" / "Audio_a1.mp4", "vivid")
    kept_audio = [vivid]
    command = dl.__new__(dl)
    command.log = logging.getLogger("download")
    command.completed_files = []
    placement = Placement(SimpleNamespace(), root=out, no_folder=True, no_source=True, sample=False)
    results = []
    for n, name in enumerate(("Movie.mkv", "Movie.AAC.mkv")):
        muxed = write(tmp_path / "temp" / f"muxed.{n}.mkv", f"mux{n}")
        results.append(
            command.place_muxed_output(placement, muxed, out / name, policy, [subtitle], "srt", {}, kept_audio)
        )
    return command, out, subtitle, vivid, results


def test_a_kept_copy_gets_sidecars_named_after_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, out, _, _, results = muxed_run(tmp_path, monkeypatch, "keep_both", ("Movie.mkv", "Movie.en.srt"))
    placed, beside = results[0]
    assert placed == out / "Movie (1).mkv"
    assert out / "Movie (1).en.srt" in beside
    assert (out / "Movie (1).en.srt").read_text() == "sub"
    assert (out / "Movie.en.srt").read_text() == "old"


def test_a_skipped_mux_leaves_its_existing_sidecar_and_the_next_output_gets_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command, out, subtitle, vivid, results = muxed_run(tmp_path, monkeypatch, "skip", ("Movie.mkv", "Movie.en.srt"))

    assert results[0] == (None, [out / "Movie.zh.AV3A.mp4"]), "Audio Vivid goes with the first output, as on replace"
    placed, beside = results[1]
    assert placed == out / "Movie.AAC.mkv"
    assert (out / "Movie.AAC.en.srt").read_text() == "sub", "the second output still gets its sidecar"
    assert beside == [out / "Movie.AAC.en.srt"]
    assert (out / "Movie.mkv").read_text() == "old" and (out / "Movie.en.srt").read_text() == "old"
    assert subtitle.path is not None and subtitle.path.exists(), "the caller deletes sidecar sources at the end"
    assert command.completed_files == [out / "Movie.zh.AV3A.mp4", out / "Movie.AAC.mkv"]


def test_a_skipped_mux_still_places_its_sidecar_and_audio_vivid_where_they_are_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command, out, _, _, results = muxed_run(tmp_path, monkeypatch, "skip", ("Movie.mkv",))

    assert results[0] == (None, [out / "Movie.en.srt", out / "Movie.zh.AV3A.mp4"])
    assert (out / "Movie.mkv").read_text() == "old"
    assert (out / "Movie.en.srt").read_text() == "sub"
    assert (out / "Movie.zh.AV3A.mp4").read_text() == "vivid"
    assert command.completed_files[0] == out / "Movie.zh.AV3A.mp4"


def test_replace_gives_each_output_its_own_sidecars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, out, _, _, results = muxed_run(tmp_path, monkeypatch, "replace", ())
    assert [r[0] for r in results] == [out / "Movie.mkv", out / "Movie.AAC.mkv"]
    assert (out / "Movie.en.srt").read_text() == "sub" and (out / "Movie.AAC.en.srt").read_text() == "sub"
    assert (out / "Movie.zh.AV3A.mp4").read_text() == "vivid"
    assert not (out / "Movie.AAC.zh.AV3A.mp4").exists()


def fake_mkvmerge(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(args: list[Any], *_: Any, **__: Any) -> SimpleNamespace:
        write(Path(args[args.index("-o") + 1]), "sample")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)


def test_sample_suffix_uses_the_jobs_filename_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "output_template", {"movies": "{title}.{year}"})
    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    fake_mkvmerge(monkeypatch)
    title = SimpleNamespace()
    source = write(tmp_path / "Some Movie 2024.mkv", "movie")
    command = dl.__new__(dl)
    command.log = logging.getLogger("download")
    info = SimpleNamespace(general_tracks=[SimpleNamespace(duration=600_000)])
    template = "{title} {year}"

    assert sample_name(source.stem, title, template_override=template) == "Some Movie 2024 SAMPLE"
    command.write_sample(source, title, info, template_override=template)  # type: ignore[arg-type]

    assert (tmp_path / SAMPLE_DIR / "Some Movie 2024 SAMPLE.mkv").read_text() == "sample"


@pytest.mark.parametrize(("policy", "kept_name"), [("skip", None), ("keep_both", " (1)"), ("replace", "")])
def test_a_sample_follows_the_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, kept_name: str | None
) -> None:
    monkeypatch.setattr(config.directories, "temp", tmp_path / "temp")
    fake_mkvmerge(monkeypatch)
    title = SimpleNamespace()
    source = write(tmp_path / "Movie.mkv", "movie")
    name = sample_name("Movie", title)
    (tmp_path / SAMPLE_DIR).mkdir()
    existing = write(tmp_path / SAMPLE_DIR / f"{name}.mkv", "old")
    command = dl.__new__(dl)
    command.log = logging.getLogger("download")
    media_info = SimpleNamespace(general_tracks=[SimpleNamespace(duration=600_000)])

    command.write_sample(source, title, media_info, policy)  # type: ignore[arg-type]

    if kept_name is None:
        assert existing.read_text() == "old"
        assert sorted(p.name for p in existing.parent.iterdir()) == [existing.name]
    else:
        assert (tmp_path / SAMPLE_DIR / f"{name}{kept_name}.mkv").read_text() == "sample"
    assert list((tmp_path / "temp").glob("sample_*")) == [], "the staged sample is left in temp"


@pytest.mark.parametrize(("policy", "placed_name"), [("skip", None), ("keep_both", "Song (1).lrc")])
def test_synced_lyrics_follow_the_policy(tmp_path: Path, policy: str, placed_name: str | None) -> None:
    existing = write(tmp_path / "Song.lrc", "old")
    staged = tmp_path / "temp.lrc"
    command = dl.__new__(dl)
    command.log = logging.getLogger("download")

    placed = command.save_lyrics("[00:01.00]Line", staged, existing, policy)

    assert existing.read_text() == "old"
    assert placed == (tmp_path / placed_name if placed_name else None)
    if placed:
        assert placed.read_text() == "[00:01.00]Line\n"
    assert not staged.exists()
