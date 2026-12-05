"""Where each file a title produces goes: its folder, its name, one rule for a name taken twice, and how a file
lands there under the existing-file policy."""

from __future__ import annotations

import errno
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock
from pymediainfo import MediaInfo

from unshackle.core.config import config
from unshackle.core.temp import STAGE_PREFIX, note_staged
from unshackle.core.titles import Movie, Song
from unshackle.core.titles.episode import Episode
from unshackle.core.tracks import Audio, Subtitle, Video
from unshackle.core.tracks.subtitle_template import render_file_stem
from unshackle.core.utils.template_formatter import detect_spacer

SAMPLE_DIR = "Sample"
COUNTER_TAIL = re.compile(r"^(.*?)( \(\d+\))$")


def template_type(title: Any) -> str:
    """Return the output template key of a title: ``series``, ``songs`` or ``movies``."""
    return "series" if isinstance(title, Episode) else "songs" if isinstance(title, Song) else "movies"


def output_name_separator(title: Any, template_override: str | None = None) -> str:
    """The separator of the filename template of the title: a job's ``template_override``, else the config's."""
    if template_override is not None:
        return detect_spacer(template_override)
    return config.get_template_separator(template_type(title))


def sample_name(name: str, title: Any, *, template_override: str | None = None) -> str:
    """Return ``name`` with a SAMPLE tag, joined with the separator of the output template of the title."""
    return f"{name.rstrip()}{output_name_separator(title, template_override)}SAMPLE"


def track_file_suffix(track: Any) -> str:
    """The name part a track file saved on its own adds after the title: language and codec, or subtitle flags."""
    if isinstance(track, Video):
        return f".{track.codec.name if track.codec is not None else 'video'}"
    lang_suffix = f".{track.language}" if track.language else ""
    if isinstance(track, Audio):
        return f"{lang_suffix}.{track.codec.name if track.codec is not None else 'audio'}"
    if isinstance(track, Subtitle):
        return f"{lang_suffix}{'.forced' if track.forced else ''}{'.sdh' if track.sdh else ''}"
    return ""


def track_file_stem(track: Any, base: str) -> str:
    """The name of a track file saved on its own, without its extension: ``subtitle.file_name_template`` names a
    subtitle when it is set."""
    if isinstance(track, Subtitle) and (template := config.subtitle.get("file_name_template")):
        return render_file_stem(template, track, base)
    return f"{base}{track_file_suffix(track)}"


def unique_path(path: Path, used: set[Path], tail: str = "") -> Path:
    """``path``, or ``<stem>.2<ext>``, ``<stem>.3<ext>``... when an earlier file of the batch took it, ignoring case,
    which a case-insensitive filesystem ignores too; records the answer in ``used``.

    A numbered name over the byte limit loses the end of the stem before ``tail``, as :func:`fit_utf8_name` fits a
    base name, so ``tail`` (a sidecar's language and flags) stays.
    """
    taken = {str(p).casefold() for p in used}
    candidate, n = path, 2
    if not path.stem.endswith(tail):  # a counter Placement.claim added follows the tail
        tail = ""
    base = path.stem.removesuffix(tail) if tail else path.stem
    while str(candidate).casefold() in taken:
        candidate = path.with_name(fit_utf8_name(base, f"{tail}.{n}{path.suffix}"))
        n += 1
    used.add(candidate)
    return candidate


def track_file_tail(track: Any) -> str:
    """The end of a track file's stem that a fitted name keeps: none for a ``subtitle.file_name_template`` name."""
    if isinstance(track, Subtitle) and config.subtitle.get("file_name_template"):
        return ""
    return track_file_suffix(track)


def no_mux_extension(track: Any, path: Path, media_info: MediaInfo) -> str:
    """The extension of a track file saved on its own: .ts for MPEG-TS, .m4a for an audio track in MPEG-4."""
    container = media_info.general_tracks[0].format if media_info.general_tracks else None
    if container == "MPEG-TS":
        return ".ts"
    return ".m4a" if isinstance(track, Audio) and path.suffix == ".mp4" and container == "MPEG-4" else path.suffix


class Placement:
    """The final paths of the files of one title.

    A path this title already took gets the audio codec of a split-audio mux when the file exists,
    then a counter, so no file of the title overwrites another.
    """

    def __init__(
        self,
        title: Any,
        *,
        root: Path,
        no_folder: bool,
        no_source: bool,
        sample: bool,
        template_override: str | None = None,
    ) -> None:
        self.title = title
        self.root = root
        self.no_folder = no_folder
        self.no_source = no_source
        self.sample = sample
        self.template_override = template_override  # a job's own filename template; folders keep the config's
        self.used: set[Path] = set()

    @property
    def has_title_folder(self) -> bool:
        """Whether the files go in a folder named after the title."""
        return not self.no_folder and (
            isinstance(self.title, (Episode, Song))
            or bool(isinstance(self.title, Movie) and config.get_folder_template("movies"))
        )

    def folder(self, media_info: MediaInfo | None) -> Path:
        """The folder of the title: the title folder when the title has one, then the Sample folder."""
        folder = self.root
        if media_info and self.has_title_folder:
            folder /= self.title.get_filename(media_info, show_service=not self.no_source, folder=True)
        return folder / (SAMPLE_DIR if self.sample else "")

    def name(self, media_info: MediaInfo) -> str:
        """The file name of the title, without the extension, with the SAMPLE tag for a sample."""
        name = self.title.get_filename(
            media_info, show_service=not self.no_source, template_override=self.template_override
        )
        return sample_name(name, self.title, template_override=self.template_override) if self.sample else name

    def claim(
        self, folder: Path, stem: str, suffix: str, audio_codec: Audio.Codec | None = None, *, tail: str = ""
    ) -> Path:
        """The final path for ``stem``, ``tail`` and ``suffix`` in ``folder``, which this title then holds.

        A name over the byte limit loses the end of ``stem`` only: a trailing SAMPLE tag, ``tail``, the audio
        codec, the counter and ``suffix`` stay, so a path taken twice always gets a new name.
        """
        folder.mkdir(parents=True, exist_ok=True)
        sep = output_name_separator(self.title, self.template_override)
        if self.sample and stem.endswith(f"{sep}SAMPLE"):
            stem, tail = stem.removesuffix(f"{sep}SAMPLE"), f"{sep}SAMPLE{tail}"
        tag = ""
        path = folder / fit_utf8_name(stem, f"{tail}{suffix}")
        if audio_codec and path.exists():
            tag = f"{sep}{audio_codec.name}"
            path = folder / fit_utf8_name(stem.rstrip(), f"{tail}{tag}{suffix}")
        i = 2
        taken = {str(p).casefold() for p in self.used}
        while str(path).casefold() in taken:
            path = folder / fit_utf8_name(stem.rstrip(), f"{tail}{tag}{sep}{i}{suffix}")
            i += 1
        self.used.add(path)
        return path

    def track_file(self, folder: Path, track: Any, media_info: MediaInfo, stem: str | None = None) -> Path:
        """The final path of a track file saved on its own, named after ``stem`` or else the title."""
        base = stem or self.name(media_info)
        suffix = no_mux_extension(track, track.path, media_info)
        if isinstance(track, Subtitle) and config.subtitle.get("file_name_template"):
            return self.claim(folder, track_file_stem(track, base), suffix)
        return self.claim(folder, base, suffix, tail=track_file_suffix(track))


def place_output(source: Path, target: Path, policy: str, copy: bool = False) -> Path | None:
    """Move (or copy) ``source`` to ``target`` under an existing-file policy and return where it landed.

    ``replace`` overwrites, ``skip`` leaves an existing ``target`` and returns None, and ``keep_both`` takes
    the first free ``<stem> (n)<suffix>``. A move consumes ``source`` even when it is skipped. The file is renamed
    or hard-linked into place from a temp file in the same folder, so no partial file appears at ``target``
    and a symlink there is replaced, not followed. A directory at ``target`` raises ``IsADirectoryError``.
    A ``source`` that already is ``target`` (the same directory entry or inode) stays, and ``target`` is returned.
    """
    if target.is_dir() and not target.is_symlink():
        raise IsADirectoryError(errno.EISDIR, "A directory is in the way of the output file", str(target))
    try:
        if os.path.samestat(os.lstat(source), os.lstat(target)):
            return target  # moving or skipping a file onto itself would delete it
    except FileNotFoundError:
        pass
    if policy == "skip" and (target.exists() or target.is_symlink()):
        if not copy:
            source.unlink(missing_ok=True)
        return None
    staged: Path | None = None
    try:
        if copy:
            staged = stage_beside(source, target)
        try:
            placed = put_file(staged or source, target, policy)
        except OSError as e:
            if staged or e.errno != errno.EXDEV:
                raise
            staged = stage_beside(source, target)
            placed = put_file(staged, target, policy)
    finally:
        if staged:
            staged.unlink(missing_ok=True)
    if not copy:
        source.unlink(missing_ok=True)
    return placed


def stage_beside(source: Path, target: Path) -> Path:
    """Copy ``source`` to a hidden temp file in ``target``'s folder, so it can be renamed or linked into place.

    The run's task dir notes the file, so the sweep removes it after a kill that skips this cleanup.
    """
    fd, name = tempfile.mkstemp(prefix=STAGE_PREFIX, suffix=".part", dir=target.parent)
    os.close(fd)
    staged = Path(name)
    try:
        note_staged(staged)
        shutil.copy2(source, staged)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def fit_utf8_name(stem: str, suffix: str, limit: int = 255) -> str:
    """Trim ``stem`` on UTF-8 boundaries so ``stem + suffix`` fits in ``limit`` bytes, keeping any `` (n)`` tail."""
    if len(f"{stem}{suffix}".encode()) <= limit:
        return f"{stem}{suffix}"
    suffix_bytes = suffix.encode()
    if len(suffix_bytes) >= limit:
        suffix = suffix_bytes[: max(0, limit - 1)].decode("utf-8", errors="ignore")
        suffix_bytes = suffix.encode()
    if match := COUNTER_TAIL.match(stem):
        counter = match.group(2)
        counter_bytes = counter.encode()
        if len(counter_bytes) + len(suffix_bytes) < limit:
            stem = match.group(1)
            suffix = f"{counter}{suffix}"
            suffix_bytes = counter_bytes + suffix_bytes
    budget = max(1, limit - len(suffix_bytes))
    stem_bytes = stem.encode()
    if len(stem_bytes) > budget:
        stem = stem_bytes[:budget].decode("utf-8", errors="ignore").rstrip(" .") or "f"
    return f"{stem}{suffix}"


def numbered_candidate(target: Path, n: int) -> Path:
    """Build ``<stem> (n)<suffix>`` fitting within the 255-byte POSIX/Windows filename limit."""
    counter = f" ({n})"
    suffix = target.suffix
    max_suffix = 255 - len(counter.encode()) - 1
    suffix_bytes = suffix.encode()
    if len(suffix_bytes) > max_suffix:
        suffix = suffix_bytes[:max_suffix].decode("utf-8", errors="ignore")
    return target.with_name(fit_utf8_name(target.stem, f"{counter}{suffix}"))


@contextmanager
def placement_lock(directory: Path) -> Iterator[None]:
    """Serialize output placement in ``directory`` across all processes without creating dotfiles on POSIX."""
    try:
        import fcntl
    except ImportError:
        with FileLock(str(directory / ".unshackle-place.lock")):
            yield
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except PermissionError:
        with FileLock(str(directory / ".unshackle-place.lock")):
            yield
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def put_file(source: Path, target: Path, policy: str) -> Path | None:
    """Put ``source`` at ``target`` under ``policy``, leaving ``source`` in place unless renamed into place.

    Raises ``OSError`` with ``EXDEV`` when ``source`` is on another filesystem and must be staged first.
    """
    with placement_lock(target.parent):
        if policy == "replace":
            os.replace(source, target)
            return target
        candidate, n = target, 0
        while not claim_name(source, candidate):
            if n == 0 and target.is_dir() and not target.is_symlink():
                raise IsADirectoryError(errno.EISDIR, "A directory is in the way of the output file", str(target))
            if policy == "skip":
                return None
            n += 1
            candidate = numbered_candidate(target, n)
        return candidate


def claim_name(source: Path, candidate: Path) -> bool:
    """Link ``source`` to ``candidate`` only if nothing is there; False when the name is taken.

    Caller holds ``placement_lock(candidate.parent)``, so both ``os.link`` and the no-hardlink ``os.replace``
    fallback are serialized against concurrent ``replace``, ``skip``, and ``keep_both`` writers.
    """
    try:
        os.link(source, candidate)
        return True
    except FileExistsError:
        return False
    except FileNotFoundError:
        raise
    except OSError as e:
        if e.errno == errno.EXDEV:
            raise
    if candidate.exists() or candidate.is_symlink():
        return False
    os.replace(source, candidate)
    return True
