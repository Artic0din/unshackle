"""Name templates for muxed subtitle tracks (`subtitle.track_name_template`) and subtitle files
(`subtitle.file_name_template`)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from string import Formatter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from unshackle.core.tracks.subtitle import Subtitle

TRACK_NAME_VARIABLES = frozenset({"name", "native", "tag", "code", "CODE", "region", "variant"})
FILE_NAME_VARIABLES = frozenset({"base", "tag", "code", "CODE", "name", "region", "flag", "bracket", "variant"})
# Windows forbids <>:"/\|?* in filenames; ":" also blocks drive-relative paths like "C:x".
UNSAFE_FILE_CHARACTERS = re.compile(r'[<>:"/\\|?*]')
WINDOWS_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{prefix}{n}" for prefix in ("COM", "LPT") for n in (*"123456789", "\u00b9", "\u00b2", "\u00b3")}
)


def strip_edge_space_or_dot(text: str) -> str:
    """Linear-time equivalent of stripping leading/trailing Unicode whitespace and dots."""
    start = 0
    end = len(text)
    while start < end and (text[start] == "." or text[start].isspace()):
        start += 1
    while end > start and (text[end - 1] == "." or text[end - 1].isspace()):
        end -= 1
    return text[start:end]


class TemplateError(ValueError):
    """A subtitle name template that uses an unknown variable, a format spec, or a path."""


def has_control_character(text: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in text)


def strip_control_characters(text: str) -> str:
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cc")


def is_windows_reserved(stem: str) -> bool:
    base = stem.split(".", 1)[0].rstrip(" ").upper()
    return base in WINDOWS_RESERVED_STEMS


def check_fields(template: str, allowed: frozenset[str]) -> None:
    """Refuse every replacement field that is not a bare allowed variable, so a template cannot reach
    attributes or items (`{name.__class__}`, `{name[0]}`) or carry a format spec or conversion."""
    try:
        fields = [
            (field, spec, conversion) for _, field, spec, conversion in Formatter().parse(template) if field is not None
        ]
    except ValueError as e:
        raise TemplateError(f"{template!r} is not a valid template: {e}") from e
    for field, spec, conversion in fields:
        if field not in allowed:
            raise TemplateError(f"{{{field}}} is not a variable; use {', '.join(f'{{{v}}}' for v in sorted(allowed))}")
        if spec or conversion:
            raise TemplateError(f"{{{field}}} takes no format spec or conversion")


def check_track_name_template(template: str) -> None:
    if has_control_character(template):
        raise TemplateError("a subtitle track name template cannot contain a control character or NUL byte")
    check_fields(template, TRACK_NAME_VARIABLES)


def check_file_name_template(template: str) -> None:
    if ".." in template or has_control_character(template) or UNSAFE_FILE_CHARACTERS.search(template):
        raise TemplateError(
            'a subtitle file name template cannot contain /, \\, :, *, ?, ", <, >, |, .., a control character or a NUL byte'
        )
    check_fields(template, FILE_NAME_VARIABLES)
    stripped = strip_edge_space_or_dot(template)
    if template and not stripped:
        raise TemplateError(f"{template!r} cannot contain only whitespace or dots")
    if is_windows_reserved(stripped):
        raise TemplateError(f"{template!r} is a reserved Windows device name")


def variables(subtitle: Subtitle) -> dict[str, str]:
    """Every variable either template can use, for this subtitle."""
    language = subtitle.language
    code = language.language or "und"
    variant = "CC" if subtitle.cc else "SDH" if subtitle.sdh else "Forced" if subtitle.forced else "Full"
    return {
        "name": language.display_name(),
        "native": language.autonym(),
        "tag": str(language).upper(),
        "code": code,
        "CODE": code.upper(),
        "region": language.territory or "",
        "variant": variant,
        "flag": "" if variant == "Full" else f".{variant.lower()}",
        "bracket": "" if variant == "Full" else f"[{variant}]",
    }


def render_track_name(template: str, subtitle: Subtitle) -> str:
    check_track_name_template(template)
    values = {k: strip_control_characters(v) for k, v in variables(subtitle).items()}
    return template.format_map(values).strip()


def render_file_stem(template: str, subtitle: Subtitle, base: str) -> str:
    """The subtitle file name without its extension."""
    check_file_name_template(template)
    values = {
        k: UNSAFE_FILE_CHARACTERS.sub("", strip_control_characters(v))
        for k, v in {**variables(subtitle), "base": base}.items()
    }
    stem = strip_edge_space_or_dot(template.format_map(values))
    if not stem:
        raise TemplateError(f"{template!r} gives an empty file name for the {subtitle.language} subtitle")
    if is_windows_reserved(stem):
        # Dynamic variables (e.g. `{code}` for Cofán `con`) can render a reserved Windows device name
        # even when the template itself is valid; disambiguate before the first dot instead of crashing.
        head, dot, tail = stem.partition(".")
        stem = f"{head}_{dot}{tail}"
    return stem


TEMPLATE_OPTIONS = (
    ("track_name_template", "subtitle_track_name_template", check_track_name_template),
    ("file_name_template", "subtitle_file_name_template", check_file_name_template),
)


def run_templates(subtitle_config: Mapping[str, Any], typed: Mapping[str, Any]) -> dict[str, str]:
    """The subtitle name templates of a run by config key: a typed dl option over the config one, ``""`` for none.

    A typed ``""`` turns the config template off. Raises TemplateError naming the dl option or config key that holds
    a bad template.
    """
    templates = {}
    for key, option, check in TEMPLATE_OPTIONS:
        value = typed.get(option)
        source = f"Invalid {option}" if value is not None else f"subtitle.{key}"
        if value is None:
            value = subtitle_config.get(key) or ""
        try:
            if not isinstance(value, str):
                raise TemplateError("must be text")
            check(value)
        except TemplateError as e:
            raise TemplateError(f"{source}: {e}") from e
        templates[key] = value
    return templates
