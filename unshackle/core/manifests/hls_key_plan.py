"""The EXT-X-KEY plan of an HLS track: the tag, Key ID and DRM of each keyed span of its wanted segments."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin
from uuid import UUID

import m3u8
from m3u8 import M3U8

from unshackle.core.cdm.choice import drm_system
from unshackle.core.cdm.detect import cdm_system
from unshackle.core.constants import DOWNLOAD_ALL_DRM, DOWNLOAD_LICENCE_ONLY, DOWNLOAD_LICENSE_FIRST, AnyTrack
from unshackle.core.drm import DRM_T, ClearKey, CustomDRM, PlayReady, SampleAES, Widevine, own_cipher
from unshackle.core.manifests.hls import HLS
from unshackle.core.manifests.hls_keys import KeySpan, ReadInit, key_spans, uri_key
from unshackle.core.manifests.segment_pipeline import license_drm, licensing
from unshackle.core.tracks.track import DownloadContext


def segment_key(keys: list[m3u8.model.Key], cdm: object, drm_preference: str | None, fmp4: bool) -> m3u8.Key | None:
    """The EXT-X-KEY of a span that unshackle uses, one the CDM can license first; None for METHOD=NONE.

    `fmp4` is true for a span with an init segment (see `HLS.get_supported_key`).
    """
    if cdm and (cdm_keys := HLS.filter_keys_for_cdm(keys, cdm, drm_preference)):
        return HLS.get_supported_key(cdm_keys, fmp4)
    return HLS.get_supported_key(keys, fmp4)


@dataclass
class HlsKeyPlan:
    """Which EXT-X-KEY tag, Key ID and DRM decrypt each keyed span of the wanted segments of an HLS track.

    `keys` maps the start of each keyed span to its EXT-X-KEY tag, and the start of each untagged span to None when a
    later span has a tag, so the download keeps each span of that clear lead out of every decrypt pass. `drm` is the DRM
    in force before the first tag: the track's own DRM or a FairPlay bridge stub, until `license` puts the DRM of
    the first tag in its place.
    Each pair of tag and init Key ID gets one DRM and one licence.
    """

    track: AnyTrack
    session: Any
    read_init: ReadInit
    spans: list[KeySpan]
    keys: dict[int, m3u8.model.Key | None]
    drm: DRM_T | None
    first_init: m3u8.model.InitializationSection | None = None
    drms: dict[tuple[str, str | None, tuple[tuple[str, Any], ...], UUID | None], DRM_T] = field(default_factory=dict)
    inherited_drm: tuple[Widevine | PlayReady, ...] = ()
    licensed_all_drm: set[tuple[int, tuple[tuple[str, str | None, tuple[tuple[str, Any], ...]], ...]]] = field(
        default_factory=set
    )

    @classmethod
    def build(
        cls,
        manifest: M3U8,
        wanted_segments: list[Any],
        track: AnyTrack,
        cdm: object,
        bridge: bool,
        read_init: ReadInit,
        session: Any,
    ) -> HlsKeyPlan:
        """The plan of `wanted_segments`, which bridges a track with no DRM when `bridge` is true.

        A bridged track, or one whose own DRM stands in, loses the EXT-X-KEY tags of `manifest`, and the bridge stub
        becomes its DRM. Wanted segments that all come before the first EXT-X-KEY are clear: the track loses a DRM that
        is not a plugin's. Raises NotImplementedError for a keyed span with no EXT-X-KEY tag that unshackle can use.
        """
        log = logging.getLogger("HLS")
        inherited_drm = tuple(d for d in track.drm or () if isinstance(d, (Widevine, PlayReady)))
        drm = track.get_drm_for_cdm(cdm) if track.drm else None
        stub = None
        if drm is None and bridge and (system := drm_system(track.drm_preference) or cdm_system(cdm)):
            kids = HLS.get_bridge_kids(manifest, wanted_segments, track, read_init)
            stub = HLS.bridge_stub(system, kids) if kids else None
        if stub:
            HLS.drop_unsupported_keys(manifest)
            drm = stub
            track.drm = [stub]
            log.debug(
                f"{track.id}: licensing key IDs {', '.join(kid.hex for kid in stub.kids)} "
                f"of its init segments as {stub.NAME}"
            )
        elif isinstance(drm, (Widevine, PlayReady)) and HLS.drop_unsupported_keys(manifest):
            log.debug(f"{track.id}: its key tags name key systems unshackle cannot license, using the DRM of the track")

        spans = key_spans(manifest, wanted_segments)
        keys: dict[int, m3u8.model.Key | None] = {}
        if any(span.keys for span in spans):
            keys = {
                span.start: segment_key(span.keys, cdm, track.drm_preference, bool(span.init_section))
                if span.keys
                else None
                for span in spans
            }
        elif any(manifest.keys) and not isinstance(drm, CustomDRM):
            # every wanted segment comes before the first EXT-X-KEY, so it is clear, as in a download of all of them
            drm = track.drm = None
        first_init = next((segment.init_section for segment in manifest.segments if segment.init_section), None)
        return cls(track, session, read_init, spans, keys, drm, first_init, inherited_drm=inherited_drm)

    @property
    def first(self) -> m3u8.model.Key | None:
        """The first EXT-X-KEY tag of the wanted segments that is not METHOD=NONE."""
        return next((key for key in self.keys.values() if key), None)

    @property
    def bridged(self) -> Widevine | PlayReady | None:
        """The DRM in force when it is a bridge stub, of this run or preset by the server."""
        return self.drm if isinstance(self.drm, (Widevine, PlayReady)) and self.drm.bridged else None

    def kid(
        self,
        key: m3u8.model.Key,
        init_section: m3u8.model.InitializationSection | None,
        read_init: ReadInit | None = None,
    ) -> UUID | None:
        """The Key ID of the init segment of a span under `key`; a URI key, or a span with no init, has none."""
        if uri_key(key) or init_section is None:
            return None
        return HLS.get_track_kid_from_init(self.track, read_init or self.read_init, init_section)

    @staticmethod
    def _uri_key_url(key: m3u8.model.Key) -> str | None:
        if not key.uri or key.uri.startswith("data:"):
            return None
        return urljoin(key.base_uri or "", key.uri)

    def _cached_uri_drm(self, key: m3u8.model.Key) -> DRM_T | None:
        if not uri_key(key):
            return None
        url = self._uri_key_url(key)
        if url is None:
            return None
        uri_keys = (self.track.data.get("hls") or {}).get("uri_keys")
        if not isinstance(uri_keys, dict) or url not in uri_keys:
            return None
        cls = ClearKey if key.method == "AES-128" else SampleAES
        return cls(key=uri_keys[url], iv=key.iv)

    def key_drm(self, key: m3u8.model.Key, kid: UUID | None) -> tuple[DRM_T, bool]:
        """The DRM of `key` with the init Key ID `kid`, and whether this call built it.

        The cache reads the extra attributes of the tag too: `str(key)` leaves out KEYID, and an m3u8 tag object is not
        hashable. URI keys fetched during a ``--license-first`` prepass are cached by resolved URL on ``track.data`` so
        the download pass reuses them without re-fetching.
        """
        at = (str(key), key.base_uri, tuple(sorted(key._extra_params.items())), kid)
        if at in self.drms:
            return self.drms[at], False
        cached = self._cached_uri_drm(key)
        if cached is not None:
            self.drms[at] = cached
            return cached, True
        drm = self.drms[at] = HLS.get_drm(key, self.session, **({"kid": kid} if kid else {}))
        if uri_key(key) and isinstance(drm, ClearKey) and (url := self._uri_key_url(key)) is not None:
            self.track.data.setdefault("hls", {}).setdefault("uri_keys", {})[url] = drm.key
        return drm, True

    def license(self, ctx: DownloadContext) -> None:
        """License the DRM in force at the first wanted segment.

        The DRM of the first EXT-X-KEY tag replaces the track's DRM and keeps its content keys; under --all-drm the
        tag of the other system joins it. Without an EXT-X-KEY tag it licenses the track's own DRM, a bridge stub once
        per Key ID. Like `license_later`, a ``--skip-dl`` licence-only run fetches no AES-128 or SAMPLE-AES key, while
        a ``--license-first`` prepass validates and caches URI keys across all selected spans.
        """
        span = next((span for span in self.spans if self.keys.get(span.start)), None)
        if span is None:
            bridged = self.bridged
            for kid in bridged.kids if bridged else (None,):
                license_drm(self.track, self.drm, ctx, kid, probe=self.first_kid)
            return
        key = self.keys[span.start]
        assert key is not None
        if DOWNLOAD_LICENCE_ONLY.is_set() and not DOWNLOAD_LICENSE_FIRST.is_set() and uri_key(key):
            self.drm = None
            self.track.drm = []
            return
        kid = self.kid(key, span.init_section)
        if DOWNLOAD_LICENSE_FIRST.is_set() and uri_key(key):
            with licensing(ctx):
                drm, _ = self.key_drm(key, kid)
        else:
            drm, _ = self.key_drm(key, kid)
        if isinstance(drm, (Widevine, PlayReady)):
            for held in self.track.drm or []:
                drm.content_keys.update(getattr(held, "content_keys", None) or {})
        self.drm = drm
        self.track.drm = [drm]
        if not isinstance(drm, (Widevine, PlayReady)):
            return
        if DOWNLOAD_ALL_DRM.is_set():
            tags = {id(tag): tag for span in self.spans for tag in span.keys if tag}
            self.track.drm += HLS.alternate_drm(list(tags.values()), drm, self.session, kid)
        license_drm(self.track, drm, ctx, kid)

    def _alternate_drm(self, span: KeySpan, drm: Widevine | PlayReady, kid: UUID | None) -> list[DRM_T]:
        """The other DRM system for `span`: from its EXT-X-KEY tags, else inherited session DRM matching its KID."""
        if alternates := HLS.alternate_drm(span.keys, drm, self.session, kid):
            return alternates
        span_kid = kid or drm._kid or (drm.kids[0] if len(drm.kids) == 1 else None)
        if span_kid is None:
            return []
        other_type = PlayReady if isinstance(drm, Widevine) else Widevine
        matched: list[DRM_T] = []
        for candidate in self.inherited_drm:
            if not isinstance(candidate, other_type) or span_kid not in candidate.kids:
                continue
            if len(candidate.kids) > 1:
                scoped = copy.copy(candidate)
                scoped._kid = span_kid
                scoped.content_keys = dict(candidate.content_keys)
                matched.append(scoped)
            else:
                matched.append(candidate)
        return matched

    @staticmethod
    def _span_all_drm_sig(
        drm: DRM_T, span: KeySpan
    ) -> tuple[int, tuple[tuple[str, str | None, tuple[tuple[str, Any], ...]], ...]]:
        return (
            id(drm),
            tuple((str(tag), tag.base_uri, tuple(sorted(tag._extra_params.items()))) for tag in span.keys if tag),
        )

    def _license_span(self, span: KeySpan | None, drm: DRM_T, ctx: DownloadContext, kid: UUID | None) -> None:
        if DOWNLOAD_ALL_DRM.is_set() and isinstance(drm, (Widevine, PlayReady)) and span is not None:
            effective_kid = kid or drm._kid
            previous_drm = self.track.drm
            self.track.drm = [drm, *self._alternate_drm(span, drm, effective_kid)]
            try:
                license_drm(self.track, drm, ctx, effective_kid)
            finally:
                self.track.drm = previous_drm
        else:
            license_drm(self.track, drm, ctx, kid)

    def license_later(self, ctx: DownloadContext) -> None:
        """License each later pair of EXT-X-KEY tag and init Key ID once.

        A ``--skip-dl`` licence-only run fetches no AES-128 or SAMPLE-AES key; a ``--license-first`` prepass validates
        and caches each selected span's URI key before any segment downloads. Under --all-drm, each later Widevine or
        PlayReady span exposes its own matching alternate DRM on `track.drm` while licensing.
        """
        for span in self.spans:
            key = self.keys.get(span.start)
            if key is None:
                continue
            if uri_key(key):
                if DOWNLOAD_LICENSE_FIRST.is_set():
                    with licensing(ctx):
                        self.key_drm(key, None)
                continue
            kid = self.kid(key, span.init_section)
            drm, new = self.key_drm(key, kid)
            if DOWNLOAD_ALL_DRM.is_set() and isinstance(drm, (Widevine, PlayReady)):
                sig = self._span_all_drm_sig(drm, span)
                if not new and sig in self.licensed_all_drm:
                    continue
                self.licensed_all_drm.add(sig)
                self._license_span(span, drm, ctx, kid)
            elif new:
                license_drm(self.track, drm, ctx, kid)

    def switch(
        self,
        ctx: DownloadContext,
        key: m3u8.model.Key,
        previous: DRM_T | None,
        map_data: tuple[m3u8.model.InitializationSection, bytes] | None,
    ) -> DRM_T:
        """The licensed DRM of `key` for the init segment in `map_data`, with the content keys of `previous` as well.

        The Key ID comes from the init bytes the merge holds. A pair of tag and Key ID gets one licence, and only
        content keys of the same DRM system carry over.
        """
        init_section, init_data = map_data or (None, b"")
        with licensing(ctx):
            kid = self.kid(key, init_section, lambda _: init_data)
            drm, new = self.key_drm(key, kid)
        span = next(
            (
                s
                for s in self.spans
                if self.keys.get(s.start) is key and (init_section is None or s.init_section == init_section)
            ),
            next((s for s in self.spans if self.keys.get(s.start) is key), None),
        )
        if DOWNLOAD_ALL_DRM.is_set() and isinstance(drm, (Widevine, PlayReady)) and span is not None:
            sig = self._span_all_drm_sig(drm, span)
            if new or sig not in self.licensed_all_drm:
                self.licensed_all_drm.add(sig)
                self._license_span(span, drm, ctx, kid)
        elif new:
            license_drm(self.track, drm, ctx, kid)
        if (
            isinstance(drm, (Widevine, PlayReady))
            and isinstance(previous, (Widevine, PlayReady))
            and isinstance(previous, type(drm))
        ):
            for prev_kid, prev_key in previous.content_keys.items():
                drm.content_keys.setdefault(prev_kid, prev_key)
        return drm

    def first_kid(self) -> UUID | None:
        """The Key ID of the first init segment of the playlist."""
        if not self.first_init:
            return None
        return HLS.get_track_kid_from_init(self.track, self.read_init, self.first_init)

    def single_init(self, wanted_segments: list[Any]) -> bool:
        """Whether every wanted segment shares one init segment and one EXT-X-KEY tag, with no discontinuity.

        Only then does the track merge into a single file with one init segment and one set of content keys, which
        segment-by-segment decryption needs. A cipher that is not CENC decrypts every segment alike, so it needs neither
        an init segment nor an EXT-X-KEY tag.
        """
        if len(self.spans) != 1 or any(segment.discontinuity for segment in wanted_segments[1:]):
            return False
        span = self.spans[0]
        return own_cipher(self.drm) or (bool(span.init_section) and (not span.keys or self.first is not None))

    def probe_eligible(self, wanted_segments: list[Any]) -> bool:
        """Whether the pre-download key probe can judge the track's keys on its first segments.

        It needs what `single_init` needs, or one init segment over every wanted segment, with no discontinuity and
        exactly one span under an EXT-X-KEY tag: a clear lead or tail under the same init segment is fine, as the
        probe skips a fragment with no encrypted sample. Per-segment decryption and the rolling merge still need
        `single_init`.
        """
        if self.single_init(wanted_segments):
            return True
        if any(segment.discontinuity for segment in wanted_segments[1:]):
            return False
        init = self.spans[0].init_section if self.spans else None
        encrypted = [span for span in self.spans if self.keys.get(span.start)]
        return bool(init) and len(encrypted) == 1 and all(span.init_section == init for span in self.spans)
