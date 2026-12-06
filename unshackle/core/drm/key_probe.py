"""The pre-download key probe: prove a vault content key on one encrypted fragment before the bulk download.

``decrypt_verified`` judges a vault content key only after the whole track has downloaded, and with
``decrypt_segments`` no ciphertext is left to retry with. With ``verify_keys_before_download`` on, the
DASH and HLS steps call ``preflight`` after the licence step: it fetches the init segment's first
media fragments, decrypts the first one that holds encrypted samples, and decodes it with FFmpeg.
A wrong vault key is flagged and replaced before any other segment downloads, and a wrong licence key of
a bridged track is flagged and stops the track. A clear fragment never counts as a pass. A pass is not
proof, so the post-download check still runs unchanged.
"""

from __future__ import annotations

import logging
import shutil
import struct
import tempfile
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import UUID

from unshackle.core import binaries
from unshackle.core.config import config
from unshackle.core.constants import DOWNLOAD_CANCELLED, DownloadCancelled
from unshackle.core.drm import ClearKeyCENC, PlayReady, Widevine, needs_decode_check, real_kids
from unshackle.core.drm.cenc import PLACEHOLDER_KIDS
from unshackle.core.drm.key_args import zero_kid_key
from unshackle.core.drm.verify import SENC, kid_windows, senc_protects_samples, walk
from unshackle.core.utils.subprocess import ffmpeg_decodes

if TYPE_CHECKING:
    from unshackle.core.drm.key_resolution import ContentKeyResolver
    from unshackle.core.vaults import KeySource

log = logging.getLogger("download")

PROBE_HOOK: Callable[..., None] | None = None
"""What ``preflight`` hands a probe to: dl sets ``partial(settle, resolver)``. None runs no probe."""

BUDGET = 4
"""The most media fragments one track's probe downloads to find an encrypted one."""


class Verdict(Enum):
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"


class Probe(NamedTuple):
    verdict: Verdict
    kids: frozenset[UUID]  # the KIDs that encrypt the probed fragment; empty unless the verdict judged a key


INCONCLUSIVE = Probe(Verdict.INCONCLUSIVE, frozenset())


def clear_senc(fragment: bytes) -> bool:
    """True when the fragment's moof holds a senc and none of its senc boxes protects a sample."""
    sencs = [senc_protects_samples(fragment, body, end) for kind, body, end in walk(fragment) if kind in SENC]
    return bool(sencs) and not any(sencs)


def probe_key(drm: Any, init: bytes, fragment: Callable[[int], bytes], count: int) -> Probe:
    """Decrypt the first of ``count`` fragments that holds encrypted samples with ``drm``'s keys and decode it.

    ``fragment(i)`` gives the bytes of media fragment ``i``. A fragment with no encrypted sample is
    skipped: it decodes with any key. No encrypted fragment within ``count``, a fetch, decrypt or
    parse error, or a missing FFmpeg is ``INCONCLUSIVE``. The temp files go when the probe ends.
    """
    if not binaries.FFMPEG:
        return INCONCLUSIVE
    work = config.directories.temp
    work.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="keyprobe-", dir=work))
    try:
        sample = tmp / "probe.mp4"
        for i in range(count):
            if DOWNLOAD_CANCELLED.is_set():
                raise DownloadCancelled()
            try:
                data = fragment(i)
            except DownloadCancelled:
                raise
            except Exception as e:
                log.debug(f"Key probe could not fetch fragment {i}: {e!r}")
                return INCONCLUSIVE
            sample.write_bytes(init + data)
            try:
                clear = clear_senc(data)
            except (struct.error, IndexError, ValueError, RecursionError):
                clear = True
            kid_map = None if clear else kid_windows(sample)
            if not kid_map or not kid_map.windows:
                log.debug(f"Key probe skipped fragment {i}: no encrypted sample found")
                continue
            if DOWNLOAD_CANCELLED.is_set():
                raise DownloadCancelled()
            try:
                drm.decrypt(sample)
            except Exception as e:
                log.debug(f"Key probe could not decrypt fragment {i}: {e!r}")
                return INCONCLUSIVE
            verdict = Verdict.PASSED if ffmpeg_decodes(sample, video=kid_map.video) else Verdict.FAILED
            log.debug(f"Key probe of fragment {i}: {verdict.value}")
            return Probe(verdict, frozenset(kid_map.windows))
        return INCONCLUSIVE
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def settle(
    resolver: ContentKeyResolver,
    drm: Any,
    licence: Callable | None,
    track_kid: UUID | None,
    probe: Callable[[], Probe],
) -> None:
    """Probe the vault content keys of ``drm`` and replace each one the probe fails, before the download.

    A KID whose content key a vault (or the server's vault) gave is judged, and on a ``needs_decode_check``
    DRM a licence key too; any other licence key is trusted as ``decrypt_verified`` trusts it. A failed
    vault pair is flagged like a failed post-download check, then the licence runs again, so the request
    reaches the remaining vaults and then the CDM. A key from another vault is probed in its turn.
    ``Vaults.relicensed`` raises when the same pair comes back from its vault, which stops the track before
    its download. As in ``decrypt_verified``, the vault keys of a failed fragment are judged first: a licence
    key is judged only by a failed fragment that no vault key encrypts, and then its pair is flagged and the
    track stops with the error ``decrypt_verified`` raises.
    """
    from unshackle.core.drm.key_resolution import licence_key_refusal

    vaults = resolver.vaults
    bridged = needs_decode_check(drm)
    remote = 1 if resolver.source and resolver.source.key_arrival.needs_no_cdm else 0
    returned: set[tuple[UUID, str]] = set()  # flagged pairs a licence gave again, as decrypt_verified keeps them
    for _ in range((len(vaults) + remote) * len(vaults.tags) + 1):
        keys: dict[UUID, str] = drm.content_keys
        # a pair another track's check proved wrong lost its vault source, so it is replaced without a probe
        bad = {kid: key for kid, key in keys.items() if (kid, key) not in returned and vaults.proved_wrong(kid, key)}
        judged: dict[UUID, KeySource] = {}
        if not bad:
            sourced = {kid: source for kid, key in keys.items() if (source := vaults.source_of(kid, key)) is not None}
            licensed = [kid for kid in real_kids(drm) if kid in keys and kid not in sourced] if bridged else []
            if not sourced and not licensed:
                return
            result = probe()
            if result.verdict is not Verdict.FAILED:
                return
            judged = {kid: source for kid, source in sourced.items() if kid in result.kids}
            if not judged:
                failed = [kid for kid in licensed if kid in result.kids]
                if not failed and PLACEHOLDER_KIDS & result.kids:
                    if fallback := zero_kid_key(keys, real_kids(drm)):
                        failed = [kid for kid in licensed if keys[kid].lower() == fallback]
                if len(failed) == 1:
                    kid = failed[0]
                    vaults.flag_bad_key(kid, drop(resolver, keys, kid), licence=True)
                    raise licence_key_refusal(drm, kid)
                return
            bad = {kid: keys[kid] for kid in judged}
        for kid, key in bad.items():
            drop(resolver, keys, kid)
            if kid in judged:
                log.warning(f"{key} from {judged[kid].name} failed the pre-download check, trying other sources")
                vaults.flag_bad_key(kid, key)
        if licence is None:
            raise ValueError("The content key from the vault did not decrypt the track; run again")
        licence(drm, track_kid=track_kid)
        for kid in sorted(bad):
            if kid != track_kid and kid not in drm.content_keys:
                licence(drm, track_kid=kid)
        returned.update((kid, key) for kid, key in bad.items() if drm.content_keys.get(kid) == key)
        vaults.relicensed(bad, drm.content_keys, judged, store=not bridged)
    raise ValueError("No vault or CDM produced a content key that decrypts the track")


def drop(resolver: ContentKeyResolver, keys: dict[UUID, str], kid: UUID) -> str:
    """Take the content key of ``kid`` off the DRM and out of the run cache; return it."""
    key = keys.pop(kid)
    if resolver.LICENSE_KEY_CACHE.get(kid) == key:
        resolver.LICENSE_KEY_CACHE.pop(kid)
    return key


def preflight(
    drm: Any,
    licence: Callable | None,
    track_kid: UUID | None,
    init: Callable[[], bytes | None],
    urls: list[dict[str, Any]],
    session: Any,
    segments: int | None = None,
) -> None:
    """Probe ``drm``'s vault keys on the first fragments of ``urls`` before the bulk download, when it is on.

    ``urls`` are the track's segment requests, each a ``url`` and its ``headers``; ``init`` gives the
    init segment. ``segments`` is the track's segment count when ``urls`` holds only its first ones.
    A track of one segment gets no probe: its one fragment is the whole download.
    Each fragment downloads once, however many times the probe runs.
    """
    if not (
        config.verify_keys_before_download
        and PROBE_HOOK
        and urls
        and (segments or len(urls)) > 1
        and isinstance(drm, (Widevine, PlayReady, ClearKeyCENC))
        and drm.content_keys
        and binaries.FFMPEG
    ):
        return
    try:
        init_data = init()
    except DownloadCancelled:
        raise
    except Exception as e:
        log.debug(f"Key probe could not fetch the init segment: {e!r}")
        return
    if not init_data:
        return
    from unshackle.core.session import unrecorded

    fetched: dict[int, bytes] = {}

    def fragment(i: int) -> bytes:
        if i not in fetched:
            response = unrecorded(session, "get", urls[i]["url"], headers=urls[i].get("headers") or {})
            response.raise_for_status()
            fetched[i] = response.content
        return fetched[i]

    count = min(BUDGET, len(urls))
    PROBE_HOOK(drm, licence, track_kid, lambda: probe_key(drm, init_data, fragment, count))
