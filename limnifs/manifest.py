"""Manifest walker: required sections, optional trailer, Merkle root.

One place that knows the manifest's section order (spec §5.1):
header → feature flags → metadata reference → slab index → optional
``ec_params`` / ``dms_policy`` (present iff their feature flag is
declared) → history → optional trailer (profile descriptor,
dictionary section, slab hints, vault reference, delta linkage).

The trailer is **not self-describing**: nothing records where history
ends or which optional members follow. Every trailer consumer
therefore starts from :attr:`ManifestWalk.trailer_start` and probes.
:class:`limnifs.dictionary_section` is located this way by
:func:`dictionary_section_from_manifest`.
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.cursor import Cursor
from limnifs.dictionary_section import (
    DictionarySection,
    parse_dictionary_section_any,
)
from limnifs.dms_policy import DmsPolicy, parse_dms_policy_section
from limnifs.ec_params import EcParams, parse_ec_params_section
from limnifs.error import ParseError
from limnifs.feature_flags import FeatureFlags, parse_feature_flags_section
from limnifs.format_types import ManifestRoot
from limnifs.header import ManifestHeader, parse_manifest_header
from limnifs.history import History, parse_history_section
from limnifs.merkle import (
    SectionHashes,
    compute_merkle_root,
    hash_empty_section,
    hash_section,
)
from limnifs.metadata_reference import MetadataReference, parse_metadata_reference_section
from limnifs.profile_descriptor import parse_profile_descriptor
from limnifs.slab_index import SlabIndex, parse_slab_index_section

#: Feature flag declaring an ``ec_params`` section (§5.5).
FEATURE_FLAG_EC_PARAMS = 0x0001
#: Feature flag declaring a ``dms_policy`` section (§5.6).
FEATURE_FLAG_DMS_POLICY = 0x0002


@dataclass(frozen=True, slots=True)
class ManifestWalk:
    """Parsed required sections plus the byte range each one occupies.

    Ranges are ``(start, end)`` half-open intervals into the manifest
    buffer; the Merkle root hashes ``buffer[start:end]`` for each.
    """

    header: ManifestHeader
    feature_flags: FeatureFlags
    metadata_reference: MetadataReference
    slab_index: SlabIndex
    ec_params: EcParams | None
    dms_policy: DmsPolicy | None
    history: History
    header_range: tuple[int, int]
    flags_range: tuple[int, int]
    meta_ref_range: tuple[int, int]
    slab_index_range: tuple[int, int]
    ec_range: tuple[int, int]
    dms_range: tuple[int, int]
    history_range: tuple[int, int]

    @property
    def trailer_start(self) -> int:
        """Offset just past history: where the optional trailer begins."""
        return self.history_range[1]


@dataclass(frozen=True, slots=True)
class Manifest:
    """A fully walked manifest: required sections, dictionary section
    (``None`` when absent) and the computed ``ManifestRoot``."""

    walk: ManifestWalk
    dictionary_section: DictionarySection | None
    merkle_root: ManifestRoot


def walk_required_sections(buffer: bytes) -> ManifestWalk:
    """Walk every required section in order and record its byte range.

    Raises :class:`limnifs.error.ParseError` (a subclass) for any
    malformed required section. Stops after history; the trailer is
    left to the callers that need it.
    """
    cursor = Cursor(buffer)

    header_start = cursor.position
    header = parse_manifest_header(cursor)
    header_end = cursor.position

    flags_start = cursor.position
    flags = parse_feature_flags_section(cursor)
    flags_end = cursor.position

    meta_ref_start = cursor.position
    metadata_reference = parse_metadata_reference_section(cursor)
    meta_ref_end = cursor.position

    slab_index_start = cursor.position
    slab_index = parse_slab_index_section(cursor)
    slab_index_end = cursor.position

    ec_params_start = cursor.position
    ec_params: EcParams | None = None
    if flags.get(FEATURE_FLAG_EC_PARAMS) is not None:
        ec_params = parse_ec_params_section(cursor)
    ec_params_end = cursor.position

    dms_start = cursor.position
    dms_policy: DmsPolicy | None = None
    if flags.get(FEATURE_FLAG_DMS_POLICY) is not None:
        dms_policy = parse_dms_policy_section(cursor)
    dms_end = cursor.position

    history_start = cursor.position
    history = parse_history_section(cursor)
    history_end = cursor.position

    return ManifestWalk(
        header=header,
        feature_flags=flags,
        metadata_reference=metadata_reference,
        slab_index=slab_index,
        ec_params=ec_params,
        dms_policy=dms_policy,
        history=history,
        header_range=(header_start, header_end),
        flags_range=(flags_start, flags_end),
        meta_ref_range=(meta_ref_start, meta_ref_end),
        slab_index_range=(slab_index_start, slab_index_end),
        ec_range=(ec_params_start, ec_params_end),
        dms_range=(dms_start, dms_end),
        history_range=(history_start, history_end),
    )


def section_hashes(walk: ManifestWalk, buffer: bytes) -> SectionHashes:
    """The ten Merkle slot values for a walked manifest.

    ``delta_linkage`` is the empty-section digest: this reader does not
    yet probe the trailer's tail-anchored delta linkage section, so a
    delta image's root is not reproduced here (non-delta images are
    exact). ``ec_params`` / ``dms_policy`` hash their bytes when the
    feature flag declared them and the empty digest otherwise.
    """
    return SectionHashes(
        metadata=walk.metadata_reference.metadata_hash,
        format_header=hash_section(buffer[walk.header_range[0] : walk.header_range[1]]),
        feature_flags=hash_section(buffer[walk.flags_range[0] : walk.flags_range[1]]),
        metadata_reference=hash_section(
            buffer[walk.meta_ref_range[0] : walk.meta_ref_range[1]]
        ),
        slab_index=hash_section(buffer[walk.slab_index_range[0] : walk.slab_index_range[1]]),
        crypto_params=hash_empty_section(),
        ec_params=(
            hash_section(buffer[walk.ec_range[0] : walk.ec_range[1]])
            if walk.ec_params is not None
            else hash_empty_section()
        ),
        dms_policy=(
            hash_section(buffer[walk.dms_range[0] : walk.dms_range[1]])
            if walk.dms_policy is not None
            else hash_empty_section()
        ),
        delta_linkage=hash_empty_section(),
        history=hash_section(buffer[walk.history_range[0] : walk.history_range[1]]),
    )


def parse_manifest(buffer: bytes) -> Manifest:
    """Walk every required section, locate the dictionary section and
    compute the ``ManifestRoot``."""
    walk = walk_required_sections(buffer)
    dictionary_section = dictionary_section_from_manifest(buffer, walk=walk)
    root = compute_merkle_root(section_hashes(walk, buffer))
    return Manifest(
        walk=walk,
        dictionary_section=dictionary_section,
        merkle_root=root,
    )


def _dictionary_section_at(
    buffer: bytes, offset: int
) -> tuple[DictionarySection, int] | None:
    """Parse a dictionary section at ``offset``; ``None`` when nothing
    parses there (the trailer is not self-describing, so a probe that
    fails is simply not this section)."""
    if offset >= len(buffer):
        return None
    probe = Cursor(buffer, offset)
    try:
        section = parse_dictionary_section_any(probe)
    except ParseError:
        return None
    return section, probe.position


def dictionary_section_from_manifest(
    buffer: bytes,
    walk: ManifestWalk | None = None,
) -> DictionarySection | None:
    """Locate the dictionary section (version 1, 2 or 3) in the trailer.

    Probes the two layouts seen in the wild (spec §5.13 rule 7):

    - **A**: the section directly after history (pre-v2 images).
    - **B**: an optional profile descriptor first, then the section
      (writer order, §5.11).

    A version-1 inline section can begin like a profile descriptor
    (both open ``version = 1`` then a small count/length), so when both
    layouts parse the interpretation consuming the most bytes wins.
    Returns ``None`` when neither probe parses — including when the
    trailer's first member is some other section (slab hints, vault
    reference, delta linkage). A dictionary section with an unknown
    version byte is therefore *skipped* here, not raised: the image
    fails closed later when a ``dict_id``-bearing drop cannot be
    decoded because no dictionary resolved for it.

    Raises :class:`limnifs.error.ParseError` for any malformed
    required section (pass a pre-computed ``walk`` to avoid re-walking).
    """
    if walk is None:
        walk = walk_required_sections(buffer)
    history_end = walk.trailer_start
    if history_end >= len(buffer):
        return None

    # Layout A: dictionary section directly after history.
    direct = _dictionary_section_at(buffer, history_end)
    # Layout B (writer order): profile descriptor, then dictionary.
    # ``Cursor.position`` is absolute within ``buffer``.
    via_profile: tuple[DictionarySection, int] | None = None
    profile_probe = Cursor(buffer, history_end)
    try:
        parse_profile_descriptor(profile_probe)
    except ParseError:
        pass
    else:
        via_profile = _dictionary_section_at(buffer, profile_probe.position)

    if direct is None:
        chosen = via_profile
    elif via_profile is None:
        chosen = direct
    else:
        chosen = via_profile if via_profile[1] > direct[1] else direct
    return None if chosen is None else chosen[0]


__all__ = [
    "FEATURE_FLAG_DMS_POLICY",
    "FEATURE_FLAG_EC_PARAMS",
    "Manifest",
    "ManifestWalk",
    "dictionary_section_from_manifest",
    "parse_manifest",
    "section_hashes",
    "walk_required_sections",
]
