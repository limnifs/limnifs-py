"""Dictionary section parser per spec §5.13
(bit-level/55-dictionary-section.md, bit-level/59-cross-group-prefix.md).

Carries trained compression dictionaries (ZSTD) that drop records
reference through ``dict_id`` (byte 48 of the drop record), and — from
version 3 — warm-start prefix sources for the XZ-family codecs. An
entry's ``class_id`` is the dictionary id a drop's ``dict_id``
resolves to (0 = text, 1 = binary today) and ``codec_id`` is the codec
the entry targets.

- **Version 1** (inline): the dictionary bytes live in the manifest.
- **Version 2** (content-addressed): each entry names a normal drop;
  the dictionary bytes live in a slab, ``DropId = BLAKE3(bytes)``.
- **Version 3** (warm-start prefix sources): the same 34-byte entry
  layout as version 2. A ``codec_id`` of ``0x02`` (ZSTD) keeps the
  version-2 trained-dictionary semantics; a prefix-capable codec
  (``0x03`` xz, ``0x32`` text-xform, ``0x33`` shuffle+xz, ``0x34``
  xml-xform) names a *source* drop whose plaintext's canonical prefix
  view is the consumer's LZMA preset dictionary. Any other codec id in
  a version-3 entry is :class:`UnsupportedFeatureError`.

The section carries no Merkle slot: version-2/3 bytes are committed
transitively (``ManifestRoot → slab_index → SlabId → slab bytes →
drop record → DropId``), which is why :func:`resolve_dictionary_section`
MUST verify ``BLAKE3(plaintext) == drop_id`` for every trained
dictionary entry and why a prefix source's drop id is verified when the
source is resolved (spec bit-level/59). A prefix source is resolved
lazily by the slab store because deriving its canonical prefix view
requires decoding the source drop.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from limnifs.codec import CODEC_ZSTD, supports_prefix
from limnifs.cursor import Cursor
from limnifs.drop_record import NO_DICT
from limnifs.error import CorruptError, ParseError, UnsupportedFeatureError
from limnifs.format_types import DropId
from limnifs.merkle import hash_section

#: Section version 1: dictionary bytes inline in the manifest.
DICTIONARY_SECTION_VERSION = 1

#: Section version 2: entries reference content-addressed drops.
DICTIONARY_SECTION_VERSION_2 = 2

#: Section version 3: version-2 entries plus warm-start prefix sources.
DICTIONARY_SECTION_VERSION_3 = 3

#: Version-1 ceiling on one dictionary's inline bytes (spec rule 4).
MAX_DICT_SIZE = 1024 * 1024

#: Width of one version-2/version-3 entry:
#: codec_id (1) + class_id (1) + drop_id (32).
DICT_ENTRY_V2_LEN = 34


@dataclass(frozen=True, slots=True, eq=True)
class InlineDictionary:
    """Version-1 entry: the dictionary bytes are inline."""

    codec_id: int
    class_id: int
    data: bytes


@dataclass(frozen=True, slots=True, eq=True)
class DictionaryRef:
    """Version-2 entry: names the dictionary drop by ``DropId``.

    Version-3 entries use the same shape: a ``0x02`` (ZSTD) entry names
    a trained dictionary drop, while a prefix-capable ``codec_id`` names
    the warm-start source drop whose canonical prefix view is the
    consumer's LZMA preset dictionary.
    """

    codec_id: int
    class_id: int
    drop_id: DropId

    @property
    def is_prefix_source(self) -> bool:
        """True when the entry's codec is prefix-capable (version 3)."""
        return supports_prefix(self.codec_id)


DictionaryEntry = InlineDictionary | DictionaryRef


@dataclass(frozen=True, slots=True, eq=True)
class ResolvedDictionary:
    """A dictionary entry resolved to concrete bytes, keyed for lookups
    by ``class_id`` (the ``dict_id`` a drop record carries)."""

    codec_id: int
    class_id: int
    data: bytes


@dataclass(frozen=True, slots=True, eq=True)
class PrefixSource:
    """A version-3 warm-start prefix entry, resolved as a descriptor.

    ``source_drop_id`` names an ordinary drop of the image; the preset
    dictionary is the codec's canonical prefix view of that drop's
    plaintext (spec bit-level/59), derived lazily by the slab store.
    """

    codec_id: int
    class_id: int
    source_drop_id: DropId


@dataclass(slots=True, eq=True)
class ResolvedDictionarySection:
    """Output of :func:`resolve_dictionary_section`.

    ``dictionaries`` holds the trained byte dictionaries (v1 inline,
    v2/v3 ZSTD entries) keyed by ``class_id``; ``prefix_sources`` holds
    the version-3 warm-start prefix descriptors keyed by ``class_id``.
    """

    dictionaries: dict[int, ResolvedDictionary] = field(default_factory=dict)
    prefix_sources: dict[int, PrefixSource] = field(default_factory=dict)


@dataclass(slots=True, eq=True)
class DictionarySection:
    """Parsed dictionary section of wire version 1, 2 or 3."""

    version: int
    entries: list[DictionaryEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def is_empty(self) -> bool:
        return not self.entries

    @property
    def prefix_entries(self) -> list[DictionaryRef]:
        """Version-3 entries that are warm-start prefix sources."""
        if self.version != DICTIONARY_SECTION_VERSION_3:
            return []
        return [
            entry
            for entry in self.entries
            if isinstance(entry, DictionaryRef) and supports_prefix(entry.codec_id)
        ]

    @property
    def has_prefix_sources(self) -> bool:
        return bool(self.prefix_entries)

    def entry_for(self, dict_id: int, codec_id: int) -> DictionaryEntry | None:
        """The entry a drop's ``dict_id`` resolves to, or ``None``.

        Per §3.3 the entry is the one whose ``class_id`` equals the
        drop's ``dict_id`` and whose ``codec_id`` matches the drop's
        representation codec. ``class_id`` is unique within a section
        (rule 6), so at most one entry matches.
        """
        for entry in self.entries:
            if entry.class_id == dict_id and entry.codec_id == codec_id:
                return entry
        return None


def parse_dictionary_section(cursor: Cursor) -> DictionarySection:
    """Parse a **version-1** (inline) dictionary section.

    Version 2 and version 3 are rejected with
    :class:`UnsupportedFeatureError` (the pre-v2 behaviour); use
    :func:`parse_dictionary_section_any` for any version.
    """
    section_version = cursor.read_u8()
    if section_version != DICTIONARY_SECTION_VERSION:
        raise UnsupportedFeatureError(
            f"dictionary_section version {section_version} "
            f"(supported: {DICTIONARY_SECTION_VERSION})"
        )
    return _parse_entries(cursor, section_version)


def parse_dictionary_section_any(cursor: Cursor) -> DictionarySection:
    """Parse a dictionary section of wire version 1, 2 or 3.

    Unknown versions fail closed with :class:`UnsupportedFeatureError`
    (rule 2); truncated entries raise :class:`TruncatedError` (rule 3);
    a version-1 dictionary over 1 MiB is :class:`CorruptError`
    (rule 4); duplicate dictionary ids are :class:`CorruptError`
    (rule 6). Version-3 entry codec ids are validated when the section
    is resolved (:func:`resolve_dictionary_section`), matching the
    version-2 commitment checks that also run at resolution time.
    """
    section_version = cursor.read_u8()
    if section_version not in (
        DICTIONARY_SECTION_VERSION,
        DICTIONARY_SECTION_VERSION_2,
        DICTIONARY_SECTION_VERSION_3,
    ):
        raise UnsupportedFeatureError(
            f"dictionary_section version {section_version} "
            f"(supported: {DICTIONARY_SECTION_VERSION}, "
            f"{DICTIONARY_SECTION_VERSION_2}, {DICTIONARY_SECTION_VERSION_3})"
        )
    return _parse_entries(cursor, section_version)


def _parse_entries(cursor: Cursor, section_version: int) -> DictionarySection:
    """Parse the entry array for ``section_version`` and enforce rule 6."""
    if section_version == DICTIONARY_SECTION_VERSION:
        entries: list[DictionaryEntry] = _parse_v1_entries(cursor)
    else:
        entries = _parse_v2_entries(cursor)
    _check_unique_ids(entries)
    return DictionarySection(version=section_version, entries=entries)


def _read_count(cursor: Cursor) -> int:
    return cursor.read_u8()


def _parse_v1_entries(cursor: Cursor) -> list[DictionaryEntry]:
    dict_count = _read_count(cursor)
    entries: list[DictionaryEntry] = []
    for _ in range(dict_count):
        codec_id = cursor.read_u8()
        class_id = _read_class_id(cursor)
        dict_len = cursor.read_u32_le()
        if dict_len > MAX_DICT_SIZE:
            raise CorruptError(
                f"dictionary len {dict_len} exceeds cap {MAX_DICT_SIZE}"
            )
        data = cursor.read(dict_len)
        entries.append(InlineDictionary(codec_id=codec_id, class_id=class_id, data=data))
    return entries


def _parse_v2_entries(cursor: Cursor) -> list[DictionaryEntry]:
    dict_count = _read_count(cursor)
    entries: list[DictionaryEntry] = []
    for _ in range(dict_count):
        codec_id = cursor.read_u8()
        class_id = _read_class_id(cursor)
        drop_id = DropId.from_bytes(cursor.read(32))
        entries.append(DictionaryRef(codec_id=codec_id, class_id=class_id, drop_id=drop_id))
    return entries


def _read_class_id(cursor: Cursor) -> int:
    class_id = cursor.read_u8()
    if class_id == NO_DICT:
        raise CorruptError(
            "dictionary entry class_id 0xFF (the NO_DICT sentinel MUST NOT appear)"
        )
    return class_id


def _check_unique_ids(entries: list[DictionaryEntry]) -> None:
    seen: set[int] = set()
    for entry in entries:
        if entry.class_id in seen:
            raise CorruptError(
                f"duplicate dictionary id {entry.class_id} in dictionary_section"
            )
        seen.add(entry.class_id)


def resolve_dictionary_section(
    section: DictionarySection,
    lookup: Callable[[bytes], bytes | None],
) -> ResolvedDictionarySection:
    """Resolve every entry of ``section`` to bytes or a prefix source.

    Version-1 entries pass through unchanged. Version-2 entries (and
    version-3 ``0x02`` ZSTD entries) name a dictionary drop: ``lookup``
    receives the entry's 32-byte ``drop_id`` and returns the drop's
    decoded plaintext (a standalone ``NO_DICT`` STORE drop), or ``None``
    when no slab holds it. The plaintext is verified —
    ``BLAKE3(plaintext) == drop_id`` — and a missing drop, a decode
    failure, or a mismatch fails closed with :class:`CorruptError`.

    Version-3 entries whose ``codec_id`` is prefix-capable become
    :class:`PrefixSource` descriptors (resolved lazily by the slab
    store — the source drop may itself be a prefix consumer). Any other
    codec id in a version-3 entry is :class:`UnsupportedFeatureError`
    (spec bit-level/59 rule 1).
    """
    resolved = ResolvedDictionarySection()
    for entry in section.entries:
        if isinstance(entry, InlineDictionary):
            resolved.dictionaries[entry.class_id] = ResolvedDictionary(
                codec_id=entry.codec_id, class_id=entry.class_id, data=entry.data
            )
            continue
        if section.version == DICTIONARY_SECTION_VERSION_3 and entry.codec_id != CODEC_ZSTD:
            if not supports_prefix(entry.codec_id):
                raise UnsupportedFeatureError(
                    f"dictionary_section v3 entry codec 0x{entry.codec_id:02X} "
                    f"(class {entry.class_id}) is neither ZSTD nor a "
                    "warm-start prefix codec"
                )
            resolved.prefix_sources[entry.class_id] = PrefixSource(
                codec_id=entry.codec_id,
                class_id=entry.class_id,
                source_drop_id=entry.drop_id,
            )
            continue
        label = (
            f"dictionary drop {entry.drop_id} "
            f"(codec 0x{entry.codec_id:02X}, class {entry.class_id})"
        )
        try:
            plaintext = lookup(entry.drop_id.raw)
        except ParseError as e:
            raise CorruptError(f"{label}: decode failed: {e}") from e
        if plaintext is None:
            raise CorruptError(f"{label}: not present in any slab")
        actual = hash_section(plaintext)
        if actual != entry.drop_id.raw:
            raise CorruptError(
                f"{label}: commitment mismatch — BLAKE3(plaintext) = "
                f"{DropId.from_bytes(actual)}, section entry references {entry.drop_id}"
            )
        resolved.dictionaries[entry.class_id] = ResolvedDictionary(
            codec_id=entry.codec_id, class_id=entry.class_id, data=plaintext
        )
    return resolved


def resolve_dictionaries(
    section: DictionarySection,
    lookup: Callable[[bytes], bytes | None],
) -> dict[int, ResolvedDictionary]:
    """Resolve trained dictionary entries to concrete bytes, keyed by
    ``class_id``.

    Version-1 inline entries and version-2/version-3 ``0x02`` ZSTD
    entries resolve to bytes; version-3 prefix sources are descriptors
    with no bytes of their own and are skipped here (the slab store
    resolves and caches their canonical prefix views; see
    :func:`resolve_dictionary_section`).
    """
    return resolve_dictionary_section(section, lookup).dictionaries


__all__ = [
    "DICTIONARY_SECTION_VERSION",
    "DICTIONARY_SECTION_VERSION_2",
    "DICTIONARY_SECTION_VERSION_3",
    "DICT_ENTRY_V2_LEN",
    "MAX_DICT_SIZE",
    "DictionaryEntry",
    "DictionaryRef",
    "DictionarySection",
    "InlineDictionary",
    "PrefixSource",
    "ResolvedDictionary",
    "ResolvedDictionarySection",
    "parse_dictionary_section",
    "parse_dictionary_section_any",
    "resolve_dictionaries",
    "resolve_dictionary_section",
]
