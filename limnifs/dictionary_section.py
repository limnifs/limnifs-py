"""Dictionary section parser per spec §5.13
(bit-level/55-dictionary-section.md).

Carries trained compression dictionaries (currently ZSTD) that drop
records reference through ``dict_id`` (byte 48 of the drop record).
An entry's ``class_id`` is the dictionary id a drop's ``dict_id``
resolves to (0 = text, 1 = binary today) and ``codec_id`` is the codec
the dictionary targets.

- **Version 1** (inline): the dictionary bytes live in the manifest.
- **Version 2** (content-addressed): each entry names a normal drop;
  the dictionary bytes live in a slab, ``DropId = BLAKE3(bytes)``.

The section carries no Merkle slot: version-2 bytes are committed
transitively (``ManifestRoot → slab_index → SlabId → slab bytes →
dictionary drop record → DropId``), which is why
:func:`resolve_dictionaries` MUST verify ``BLAKE3(plaintext) ==
drop_id`` for every version-2 entry and fail closed on a missing
drop, a decode failure, or a mismatch.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from limnifs.cursor import Cursor
from limnifs.drop_record import NO_DICT
from limnifs.error import CorruptError, ParseError, UnsupportedFeatureError
from limnifs.format_types import DropId
from limnifs.merkle import hash_section

#: Section version 1: dictionary bytes inline in the manifest.
DICTIONARY_SECTION_VERSION = 1

#: Section version 2: entries reference content-addressed drops.
DICTIONARY_SECTION_VERSION_2 = 2

#: Version-1 ceiling on one dictionary's inline bytes (spec rule 4).
MAX_DICT_SIZE = 1024 * 1024

#: Width of one version-2 entry: codec_id (1) + class_id (1) + drop_id (32).
DICT_ENTRY_V2_LEN = 34


@dataclass(frozen=True, slots=True, eq=True)
class InlineDictionary:
    """Version-1 entry: the dictionary bytes are inline."""

    codec_id: int
    class_id: int
    data: bytes


@dataclass(frozen=True, slots=True, eq=True)
class DictionaryRef:
    """Version-2 entry: names the dictionary drop by ``DropId``."""

    codec_id: int
    class_id: int
    drop_id: DropId


DictionaryEntry = InlineDictionary | DictionaryRef


@dataclass(frozen=True, slots=True, eq=True)
class ResolvedDictionary:
    """A dictionary entry resolved to concrete bytes, keyed for lookups
    by ``class_id`` (the ``dict_id`` a drop record carries)."""

    codec_id: int
    class_id: int
    data: bytes


@dataclass(slots=True, eq=True)
class DictionarySection:
    """Parsed dictionary section of either wire version."""

    version: int
    entries: list[DictionaryEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def is_empty(self) -> bool:
        return not self.entries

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

    Version 2 is rejected with :class:`UnsupportedFeatureError` (the
    pre-v2 behaviour); use :func:`parse_dictionary_section_any` for
    either version.
    """
    section_version = cursor.read_u8()
    if section_version != DICTIONARY_SECTION_VERSION:
        raise UnsupportedFeatureError(
            f"dictionary_section version {section_version} "
            f"(supported: {DICTIONARY_SECTION_VERSION})"
        )
    return _parse_entries(cursor, section_version)


def parse_dictionary_section_any(cursor: Cursor) -> DictionarySection:
    """Parse a dictionary section of either wire version.

    Unknown versions fail closed with :class:`UnsupportedFeatureError`
    (rule 2); truncated entries raise :class:`TruncatedError` (rule 3);
    a version-1 dictionary over 1 MiB is :class:`CorruptError`
    (rule 4); duplicate dictionary ids are :class:`CorruptError`
    (rule 6).
    """
    section_version = cursor.read_u8()
    if section_version not in (DICTIONARY_SECTION_VERSION, DICTIONARY_SECTION_VERSION_2):
        raise UnsupportedFeatureError(
            f"dictionary_section version {section_version} "
            f"(supported: {DICTIONARY_SECTION_VERSION}, "
            f"{DICTIONARY_SECTION_VERSION_2})"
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


def resolve_dictionaries(
    section: DictionarySection,
    lookup: Callable[[bytes], bytes | None],
) -> dict[int, ResolvedDictionary]:
    """Resolve every entry to concrete bytes, keyed by ``class_id``.

    Version-1 entries pass through unchanged. Version-2 entries name a
    dictionary drop: ``lookup`` receives the entry's 32-byte ``drop_id``
    and returns the drop's decoded plaintext (it is a standalone
    ``NO_DICT`` STORE drop), or ``None`` when no slab holds it. The
    plaintext is then verified — ``BLAKE3(plaintext) == drop_id`` — and
    a missing drop, a decode failure, or a mismatch fails closed with
    :class:`CorruptError`. ``codec_id`` is carried through so drop
    reads can apply the §3.3 matching rule (``class_id`` **and** codec).
    """
    resolved: dict[int, ResolvedDictionary] = {}
    for entry in section.entries:
        if isinstance(entry, InlineDictionary):
            resolved[entry.class_id] = ResolvedDictionary(
                codec_id=entry.codec_id, class_id=entry.class_id, data=entry.data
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
        resolved[entry.class_id] = ResolvedDictionary(
            codec_id=entry.codec_id, class_id=entry.class_id, data=plaintext
        )
    return resolved


__all__ = [
    "DICTIONARY_SECTION_VERSION",
    "DICTIONARY_SECTION_VERSION_2",
    "DICT_ENTRY_V2_LEN",
    "MAX_DICT_SIZE",
    "DictionaryEntry",
    "DictionaryRef",
    "DictionarySection",
    "InlineDictionary",
    "ResolvedDictionary",
    "parse_dictionary_section",
    "parse_dictionary_section_any",
    "resolve_dictionaries",
]
