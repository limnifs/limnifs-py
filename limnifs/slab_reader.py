"""Slab reader — locates and extracts a drop's plaintext from a slab.

Mirrors ``limnifs-core::slab_reader`` / ``slab_store``. Walks a slab's
drop records to derive the solid-window boundary (the writer does not
emit an explicit ``drop_count``; the reader computes it from
``total_length - Σ len_in_window``). ``plaintext_for(drop_id)``
returns the decompressed bytes for a drop, supporting store (0x00) and
LZ4 (0x01) natively and ZSTD (0x02) through the optional ``zstd``
extra. Dict-aided drops (``dict_id != NO_DICT``, spec §5.13) take
their dictionary from the ``dictionaries`` map; a drop naming an id
with no matching entry is ``Corrupt`` (§3.3).

:class:`SlabStore` binds the slabs of one image to a
``DropId → (slab, record)`` index and holds the resolved dictionaries,
so a version-2 dictionary section can be resolved through the store
itself (the dictionary drop is a standalone ``NO_DICT`` drop).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from limnifs.codec import decompress
from limnifs.cursor import Cursor
from limnifs.dictionary_section import (
    DictionarySection,
    ResolvedDictionary,
    resolve_dictionaries,
)
from limnifs.drop_record import DROP_RECORD_LEN, DropRecord, parse_drop_record
from limnifs.error import CorruptError, UnsupportedFeatureError
from limnifs.slab_header import SlabHeader, parse_slab_header
from limnifs.slab_index import SlabIndex

#: Prefix of a local sidecar locator; writers emit ``file:<flat name>``.
FILE_LOCATOR_PREFIX = "file:"


@dataclass(slots=True)
class SlabView:
    """Parsed slab: header + drop records + view onto the solid window."""

    bytes_: bytes
    header: SlabHeader
    drop_records: list[DropRecord] = field(default_factory=list)
    solid_window_start: int = 0

    def find_record(self, drop_id: bytes) -> DropRecord | None:
        for record in self.drop_records:
            if record.drop_id.raw == drop_id:
                return record
        return None

    def raw_bytes_for(self, record: DropRecord) -> bytes:
        """The drop's window bytes (still coded), bounds-checked."""
        if record.solid_window_index != 0:
            raise UnsupportedFeatureError(
                f"solid_window_index {record.solid_window_index} "
                "(only single-window slabs supported in v0.1)"
            )
        start = self.solid_window_start + record.offset_in_window
        end = start + record.len_in_window
        if end > len(self.bytes_):
            raise CorruptError(
                f"drop range [{start}..{end}] extends past slab length {len(self.bytes_)}"
            )
        return self.bytes_[start:end]

    def decode_record(
        self,
        record: DropRecord,
        dictionaries: dict[int, ResolvedDictionary] | None = None,
    ) -> bytes:
        """Decode one drop record to plaintext, raising on any problem.

        AEAD-sealed and seekable-container drops are not implemented by
        this reader (``UnsupportedFeatureError``). A dict-aided drop
        must find an entry whose ``class_id`` equals its ``dict_id``
        and whose ``codec_id`` equals its codec (§3.3); otherwise
        ``CorruptError``.
        """
        if record.representation.aead != 0x00:
            raise UnsupportedFeatureError(
                f"drop aead 0x{record.representation.aead:02X} "
                "(only plaintext/0x00 supported in v0.1)"
            )
        if record.is_seekable:
            raise UnsupportedFeatureError(
                "seekable container drop (bit-level/48-seekable-container.md)"
            )
        raw = self.raw_bytes_for(record)
        dictionary: bytes | None = None
        if record.uses_dictionary:
            entry = (dictionaries or {}).get(record.dict_id)
            if entry is None or entry.codec_id != record.representation.codec:
                raise CorruptError(
                    f"drop references dict_id 0x{record.dict_id:02X} "
                    f"(codec 0x{record.representation.codec:02X}) but no "
                    "dictionary_section entry matches"
                )
            dictionary = entry.data
        return decompress(
            record.representation.codec,
            raw,
            record.plaintext_len,
            dictionary=dictionary,
        )

    def plaintext_for(
        self,
        drop_id: bytes,
        dictionaries: dict[int, ResolvedDictionary] | None = None,
    ) -> tuple[bool, bytes | Exception | None]:
        """Return ``(True, plaintext)`` on success, ``(False, error)`` on
        an unsupported representation or corrupt drop, or
        ``(False, None)`` if the drop is not in this slab.
        """
        record = self.find_record(drop_id)
        if record is None:
            return False, None
        try:
            return True, self.decode_record(record, dictionaries)
        except (CorruptError, UnsupportedFeatureError) as e:
            return False, e


def parse_slab(data: bytes) -> SlabView:
    """Parse a slab into a :class:`SlabView` that exposes drop records
    and plaintext lookups.

    Walks every drop record to derive the solid-window boundary using
    ``len_in_window`` (the compressed/stored size).
    """
    cursor = Cursor(data)
    header = parse_slab_header(cursor)
    if header.total_length != len(data):
        raise CorruptError(
            f"slab total_length {header.total_length} does not match buffer length {len(data)}"
        )

    drop_records: list[DropRecord] = []
    window_len_sum = 0
    while True:
        cursor_pos = cursor.position
        remaining_after_cursor = header.total_length - cursor_pos
        if remaining_after_cursor == window_len_sum:
            break
        if remaining_after_cursor < window_len_sum:
            raise CorruptError(
                f"slab drop records overran solid window: "
                f"cursor_pos={cursor_pos}, window_sum={window_len_sum}, "
                f"total_length={header.total_length}"
            )
        trailing = remaining_after_cursor - window_len_sum
        if trailing < DROP_RECORD_LEN:
            raise CorruptError(
                f"slab has {trailing} trailing bytes that are neither a full "
                f"drop record ({DROP_RECORD_LEN}B) nor accounted for by the solid window"
            )
        record = parse_drop_record(cursor, header)
        window_len_sum += record.len_in_window
        drop_records.append(record)

    solid_window_start = cursor.position
    return SlabView(
        bytes_=data,
        header=header,
        drop_records=drop_records,
        solid_window_start=solid_window_start,
    )


def local_sidecar_name(uri: str) -> str:
    """Resolve a ``file:`` locator to a flat local file name.

    Gate against path traversal (CWE-22): only a flat name — no ``/``,
    ``\\``, NUL or ``:`` (drive letters, scheme confusion), and not
    ``.`` / ``..`` — may be joined to the image directory. Writer-emitted
    locators are always flat (``slab-0.bin``).
    """
    rest = uri[len(FILE_LOCATOR_PREFIX) :] if uri.startswith(FILE_LOCATOR_PREFIX) else None
    if (
        rest is None
        or not rest
        or rest in (".", "..")
        or "/" in rest
        or "\\" in rest
        or "\0" in rest
        or ":" in rest
    ):
        raise CorruptError(
            f"locator {uri!r} is not a file: URI with a flat name; "
            "local sidecar access requires one"
        )
    return rest


@dataclass(slots=True)
class SlabStore:
    """All slabs of one image with a ``DropId → slab`` index and the
    resolved dictionaries (``dict_id`` → bytes). Slab ordinals match
    the manifest's ``slab_index`` order."""

    slabs: list[SlabView] = field(default_factory=list)
    dictionaries: dict[int, ResolvedDictionary] = field(default_factory=dict)
    #: ``DropId → (slab ordinal, record index)``, rebuilt from ``slabs``.
    _drop_index: dict[bytes, tuple[int, int]] = field(
        init=False, default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        self.reindex()

    def reindex(self) -> None:
        """Rebuild the ``DropId → (slab, record)`` index from ``slabs``."""
        self._drop_index = {}
        for ordinal, slab in enumerate(self.slabs):
            for ridx, record in enumerate(slab.drop_records):
                self._drop_index[record.drop_id.raw] = (ordinal, ridx)

    @classmethod
    def load(cls, image_dir: Path, slab_index: SlabIndex) -> SlabStore:
        """Read every slab named by ``slab_index`` from ``image_dir``.

        Uses each entry's first locator, which must be a ``file:``
        URI with a flat name (see :func:`local_sidecar_name`).
        """
        slabs: list[SlabView] = []
        for entry in slab_index.entries:
            if not entry.locators:
                raise CorruptError(f"slab {entry.slab_id} has no locator")
            name = local_sidecar_name(entry.locators[0].uri)
            slabs.append(parse_slab((image_dir / name).read_bytes()))
        return cls(slabs=slabs)

    def install_dictionaries(self, section: DictionarySection) -> None:
        """Resolve ``section`` through this store and install the results.

        Version-2 entries are resolved through the store itself, so it
        must already be loaded; the dictionary drop is a standalone
        ``NO_DICT`` drop, so no dictionaries are needed beforehand.
        Fails closed with :class:`CorruptError` on a missing drop, a
        decode failure, or a ``DropId`` mismatch.
        """
        self.dictionaries = resolve_dictionaries(section, self.plaintext_for)

    def record_for(self, drop_id: bytes) -> tuple[SlabView, DropRecord] | None:
        located = self._drop_index.get(drop_id)
        if located is None:
            return None
        ordinal, ridx = located
        return self.slabs[ordinal], self.slabs[ordinal].drop_records[ridx]

    def plaintext_for(self, drop_id: bytes) -> bytes | None:
        """Decoded plaintext for ``drop_id``, or ``None`` when no slab
        holds it. Raises on an unsupported or corrupt drop."""
        located = self.record_for(drop_id)
        if located is None:
            return None
        slab, record = located
        return slab.decode_record(record, self.dictionaries)


__all__ = [
    "FILE_LOCATOR_PREFIX",
    "SlabStore",
    "SlabView",
    "local_sidecar_name",
    "parse_slab",
]
