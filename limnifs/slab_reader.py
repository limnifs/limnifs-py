"""Slab reader — locates and extracts a drop's plaintext from a slab.

Mirrors ``limnifs-core::slab_reader`` / ``slab_store``. Walks a slab's
drop records to derive the solid-window boundary (the writer does not
emit an explicit ``drop_count``; the reader computes it from
``total_length - Σ len_in_window``). ``plaintext_for(drop_id)``
returns the decompressed bytes for a drop, supporting store (0x00),
LZ4 (0x01), xz (0x03) and the profile transforms (0x32/0x33/0x34),
ZSTD (0x02) through the optional ``zstd`` extra and Brotli (0x04)
through the optional ``brotli`` extra. Dict-aided drops
(``dict_id != NO_DICT``, spec §5.13) take their dictionary from the
``dictionaries`` map; a drop naming an id with no matching entry is
``Corrupt`` (§3.3).

:class:`SlabStore` binds the slabs of one image to a
``DropId → (slab, record)`` index and holds the resolved dictionaries
plus the dictionary-section version-3 warm-start prefix sources. A
version-2 (or version-3 ZSTD) dictionary drop resolves through the
store itself (the dictionary drop is a standalone ``NO_DICT`` drop). A
version-3 prefix source resolves lazily: the store decodes the source
drop, verifies ``BLAKE3(plaintext) == source_drop_id``, derives the
canonical prefix view for the entry's codec (spec bit-level/59) and
caches it in a bounded working set. Chained sources recurse with a
depth bound (:data:`MAX_PREFIX_CHAIN`); any failure fails the consumer
decode closed with :class:`CorruptError`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from limnifs.codec import decompress, derive_prefix
from limnifs.cursor import Cursor
from limnifs.dictionary_section import (
    DictionarySection,
    PrefixSource,
    ResolvedDictionary,
    resolve_dictionary_section,
)
from limnifs.drop_record import DROP_RECORD_LEN, DropRecord, parse_drop_record
from limnifs.error import CorruptError, ParseError, UnsupportedFeatureError
from limnifs.format_types import DropId
from limnifs.merkle import hash_section
from limnifs.slab_header import SlabHeader, parse_slab_header
from limnifs.slab_index import SlabIndex

#: Prefix of a local sidecar locator; writers emit ``file:<flat name>``.
FILE_LOCATOR_PREFIX = "file:"

#: Maximum chained warm-start prefix resolution depth (spec bit-level/59).
MAX_PREFIX_CHAIN = 64

#: Bound on the store's cached canonical prefix views (8 MiB x 16).
PREFIX_CACHE_MAX_BYTES = 128 * 1024 * 1024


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
        *,
        prefix_lookup: Callable[[int, int], bytes | None] | None = None,
    ) -> bytes:
        """Decode one drop record to plaintext, raising on any problem.

        AEAD-sealed and seekable-container drops are not implemented by
        this reader (``UnsupportedFeatureError``). A dict-aided drop
        must find an entry whose ``class_id`` equals its ``dict_id``
        and whose ``codec_id`` equals its codec (§3.3); otherwise
        ``CorruptError``. Trained dictionary bytes come from
        ``dictionaries``; a version-3 warm-start prefix view is fetched
        through ``prefix_lookup(dict_id, codec_id)`` (the slab store
        supplies the resolved canonical prefix view).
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
        if not record.uses_dictionary:
            return decompress(
                record.representation.codec, raw, record.plaintext_len
            )
        dictionary: bytes | None = None
        prefix_view: bytes | None = None
        entry = (dictionaries or {}).get(record.dict_id)
        if entry is not None:
            if entry.codec_id != record.representation.codec:
                raise CorruptError(
                    f"drop references dict_id 0x{record.dict_id:02X} "
                    f"(codec 0x{record.representation.codec:02X}) but no "
                    "dictionary_section entry matches"
                )
            dictionary = entry.data
        elif prefix_lookup is not None:
            prefix_view = prefix_lookup(record.dict_id, record.representation.codec)
            if prefix_view is None:
                raise CorruptError(
                    f"drop references dict_id 0x{record.dict_id:02X} "
                    f"(codec 0x{record.representation.codec:02X}) but no "
                    "dictionary_section entry matches"
                )
        else:
            raise CorruptError(
                f"drop references dict_id 0x{record.dict_id:02X} "
                f"(codec 0x{record.representation.codec:02X}) but no "
                "dictionary_section entry matches"
            )
        return decompress(
            record.representation.codec,
            raw,
            record.plaintext_len,
            dictionary=dictionary,
            prefix_view=prefix_view,
        )

    def plaintext_for(
        self,
        drop_id: bytes,
        dictionaries: dict[int, ResolvedDictionary] | None = None,
        *,
        prefix_lookup: Callable[[int, int], bytes | None] | None = None,
    ) -> tuple[bool, bytes | Exception | None]:
        """Return ``(True, plaintext)`` on success, ``(False, error)`` on
        an unsupported representation or corrupt drop, or
        ``(False, None)`` if the drop is not in this slab.
        """
        record = self.find_record(drop_id)
        if record is None:
            return False, None
        try:
            return True, self.decode_record(
                record, dictionaries, prefix_lookup=prefix_lookup
            )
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
    """All slabs of one image with a ``DropId → slab`` index, the
    resolved dictionaries (``dict_id`` → bytes) and the dictionary
    section version-3 warm-start prefix sources (``dict_id`` →
    :class:`PrefixSource`). Slab ordinals match the manifest's
    ``slab_index`` order."""

    slabs: list[SlabView] = field(default_factory=list)
    dictionaries: dict[int, ResolvedDictionary] = field(default_factory=dict)
    prefix_sources: dict[int, PrefixSource] = field(default_factory=dict)
    #: ``DropId → (slab ordinal, record index)``, rebuilt from ``slabs``.
    _drop_index: dict[bytes, tuple[int, int]] = field(
        init=False, default_factory=dict, repr=False
    )
    #: Bounded cache of derived canonical prefix views keyed by class_id.
    _prefix_cache: dict[int, bytes] = field(
        init=False, default_factory=dict, repr=False
    )
    _prefix_cache_bytes: int = field(init=False, default=0, repr=False)
    _prefix_depth: int = field(init=False, default=0, repr=False)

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

        Version-2 entries (and version-3 ZSTD entries) are resolved
        through the store itself, so it must already be loaded; the
        dictionary drop is a standalone ``NO_DICT`` drop, so no
        dictionaries are needed beforehand. Version-3 warm-start prefix
        entries are installed as descriptors and resolved lazily on
        first use. Fails closed with :class:`CorruptError` on a missing
        dictionary drop, a decode failure, or a ``DropId`` mismatch, and
        with :class:`UnsupportedFeatureError` for an unknown version-3
        entry codec.
        """
        resolved = resolve_dictionary_section(section, self.plaintext_for)
        self.dictionaries = resolved.dictionaries
        self.prefix_sources = resolved.prefix_sources
        self._prefix_cache = {}
        self._prefix_cache_bytes = 0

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
        return slab.decode_record(
            record, self.dictionaries, prefix_lookup=self._prefix_view_for_drop
        )

    def _prefix_view_for_drop(self, dict_id: int, codec_id: int) -> bytes | None:
        """The canonical prefix view a version-3 consumer drop decodes with.

        ``None`` when no version-3 entry matches ``dict_id`` **and**
        ``codec_id`` (spec bit-level/59 rule 3: a consumer codec that
        differs from the entry's is ``Corrupt``).
        """
        source = self.prefix_sources.get(dict_id)
        if source is None or source.codec_id != codec_id:
            return None
        return self._resolve_prefix_view(source)

    def _resolve_prefix_view(self, source: PrefixSource) -> bytes:
        """Resolve (and cache) a prefix source's canonical prefix view.

        Decodes the source drop through the normal path (it may itself
        be a prefix consumer), verifies ``BLAKE3(plaintext) ==
        source_drop_id``, and derives the codec's canonical prefix view.
        Fails closed with :class:`CorruptError` on a missing source, a
        decode failure, a hash mismatch, or a chain deeper than
        :data:`MAX_PREFIX_CHAIN`.
        """
        cached = self._prefix_cache.get(source.class_id)
        if cached is not None:
            return cached
        label = (
            f"prefix source drop {source.source_drop_id} "
            f"(codec 0x{source.codec_id:02X}, class {source.class_id})"
        )
        if self._prefix_depth >= MAX_PREFIX_CHAIN:
            raise CorruptError(
                f"{label}: warm-start prefix chain exceeds depth {MAX_PREFIX_CHAIN}"
            )
        self._prefix_depth += 1
        try:
            located = self.record_for(source.source_drop_id.raw)
            if located is None:
                raise CorruptError(f"{label}: not present in any slab")
            slab, record = located
            try:
                plaintext = slab.decode_record(
                    record,
                    self.dictionaries,
                    prefix_lookup=self._prefix_view_for_drop,
                )
            except ParseError as e:
                raise CorruptError(f"{label}: decode failed: {e}") from e
            actual = hash_section(plaintext)
            if actual != source.source_drop_id.raw:
                raise CorruptError(
                    f"{label}: commitment mismatch — BLAKE3(plaintext) = "
                    f"{DropId.from_bytes(actual)}, section entry references "
                    f"{source.source_drop_id}"
                )
            view = derive_prefix(source.codec_id, plaintext)
            if view is None:
                raise UnsupportedFeatureError(
                    f"codec 0x{source.codec_id:02X} has no warm-start prefix (xz layer)"
                )
            if len(view) <= PREFIX_CACHE_MAX_BYTES:
                if self._prefix_cache_bytes + len(view) > PREFIX_CACHE_MAX_BYTES:
                    self._prefix_cache.clear()
                    self._prefix_cache_bytes = 0
                self._prefix_cache[source.class_id] = view
                self._prefix_cache_bytes += len(view)
            return view
        finally:
            self._prefix_depth -= 1


__all__ = [
    "FILE_LOCATOR_PREFIX",
    "MAX_PREFIX_CHAIN",
    "PREFIX_CACHE_MAX_BYTES",
    "SlabStore",
    "SlabView",
    "local_sidecar_name",
    "parse_slab",
]
