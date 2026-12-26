"""Metadata reference section parser per spec §5.3
(bit-level/38-metadata-reference.md).

Carries the BLAKE3 hash of the layer-2 metadata blob plus the
locators (or inline bytes) needed to fetch it. The Merkle root
(§5.10) commits to ``metadata_hash`` directly so swapping the
metadata blob invalidates the root.

Two wire versions exist; readers switch on the version byte:

- **Version 1**: inline bytes are the uncompressed blob.
- **Version 2** (current writers): adds ``uncompressed_len`` (u32 LE)
  and ``codec`` (u8) after ``metadata_hash``; the inline bytes (or
  the sidecar the locators name) are ``codec``-coded and decode to
  ``uncompressed_len`` bytes. ``metadata_hash`` is still BLAKE3 of the
  **uncompressed** blob.

Spec gap: ``38-metadata-reference.md`` still documents only version 1
("other versions: ``UnsupportedFeature``") while the Rust writer emits
version 2 unconditionally. The v2 layout here follows the Rust parser
(``limnifs-core::metadata_reference``) and is noted in limnifs-py#11.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from limnifs.codec import CODEC_STORE, decompress
from limnifs.cursor import Cursor
from limnifs.error import CorruptError, UnsupportedFeatureError
from limnifs.locator import (
    DEFAULT_LOCATOR_MAX_URI_BYTES,
    LocatorEntry,
    parse_locator_entries,
)

#: Version 1: uncompressed inline/external blob.
METADATA_REFERENCE_SECTION_VERSION = 1

#: Version 2: ``codec``-coded inline/external blob (adds
#: ``uncompressed_len`` + ``codec`` to the fixed prefix).
METADATA_REFERENCE_SECTION_VERSION_2 = 2

#: Default ceiling on the inline metadata blob length (spec §5.3: 1 MiB).
DEFAULT_INLINE_METADATA_MAX_BYTES = 1024 * 1024


@dataclass(slots=True, eq=True)
class MetadataReference:
    """Parsed metadata reference section.

    ``inline_metadata`` holds the bytes **as they are on the wire**
    (for a version-2 section with ``codec != 0x00`` these are still
    compressed); :meth:`decoded_inline_metadata` yields the blob. For
    a version-1 section the two are identical.
    """

    metadata_hash: bytes
    locators: list[LocatorEntry] = field(default_factory=list)
    inline_metadata: bytes | None = None
    #: Codec id of the inline/external blob on the wire (0x00 for v1).
    codec: int = CODEC_STORE
    #: Uncompressed blob length (v2 only; ``None`` for v1).
    uncompressed_len: int | None = None

    def __post_init__(self) -> None:
        if len(self.metadata_hash) != 32:
            raise ValueError(
                f"metadata_hash must be 32 bytes, got {len(self.metadata_hash)}"
            )

    @property
    def is_inlined(self) -> bool:
        return self.inline_metadata is not None

    def decoded_inline_metadata(self) -> bytes | None:
        """The uncompressed inline blob, or ``None`` when external.

        Raises :class:`UnsupportedFeatureError` when ``codec`` is not
        decodable by this install (e.g. ZSTD without the ``zstd``
        extra) and :class:`CorruptError` when the decoded length does
        not match the declared ``uncompressed_len``.
        """
        if self.inline_metadata is None:
            return None
        if self.codec == CODEC_STORE:
            return self.inline_metadata
        decoded = decompress(
            self.codec, self.inline_metadata, self.uncompressed_len or 0
        )
        if self.uncompressed_len is not None and len(decoded) != self.uncompressed_len:
            raise CorruptError(
                f"metadata_reference: decompressed length {len(decoded)} does not "
                f"match declared uncompressed_len {self.uncompressed_len}"
            )
        return decoded


def parse_metadata_reference_section(
    cursor: Cursor,
    max_locator_uri_bytes: int = DEFAULT_LOCATOR_MAX_URI_BYTES,
    max_inline_metadata_bytes: int = DEFAULT_INLINE_METADATA_MAX_BYTES,
) -> MetadataReference:
    """Parse a metadata reference section (version 1 or 2)."""
    section_version = cursor.read_u8()
    if section_version not in (
        METADATA_REFERENCE_SECTION_VERSION,
        METADATA_REFERENCE_SECTION_VERSION_2,
    ):
        raise UnsupportedFeatureError(
            f"metadata_reference section version {section_version} "
            f"(supported: {METADATA_REFERENCE_SECTION_VERSION}, "
            f"{METADATA_REFERENCE_SECTION_VERSION_2})"
        )
    metadata_hash = cursor.read(32)
    uncompressed_len: int | None = None
    codec = CODEC_STORE
    if section_version == METADATA_REFERENCE_SECTION_VERSION_2:
        # v2 fixed prefix: hash, then uncompressed_len, then codec.
        uncompressed_len = cursor.read_u32_le()
        codec = cursor.read_u8()
    locator_count = cursor.read_u32_le()
    locators = parse_locator_entries(
        cursor, count=locator_count, max_uri_bytes=max_locator_uri_bytes
    )
    inline_metadata_len = cursor.read_u32_le()
    inline_metadata: bytes | None = None
    if inline_metadata_len == 0:
        inline_metadata = None
    elif inline_metadata_len > max_inline_metadata_bytes:
        raise CorruptError(
            f"metadata_reference inline_metadata_len {inline_metadata_len} "
            f"exceeds ceiling {max_inline_metadata_bytes}"
        )
    else:
        inline_metadata = cursor.read(inline_metadata_len)
    if not locators and inline_metadata is None:
        raise CorruptError(
            "metadata_reference is unreachable: locator_count=0 and "
            "inline_metadata_len=0 (need at least one source)"
        )
    return MetadataReference(
        metadata_hash=metadata_hash,
        locators=locators,
        inline_metadata=inline_metadata,
        codec=codec,
        uncompressed_len=uncompressed_len,
    )


__all__ = [
    "DEFAULT_INLINE_METADATA_MAX_BYTES",
    "METADATA_REFERENCE_SECTION_VERSION",
    "METADATA_REFERENCE_SECTION_VERSION_2",
    "MetadataReference",
    "parse_metadata_reference_section",
]
