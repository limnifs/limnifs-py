"""Drop record parser per spec §3.3 (bit-level/31-drop-record.md).

One 50-byte descriptor per drop in a slab, locating the drop's bytes
inside one of the slab's solid windows. Bytes 48..50 carry
``dict_id`` (dictionary reference for dict-aided decompression) and
``flags`` (bit0 = SEEKABLE container).
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.cursor import Cursor
from limnifs.error import CorruptError, UnsupportedFeatureError
from limnifs.format_types import DropId, Representation
from limnifs.slab_header import SlabHeader

#: Width of a single drop record on the wire (32 + 4 + 3 + 1 + 4 + 4 + 1 + 1).
DROP_RECORD_LEN = 50

#: ``dict_id`` sentinel: the drop was compressed standalone (§3.3).
NO_DICT = 0xFF

#: ``flags`` bit0: the window bytes are a seekable container
#: (bit-level/48-seekable-container.md), which this reader does not
#: implement.
DROP_FLAG_SEEKABLE = 0x01

#: ``flags`` bits 1..7 are reserved and MUST be 0 (§3.3 rule 1b).
DROP_FLAG_RESERVED_MASK = 0xFE

#: Default per-drop plaintext-size ceiling.
DEFAULT_DROP_MAX_PLAINTEXT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True, eq=True)
class DropRecord:
    """Parsed drop record."""

    drop_id: DropId
    plaintext_len: int
    representation: Representation
    solid_window_index: int
    offset_in_window: int
    len_in_window: int
    dict_id: int = NO_DICT
    flags: int = 0

    @property
    def uses_dictionary(self) -> bool:
        """True when the drop was compressed against a dictionary."""
        return self.dict_id != NO_DICT

    @property
    def is_seekable(self) -> bool:
        """True when the drop's window bytes are a seekable container."""
        return (self.flags & DROP_FLAG_SEEKABLE) != 0


def parse_drop_record(
    cursor: Cursor,
    slab: SlabHeader,
    max_plaintext: int = DEFAULT_DROP_MAX_PLAINTEXT_BYTES,
) -> DropRecord:
    """Parse a single drop record from the cursor's position.

    Performs the self-contained checks of §3.3 rules 1-5: buffer
    length, reserved flag bits, SEEKABLE/dictionary exclusivity, the
    plaintext-size ceiling, slab-vs-record AEAD/EC consistency, and
    the ``offset_in_window + len_in_window`` overflow check. The
    ``solid_window_index`` bound (rule 6) is checked by the slab
    walker once the window layout is known.
    """
    drop_id_bytes = cursor.read(32)
    drop_id = DropId.from_bytes(drop_id_bytes)

    plaintext_len = cursor.read_u32_le()
    if plaintext_len > max_plaintext:
        raise CorruptError(
            f"drop plaintext_len {plaintext_len} exceeds ceiling {max_plaintext}"
        )

    rep_bytes = cursor.read(3)
    representation = Representation.from_bytes(rep_bytes)

    # Cross-field consistency: aead must be 0 in a plaintext slab;
    # ec must be 0 in a no-EC slab.
    if slab.crypto_hint == 0 and representation.aead != 0:
        raise CorruptError(
            f"drop aead 0x{representation.aead:02X} in plaintext slab (crypto_hint=0)"
        )
    if slab.ec_descriptor == 0 and representation.ec != 0:
        raise CorruptError(
            f"drop ec 0x{representation.ec:02X} in no-EC slab (ec_descriptor=0)"
        )

    solid_window_index = cursor.read_u8()
    offset_in_window = cursor.read_u32_le()
    len_in_window = cursor.read_u32_le()

    # Overflow check on offset + len.
    if offset_in_window + len_in_window < offset_in_window:
        raise CorruptError(
            f"drop offset_in_window ({offset_in_window}) + len_in_window ({len_in_window}) overflow"
        )

    dict_id = cursor.read_u8()
    flags = cursor.read_u8()

    # Rule 1b: reserved flag bits are zero.
    if flags & DROP_FLAG_RESERVED_MASK:
        raise UnsupportedFeatureError(
            f"drop flags 0x{flags:02X} (reserved bits 1..7 must be 0)"
        )
    # Rule 1c: a SEEKABLE drop never carries a dictionary.
    if flags & DROP_FLAG_SEEKABLE and dict_id != NO_DICT:
        raise UnsupportedFeatureError(
            f"seekable drop with dict_id 0x{dict_id:02X} (not combinable)"
        )

    return DropRecord(
        drop_id=drop_id,
        plaintext_len=plaintext_len,
        representation=representation,
        solid_window_index=solid_window_index,
        offset_in_window=offset_in_window,
        len_in_window=len_in_window,
        dict_id=dict_id,
        flags=flags,
    )


__all__ = [
    "DEFAULT_DROP_MAX_PLAINTEXT_BYTES",
    "DROP_FLAG_RESERVED_MASK",
    "DROP_FLAG_SEEKABLE",
    "DROP_RECORD_LEN",
    "NO_DICT",
    "DropRecord",
    "parse_drop_record",
]
