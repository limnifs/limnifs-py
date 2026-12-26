"""Profile descriptor parser (manifest trailer member, spec §5.11).

The optional trailer's first member describes the writer profile the
image was built with. This reader needs it for one reason only: the
trailer is not self-describing, so locating the dictionary section
(§5.13) requires probing past an optional profile descriptor first.

Spec gap: no bit-level document defines this section (``spec`` only
lists it in the §5.11 trailer order). The layout here follows the
Rust parser ``limnifs-core::profile_descriptor``::

    version (u8 = 1) | name_len (u8) | name (name_len) | flags (u8)

``name_len`` is ``0..=64``; ``0`` means the descriptor is unnamed and
any value above 64 is ``Corrupt`` (spec bit-level/56).
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.cursor import Cursor
from limnifs.error import CorruptError, UnsupportedFeatureError

PROFILE_DESCRIPTOR_SECTION_VERSION = 1

#: Longest profile name the wire carries; longer ``name_len`` bytes
#: mean "unnamed" (no name bytes follow).
MAX_NAME_LEN = 64

FLAG_BLAKE3 = 0x01
FLAG_DEDUP = 0x02
FLAG_CLASSIFY = 0x04
FLAG_VERIFY = 0x08
FLAG_RW = 0x10
FLAG_AUTO_TURNOVER = 0x20


@dataclass(frozen=True, slots=True, eq=True)
class ProfileDescriptor:
    """Parsed profile descriptor."""

    version: int
    profile_name: str | None
    flags: int

    @property
    def blake3_hashing(self) -> bool:
        return bool(self.flags & FLAG_BLAKE3)

    @property
    def cross_file_dedup(self) -> bool:
        return bool(self.flags & FLAG_DEDUP)

    @property
    def content_classification(self) -> bool:
        return bool(self.flags & FLAG_CLASSIFY)

    @property
    def integrity_verify(self) -> bool:
        return bool(self.flags & FLAG_VERIFY)

    @property
    def read_write(self) -> bool:
        return bool(self.flags & FLAG_RW)

    @property
    def auto_turnover(self) -> bool:
        return bool(self.flags & FLAG_AUTO_TURNOVER)


def parse_profile_descriptor(cursor: Cursor) -> ProfileDescriptor:
    """Parse a profile descriptor from the cursor's position."""
    section_version = cursor.read_u8()
    if section_version != PROFILE_DESCRIPTOR_SECTION_VERSION:
        raise UnsupportedFeatureError(
            f"profile_descriptor version {section_version} "
            f"(supported: {PROFILE_DESCRIPTOR_SECTION_VERSION})"
        )
    name_len = cursor.read_u8()
    if name_len > MAX_NAME_LEN:
        raise CorruptError(
            f"profile_descriptor: name_len {name_len} exceeds {MAX_NAME_LEN}"
        )
    profile_name: str | None = None
    if name_len > 0:
        name_bytes = cursor.read(name_len)
        try:
            profile_name = name_bytes.decode("utf-8")
        except UnicodeDecodeError as e:
            raise CorruptError("profile_descriptor: name is not valid UTF-8") from e
    flags = cursor.read_u8()
    return ProfileDescriptor(
        version=section_version,
        profile_name=profile_name,
        flags=flags,
    )


__all__ = [
    "FLAG_AUTO_TURNOVER",
    "FLAG_BLAKE3",
    "FLAG_CLASSIFY",
    "FLAG_DEDUP",
    "FLAG_RW",
    "FLAG_VERIFY",
    "MAX_NAME_LEN",
    "PROFILE_DESCRIPTOR_SECTION_VERSION",
    "ProfileDescriptor",
    "parse_profile_descriptor",
]
