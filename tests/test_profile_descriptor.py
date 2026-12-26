"""Profile descriptor parser (spec bit-level/56-profile-descriptor.md)."""

from __future__ import annotations

import pytest

from limnifs.cursor import Cursor
from limnifs.error import CorruptError, UnsupportedFeatureError
from limnifs.profile_descriptor import (
    MAX_NAME_LEN,
    PROFILE_DESCRIPTOR_SECTION_VERSION,
    parse_profile_descriptor,
)


def test_parses_a_named_descriptor() -> None:
    data = bytes([PROFILE_DESCRIPTOR_SECTION_VERSION, 3, *b"web", 0x0F])
    desc = parse_profile_descriptor(Cursor(data))
    assert desc.version == PROFILE_DESCRIPTOR_SECTION_VERSION
    assert desc.profile_name == "web"
    assert desc.flags == 0x0F
    assert desc.blake3_hashing
    assert desc.cross_file_dedup
    assert desc.content_classification
    assert desc.integrity_verify
    assert not desc.read_write
    assert not desc.auto_turnover


def test_parses_an_unnamed_descriptor() -> None:
    desc = parse_profile_descriptor(Cursor(bytes([PROFILE_DESCRIPTOR_SECTION_VERSION, 0, 0x3F])))
    assert desc.profile_name is None
    assert desc.flags == 0x3F
    assert desc.read_write
    assert desc.auto_turnover


def test_rejects_name_len_above_the_cap() -> None:
    data = bytes([PROFILE_DESCRIPTOR_SECTION_VERSION, MAX_NAME_LEN + 1, 0x41, 0x00])
    with pytest.raises(CorruptError):
        parse_profile_descriptor(Cursor(data))


def test_rejects_an_unknown_version() -> None:
    with pytest.raises(UnsupportedFeatureError):
        parse_profile_descriptor(Cursor(bytes([PROFILE_DESCRIPTOR_SECTION_VERSION + 1, 0, 0])))


def test_rejects_an_invalid_utf8_name() -> None:
    data = bytes([PROFILE_DESCRIPTOR_SECTION_VERSION, 2, 0xFF, 0xFE, 0x00])
    with pytest.raises(CorruptError):
        parse_profile_descriptor(Cursor(data))
