"""Dictionary section (spec §5.13 / bit-level/55) and dict-aided drops.

Three layers, all on real bytes:

1. Hand-built section bytes (the spec's worked examples) exercise the
   v1/v2 parsers and every validation rule.
2. Hand-built slabs hold the dictionary as a normal STORE drop so the
   version-2 resolution and its ``BLAKE3(plaintext) == drop_id``
   commitment check run without any optional codec.
3. An image built by the Rust ``limni`` writer (``--profile max-read``
   over a corpus that trains a dictionary) proves the Python reader
   against real writer output. Those tests skip when ``limni`` is not
   on ``PATH`` (set ``LIMNI_BIN`` to point at it).

Dictionary-aided drops are ZSTD, so decoding them needs the optional
``zstd`` extra; those tests skip when it is absent. Everything else
runs on the base install (``blake3`` + ``lz4``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from blake3 import blake3

from limnifs import codec as codec_module
from limnifs.builder import (
    DictionaryRefSpec,
    DictionarySectionSpec,
    HistoryEntrySpec,
    HistoryOpSpec,
    InlineDictionarySpec,
    ManifestBuilder,
    ManifestSpec,
    MetadataReferenceInlinedSpec,
    ProfileDescriptorSpec,
)
from limnifs.codec import (
    CODEC_LZ4,
    CODEC_STORE,
    CODEC_ZSTD,
    compress,
    decompress,
    zstd_available,
)
from limnifs.cursor import Cursor
from limnifs.dictionary_section import (
    DICT_ENTRY_V2_LEN,
    DICTIONARY_SECTION_VERSION,
    DICTIONARY_SECTION_VERSION_2,
    MAX_DICT_SIZE,
    DictionaryRef,
    DictionarySection,
    InlineDictionary,
    ResolvedDictionary,
    parse_dictionary_section,
    parse_dictionary_section_any,
    resolve_dictionaries,
)
from limnifs.drop_record import (
    DROP_FLAG_SEEKABLE,
    DROP_RECORD_LEN,
    NO_DICT,
    DropRecord,
    parse_drop_record,
)
from limnifs.error import CorruptError, TruncatedError, UnsupportedFeatureError
from limnifs.format_types import DropId
from limnifs.manifest import (
    dictionary_section_from_manifest,
    parse_manifest,
    walk_required_sections,
)
from limnifs.metadata_reference import (
    METADATA_REFERENCE_SECTION_VERSION_2,
    parse_metadata_reference_section,
)
from limnifs.slab_header import SLAB_FORMAT_VERSION, SLAB_HEADER_LEN, parse_slab_header
from limnifs.slab_index import parse_slab_index_section
from limnifs.slab_reader import SlabStore, parse_slab

requires_zstd = pytest.mark.skipif(
    not zstd_available(), reason="zstd extra not installed (pip install limnifs[zstd])"
)

# Spec worked examples (bit-level/55-dictionary-section.md).
V1_WORKED_EXAMPLE = bytes.fromhex("01 01 02 00 04 00 00 00 d0 cf 11 e0")
V1_EMPTY = bytes.fromhex("01 00")
V2_EMPTY = bytes.fromhex("02 00")


def v2_section(*entries: tuple[int, int, bytes]) -> bytes:
    out = bytearray([DICTIONARY_SECTION_VERSION_2, len(entries)])
    for codec_id, class_id, drop_id in entries:
        out.append(codec_id)
        out.append(class_id)
        out += drop_id
    return bytes(out)


def v1_section(*entries: tuple[int, int, bytes]) -> bytes:
    out = bytearray([DICTIONARY_SECTION_VERSION, len(entries)])
    for codec_id, class_id, data in entries:
        out.append(codec_id)
        out.append(class_id)
        out += len(data).to_bytes(4, "little")
        out += data
    return bytes(out)


# --------------------------------------------------------------------------
# Hand-built slabs with explicit drop-record fields.
# --------------------------------------------------------------------------


@dataclass
class DropSpec:
    drop_id: bytes
    plaintext_len: int
    raw: bytes
    codec: int = CODEC_STORE
    dict_id: int = NO_DICT
    flags: int = 0
    aead: int = 0x00
    ec: int = 0x00


def make_slab(drops: list[DropSpec]) -> bytes:
    """A single-window plaintext slab carrying ``drops`` in order."""
    records = bytearray()
    window = bytearray()
    for d in drops:
        records += d.drop_id
        records += d.plaintext_len.to_bytes(4, "little")
        records += bytes([d.codec, d.aead, d.ec])
        records.append(0x00)  # solid_window_index
        records += len(window).to_bytes(4, "little")
        records += len(d.raw).to_bytes(4, "little")
        records.append(d.dict_id)
        records.append(d.flags)
        window += d.raw
    content = bytes(records) + bytes(window)
    total_length = SLAB_HEADER_LEN + len(content)
    out = bytearray(b"LIM1")
    out += SLAB_FORMAT_VERSION.to_bytes(2, "little")
    out += (0).to_bytes(8, "little")
    out += bytes(32)
    out += total_length.to_bytes(8, "little")
    out.append(0x00)  # ec_descriptor
    out.append(0x00)  # crypto_hint
    out += content
    return bytes(out)


DICTIONARY_BYTES = bytes(range(256)) * 64 + b"a trained dictionary" * 37
DICTIONARY_DROP_ID = blake3(DICTIONARY_BYTES).digest()


def store_drop(plaintext: bytes, dict_id: int = NO_DICT, codec: int = CODEC_STORE) -> DropSpec:
    raw = compress(codec, plaintext) if codec != CODEC_STORE else plaintext
    return DropSpec(
        drop_id=blake3(plaintext).digest(),
        plaintext_len=len(plaintext),
        raw=raw,
        codec=codec,
        dict_id=dict_id,
    )


def single_slab_store(drops: list[DropSpec]) -> SlabStore:
    return SlabStore(slabs=[parse_slab(make_slab(drops))])


def text_ref_section(class_id: int = 0, drop_id: bytes = DICTIONARY_DROP_ID) -> DictionarySection:
    return parse_dictionary_section_any(
        Cursor(v2_section((CODEC_ZSTD, class_id, drop_id)))
    )


def _raise_decode_error(_drop_id: bytes) -> None:
    raise UnsupportedFeatureError("sealed")


# --------------------------------------------------------------------------
# 1. Section parsers.
# --------------------------------------------------------------------------


class TestParseV1:
    def test_worked_example(self) -> None:
        cursor = Cursor(V1_WORKED_EXAMPLE)
        section = parse_dictionary_section(cursor)
        assert section.version == 1
        assert len(section) == 1
        entry = section.entries[0]
        assert isinstance(entry, InlineDictionary)
        assert entry.codec_id == CODEC_ZSTD
        assert entry.class_id == 0
        assert entry.data == bytes.fromhex("d0 cf 11 e0")
        assert cursor.position == len(V1_WORKED_EXAMPLE)

    def test_empty_section(self) -> None:
        section = parse_dictionary_section_any(Cursor(V1_EMPTY))
        assert section.version == 1
        assert section.is_empty

    def test_multiple_entries(self) -> None:
        encoded = v1_section((CODEC_ZSTD, 0, b"text dict"), (CODEC_ZSTD, 1, b"binary dict"))
        section = parse_dictionary_section_any(Cursor(encoded))
        assert [e.class_id for e in section.entries] == [0, 1]
        assert [e.data for e in section.entries] == [b"text dict", b"binary dict"]

    def test_dict_len_above_one_mib_is_corrupt(self) -> None:
        encoded = bytes([1, 1, CODEC_ZSTD, 0]) + (MAX_DICT_SIZE + 1).to_bytes(4, "little")
        with pytest.raises(CorruptError, match="exceeds cap"):
            parse_dictionary_section_any(Cursor(encoded))

    def test_dict_len_exactly_one_mib_is_accepted(self) -> None:
        encoded = v1_section((CODEC_ZSTD, 0, bytes(MAX_DICT_SIZE)))
        section = parse_dictionary_section_any(Cursor(encoded))
        entry = section.entries[0]
        assert isinstance(entry, InlineDictionary)
        assert len(entry.data) == MAX_DICT_SIZE

    def test_truncated_entry_is_too_short(self) -> None:
        encoded = v1_section((CODEC_ZSTD, 0, b"0123456789"))
        for cut in range(1, len(encoded)):
            with pytest.raises(TruncatedError):
                parse_dictionary_section_any(Cursor(encoded[:-cut]))

    def test_duplicate_dictionary_id_is_corrupt(self) -> None:
        encoded = v1_section((CODEC_ZSTD, 0, b"a"), (CODEC_ZSTD, 0, b"b"))
        with pytest.raises(CorruptError, match="duplicate dictionary id 0"):
            parse_dictionary_section_any(Cursor(encoded))

    def test_no_dict_sentinel_class_id_is_corrupt(self) -> None:
        encoded = v1_section((CODEC_ZSTD, NO_DICT, b"a"))
        with pytest.raises(CorruptError, match="NO_DICT sentinel"):
            parse_dictionary_section_any(Cursor(encoded))

    def test_v1_only_parser_rejects_v2(self) -> None:
        with pytest.raises(UnsupportedFeatureError, match="dictionary_section version 2"):
            parse_dictionary_section(Cursor(v2_section((CODEC_ZSTD, 0, bytes(32)))))

    def test_v1_only_parser_enforces_unique_ids_too(self) -> None:
        encoded = v1_section((CODEC_ZSTD, 0, b"a"), (CODEC_ZSTD, 0, b"b"))
        with pytest.raises(CorruptError, match="duplicate dictionary id 0"):
            parse_dictionary_section(Cursor(encoded))


class TestDictionaryWithNonZstdCodec:
    @pytest.mark.parametrize("codec", [CODEC_STORE, CODEC_LZ4])
    def test_known_codec_with_dictionary_is_corrupt(self, codec: int) -> None:
        with pytest.raises(CorruptError, match="must not reference a dictionary"):
            decompress(codec, b"", 0, dictionary=b"dict")

    def test_unknown_codec_with_dictionary_stays_unsupported(self) -> None:
        with pytest.raises(UnsupportedFeatureError, match="decompress codec 0x09"):
            decompress(0x09, b"", 0, dictionary=b"dict")


class TestSlabStoreLoad:
    def test_loads_flat_file_locators(self, tmp_path: Path) -> None:
        slab = make_slab([store_drop(b"hello")])
        (tmp_path / "slab-0-abc.bin").write_bytes(slab)
        index = parse_slab_index_section(
            Cursor(bytes([1]) + (1).to_bytes(4, "little") + bytes(40) + (1).to_bytes(4, "little")
                   + len(b"file:slab-0-abc.bin").to_bytes(4, "little") + b"file:slab-0-abc.bin")
        )
        store = SlabStore.load(tmp_path, index)
        assert store.plaintext_for(blake3(b"hello").digest()) == b"hello"

    @pytest.mark.parametrize(
        "uri",
        [
            "file:../escape.bin",
            "file:/etc/passwd",
            "file:C:\\windows\\x",
            "file:.",
            "file:..",
            "https://host/slab.bin",
        ],
    )
    def test_rejects_non_flat_locators(self, tmp_path: Path, uri: str) -> None:
        (tmp_path / "escape.bin").write_bytes(b"x")
        encoded = uri.encode()
        index = parse_slab_index_section(
            Cursor(bytes([1]) + (1).to_bytes(4, "little") + bytes(40) + (1).to_bytes(4, "little")
                   + len(encoded).to_bytes(4, "little") + encoded)
        )
        with pytest.raises(CorruptError, match="flat name"):
            SlabStore.load(tmp_path, index)


class TestParseV2:
    def test_worked_example(self) -> None:
        drop_id = bytes(range(32))
        encoded = v2_section((CODEC_ZSTD, 0, drop_id))
        assert len(encoded) == 2 + DICT_ENTRY_V2_LEN == 36
        cursor = Cursor(encoded)
        section = parse_dictionary_section_any(cursor)
        assert section.version == 2
        assert section.entries == [
            DictionaryRef(codec_id=CODEC_ZSTD, class_id=0, drop_id=DropId.from_bytes(drop_id))
        ]
        assert cursor.position == len(encoded)

    def test_empty_section(self) -> None:
        section = parse_dictionary_section_any(Cursor(V2_EMPTY))
        assert section.version == 2
        assert section.is_empty

    @pytest.mark.parametrize("cut", [1, 5, 33])
    def test_truncated_entry_is_too_short(self, cut: int) -> None:
        encoded = v2_section((CODEC_ZSTD, 0, bytes(32)))
        with pytest.raises(TruncatedError):
            parse_dictionary_section_any(Cursor(encoded[:-cut]))

    @pytest.mark.parametrize("version", [0, 4, 0xFF])
    def test_unknown_version_fails_closed(self, version: int) -> None:
        with pytest.raises(UnsupportedFeatureError, match=f"dictionary_section version {version}"):
            parse_dictionary_section_any(Cursor(bytes([version, 0])))

    def test_duplicate_dictionary_id_is_corrupt(self) -> None:
        encoded = v2_section((CODEC_ZSTD, 1, bytes(32)), (CODEC_ZSTD, 1, bytes(32)))
        with pytest.raises(CorruptError, match="duplicate dictionary id 1"):
            parse_dictionary_section_any(Cursor(encoded))

    def test_no_dict_sentinel_class_id_is_corrupt(self) -> None:
        encoded = v2_section((CODEC_ZSTD, NO_DICT, bytes(32)))
        with pytest.raises(CorruptError, match="NO_DICT sentinel"):
            parse_dictionary_section_any(Cursor(encoded))

    def test_entry_for_matches_class_and_codec(self) -> None:
        drop_id = bytes(32)
        section = parse_dictionary_section_any(Cursor(v2_section((CODEC_ZSTD, 5, drop_id))))
        entry = section.entry_for(5, CODEC_ZSTD)
        assert isinstance(entry, DictionaryRef)
        assert entry.drop_id.raw == drop_id
        # §3.3: the entry's codec must equal the drop's representation codec.
        assert section.entry_for(5, CODEC_LZ4) is None
        assert section.entry_for(6, CODEC_ZSTD) is None


# --------------------------------------------------------------------------
# 2. Version-2 resolution through the slab store.
# --------------------------------------------------------------------------


class TestResolveV2:
    def test_resolves_dictionary_drop_and_verifies_blake3(self) -> None:
        store = single_slab_store([store_drop(DICTIONARY_BYTES)])
        store.install_dictionaries(text_ref_section())
        resolved = store.dictionaries[0]
        assert resolved.codec_id == CODEC_ZSTD
        assert resolved.data == DICTIONARY_BYTES
        assert blake3(resolved.data).digest() == DICTIONARY_DROP_ID

    def test_dictionary_drop_is_a_standalone_store_drop(self) -> None:
        store = single_slab_store([store_drop(DICTIONARY_BYTES)])
        located = store.record_for(DICTIONARY_DROP_ID)
        assert located is not None
        _, record = located
        assert record.representation.codec == CODEC_STORE
        assert record.dict_id == NO_DICT
        assert record.flags == 0
        # Decodes standalone, before any dictionary is installed.
        assert store.plaintext_for(DICTIONARY_DROP_ID) == DICTIONARY_BYTES

    def test_tampered_drop_id_is_corrupt(self) -> None:
        store = single_slab_store([store_drop(DICTIONARY_BYTES)])
        tampered = bytearray(DICTIONARY_DROP_ID)
        tampered[0] ^= 0x01
        with pytest.raises(CorruptError, match="not present in any slab"):
            store.install_dictionaries(text_ref_section(drop_id=bytes(tampered)))

    def test_tampered_dictionary_bytes_are_corrupt(self) -> None:
        slab = bytearray(make_slab([store_drop(DICTIONARY_BYTES)]))
        slab[SLAB_HEADER_LEN + DROP_RECORD_LEN + 100] ^= 0xFF  # inside the dictionary
        store = SlabStore(slabs=[parse_slab(bytes(slab))])
        with pytest.raises(CorruptError, match="commitment mismatch"):
            store.install_dictionaries(text_ref_section())

    def test_decode_failure_of_dictionary_drop_is_corrupt(self) -> None:
        with pytest.raises(CorruptError, match="decode failed"):
            resolve_dictionaries(text_ref_section(), _raise_decode_error)

    def test_v1_inline_entries_pass_through_without_the_store(self) -> None:
        section = parse_dictionary_section_any(Cursor(v1_section((CODEC_ZSTD, 3, b"inline"))))
        resolved = resolve_dictionaries(
            section, lambda _drop_id: pytest.fail("v1 must not consult the slab store")
        )
        assert resolved[3] == ResolvedDictionary(CODEC_ZSTD, 3, b"inline")

    def test_dict_aided_drop_without_dictionaries_is_corrupt(self) -> None:
        plaintext = b"dict-aided plaintext"
        drop = DropSpec(
            drop_id=blake3(plaintext).digest(),
            plaintext_len=len(plaintext),
            raw=b"\x00" * 8,
            codec=CODEC_ZSTD,
            dict_id=0,
        )
        view = parse_slab(make_slab([drop]))
        with pytest.raises(
            CorruptError, match=r"dict_id 0x00 .* no dictionary_section entry"
        ):
            view.decode_record(view.drop_records[0])

    def test_dict_aided_drop_with_wrong_codec_for_entry_is_corrupt(self) -> None:
        plaintext = b"dict-aided plaintext"
        drop = DropSpec(
            drop_id=blake3(plaintext).digest(),
            plaintext_len=len(plaintext),
            raw=b"\x00" * 8,
            codec=CODEC_LZ4,
            dict_id=7,
        )
        view = parse_slab(make_slab([drop]))
        dictionaries = {7: ResolvedDictionary(CODEC_ZSTD, 7, b"dict")}
        with pytest.raises(CorruptError, match=r"codec 0x01\) but no dictionary_section entry"):
            view.decode_record(view.drop_records[0], dictionaries)


# --------------------------------------------------------------------------
# 3. Drop record: dict_id / flags (50-byte layout).
# --------------------------------------------------------------------------


def parse_with_record_fields(**overrides: int) -> DropRecord:
    """Parse a hand-patched drop record (bytes 48/49 patched after build)."""
    slab = make_slab([store_drop(b"data")])
    cursor = Cursor(slab)
    header = parse_slab_header(cursor)
    record = bytearray(slab[SLAB_HEADER_LEN : SLAB_HEADER_LEN + DROP_RECORD_LEN])
    record[36] = overrides.get("codec", CODEC_STORE)
    record[48] = overrides.get("dict_id", NO_DICT)
    record[49] = overrides.get("flags", 0)
    return parse_drop_record(Cursor(bytes(record)), header)


class TestDropRecordDictFields:
    def test_defaults(self) -> None:
        record = parse_with_record_fields()
        assert DROP_RECORD_LEN == 50
        assert record.dict_id == NO_DICT
        assert record.flags == 0
        assert not record.uses_dictionary

    def test_dict_id_is_parsed(self) -> None:
        record = parse_with_record_fields(dict_id=42)
        assert record.dict_id == 42
        assert record.uses_dictionary

    def test_seekable_flag_is_parsed(self) -> None:
        assert parse_with_record_fields(flags=DROP_FLAG_SEEKABLE).is_seekable

    @pytest.mark.parametrize("flags", [0x02, 0x80, 0xFF])
    def test_reserved_flag_bits_fail_closed(self, flags: int) -> None:
        with pytest.raises(UnsupportedFeatureError, match="reserved bits"):
            parse_with_record_fields(flags=flags)

    def test_seekable_with_dictionary_fails_closed(self) -> None:
        with pytest.raises(UnsupportedFeatureError, match="not combinable"):
            parse_with_record_fields(flags=DROP_FLAG_SEEKABLE, dict_id=0)

    def test_seekable_drop_read_fails_closed(self) -> None:
        drop = store_drop(b"seekable container bytes")
        drop.flags = DROP_FLAG_SEEKABLE
        view = parse_slab(make_slab([drop]))
        ok, error = view.plaintext_for(drop.drop_id)
        assert not ok
        assert isinstance(error, UnsupportedFeatureError)


# --------------------------------------------------------------------------
# 4. Trailer probing from a whole manifest.
# --------------------------------------------------------------------------


def spec_with_trailer(
    profile: ProfileDescriptorSpec | None = None,
    dictionary: DictionarySectionSpec | None = None,
) -> ManifestSpec:
    return ManifestSpec(
        metadata_reference=MetadataReferenceInlinedSpec(metadata=b"\xBB" * 64),
        history=[HistoryEntrySpec(op=HistoryOpSpec.BUILD)],
        profile_descriptor=profile,
        dictionary_section=dictionary,
    )


class TestTrailerProbe:
    def test_absent_when_history_is_the_last_section(self) -> None:
        buf = ManifestBuilder(spec_with_trailer()).build().bytes_
        assert dictionary_section_from_manifest(buf) is None

    def test_layout_a_directly_after_history(self) -> None:
        drop_id = bytes(range(32))
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(entries=(DictionaryRefSpec(CODEC_ZSTD, 1, drop_id),))
        )
        buf = ManifestBuilder(spec).build().bytes_
        walk = walk_required_sections(buf)
        assert walk.trailer_start == len(buf) - 36
        section = dictionary_section_from_manifest(buf)
        assert section is not None and section.version == 2
        entry = section.entries[0]
        assert isinstance(entry, DictionaryRef) and entry.drop_id.raw == drop_id

    def test_layout_b_after_profile_descriptor(self) -> None:
        spec = spec_with_trailer(
            profile=ProfileDescriptorSpec(profile_name="max-read", flags=0x1F),
            dictionary=DictionarySectionSpec(entries=(DictionaryRefSpec(CODEC_ZSTD, 0, bytes(32)),)),
        )
        buf = ManifestBuilder(spec).build().bytes_
        section = dictionary_section_from_manifest(buf)
        assert section is not None and section.version == 2

    def test_profile_descriptor_alone_is_not_a_dictionary(self) -> None:
        spec = spec_with_trailer(profile=ProfileDescriptorSpec("balanced", 0x01))
        buf = ManifestBuilder(spec).build().bytes_
        assert dictionary_section_from_manifest(buf) is None

    def test_v1_section_that_looks_like_a_profile_descriptor(self) -> None:
        # `01 01 02 00 ...`: as a profile descriptor this is version 1,
        # name_len 1, name "\x02", flags 0 — a 4-byte read. The direct
        # dictionary parse consumes the whole section and must win.
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(
                entries=(InlineDictionarySpec(CODEC_ZSTD, 0, bytes.fromhex("d0 cf 11 e0")),)
            )
        )
        buf = ManifestBuilder(spec).build().bytes_
        assert buf[-12:] == V1_WORKED_EXAMPLE
        section = dictionary_section_from_manifest(buf)
        assert section is not None and section.version == 1
        entry = section.entries[0]
        assert isinstance(entry, InlineDictionary)
        assert entry.data == bytes.fromhex("d0 cf 11 e0")

    def test_longest_interpretation_wins(self) -> None:
        # An unnamed profile descriptor `01 00 00` also parses as an
        # empty v1 dictionary section (2 bytes); the profile-first
        # reading reaches the real v2 section and consumes more.
        spec = spec_with_trailer(
            profile=ProfileDescriptorSpec(None, 0),
            dictionary=DictionarySectionSpec(entries=(DictionaryRefSpec(CODEC_ZSTD, 0, bytes(32)),)),
        )
        buf = ManifestBuilder(spec).build().bytes_
        section = dictionary_section_from_manifest(buf)
        assert section is not None and section.version == 2
        assert len(section) == 1

    def test_unknown_trailer_version_is_skipped_not_raised(self) -> None:
        buf = ManifestBuilder(spec_with_trailer()).build().bytes_ + bytes([7, 0, 0, 0])
        assert dictionary_section_from_manifest(buf) is None
        assert parse_manifest(buf).dictionary_section is None

    def test_dictionary_section_has_no_merkle_slot(self) -> None:
        plain = ManifestBuilder(spec_with_trailer()).build()
        with_dict = ManifestBuilder(
            spec_with_trailer(
                dictionary=DictionarySectionSpec(
                    entries=(DictionaryRefSpec(CODEC_ZSTD, 0, bytes(32)),)
                )
            )
        ).build()
        assert with_dict.merkle_root == plain.merkle_root

    def test_parse_manifest_reports_section_and_root(self) -> None:
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(entries=(DictionaryRefSpec(CODEC_ZSTD, 0, bytes(32)),))
        )
        artifact = ManifestBuilder(spec).build()
        manifest = parse_manifest(artifact.bytes_)
        assert manifest.merkle_root == artifact.merkle_root
        assert manifest.dictionary_section is not None
        assert manifest.dictionary_section.version == 2


class TestMetadataReferenceV2:
    """The Rust writer emits metadata_reference version 2 (the spec's
    bit-level/38 still documents v1 only — flagged on limnifs-py#11).
    The walk must handle v2 without needing to decode its codec."""

    @staticmethod
    def _v2_section(codec: int, uncompressed_len: int, blob: bytes) -> bytes:
        out = bytearray([METADATA_REFERENCE_SECTION_VERSION_2])
        out += bytes(32)  # metadata_hash
        out += uncompressed_len.to_bytes(4, "little")
        out.append(codec)
        out += (0).to_bytes(4, "little")  # locator_count
        out += len(blob).to_bytes(4, "little")
        out += blob
        return bytes(out)

    def test_store_codec_v2_round_trips(self) -> None:
        blob = b"metadata blob"
        parsed = parse_metadata_reference_section(
            Cursor(self._v2_section(CODEC_STORE, len(blob), blob))
        )
        assert parsed.inline_metadata == blob
        assert parsed.codec == CODEC_STORE
        assert parsed.decoded_inline_metadata() == blob

    @requires_zstd
    def test_compressed_v2_decodes_with_the_extra(self) -> None:
        import zstandard

        blob = b"metadata blob " * 200
        wire = zstandard.ZstdCompressor(level=3).compress(blob)
        parsed = parse_metadata_reference_section(
            Cursor(self._v2_section(CODEC_ZSTD, len(blob), wire))
        )
        assert parsed.inline_metadata == wire  # wire-faithful
        assert parsed.decoded_inline_metadata() == blob

    def test_compressed_v2_without_extra_fails_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(codec_module, "_zstandard", None)
        parsed = parse_metadata_reference_section(
            Cursor(self._v2_section(CODEC_ZSTD, 10, b"\x28\xb5\x2f\xfd"))  # parses: length given
        )
        with pytest.raises(UnsupportedFeatureError, match="zstd codec"):
            parsed.decoded_inline_metadata()


# --------------------------------------------------------------------------
# 5. ZSTD decode paths (optional extra).
# --------------------------------------------------------------------------


def zstd_dict_frame(plaintext: bytes, dictionary: bytes) -> bytes:
    import zstandard

    dict_data = zstandard.ZstdCompressionDict(
        dictionary, dict_type=zstandard.DICT_TYPE_RAWCONTENT
    )
    return zstandard.ZstdCompressor(dict_data=dict_data, level=1).compress(plaintext)


#: Plaintext that opens with a run of the dictionary's own content, so
#: the encoder emits matches *into* the dictionary (a frame that truly
#: depends on it) rather than only in-frame matches.
DICT_REFERENCING_PLAINTEXT = b"unique prefix! " + DICTIONARY_BYTES[1000:2000] + b" unique tail"


@requires_zstd
class TestDictAidedZstdDecode:
    def test_hand_built_dict_aided_drop_decodes_byte_exact(self) -> None:
        import zstandard

        plaintext = DICT_REFERENCING_PLAINTEXT
        frame = zstd_dict_frame(plaintext, DICTIONARY_BYTES)
        # The dictionary is really used: the dict frame beats the
        # standalone frame by a wide margin.
        standalone = zstandard.ZstdCompressor(level=1).compress(plaintext)
        assert len(frame) * 2 < len(standalone)
        drop = DropSpec(
            drop_id=blake3(plaintext).digest(),
            plaintext_len=len(plaintext),
            raw=frame,
            codec=CODEC_ZSTD,
            dict_id=0,
        )
        store = single_slab_store([store_drop(DICTIONARY_BYTES), drop])
        store.install_dictionaries(text_ref_section())
        assert store.plaintext_for(drop.drop_id) == plaintext

    def test_frame_with_the_wrong_dictionary_is_never_byte_exact(self) -> None:
        # ZSTD raw-content dictionaries are an LZ77 prefix: a wrong
        # dictionary may decode to garbage rather than error. That is
        # exactly why §5.13 relies on the drop's own ``DropId`` check —
        # the decode must either fail or hash to something else.
        plaintext = DICT_REFERENCING_PLAINTEXT
        frame = zstd_dict_frame(plaintext, DICTIONARY_BYTES)
        drop = DropSpec(
            drop_id=blake3(plaintext).digest(),
            plaintext_len=len(plaintext),
            raw=frame,
            codec=CODEC_ZSTD,
            dict_id=0,
        )
        store = single_slab_store([drop])
        store.dictionaries = {0: ResolvedDictionary(CODEC_ZSTD, 0, b"another dictionary")}
        try:
            decoded = store.plaintext_for(drop.drop_id)
        except CorruptError:
            decoded = None
        assert decoded != plaintext

    def test_wrong_plaintext_len_is_corrupt(self) -> None:
        plaintext = DICT_REFERENCING_PLAINTEXT
        frame = zstd_dict_frame(plaintext, DICTIONARY_BYTES)
        drop = DropSpec(
            drop_id=blake3(plaintext).digest(),
            plaintext_len=len(plaintext) + 1,
            raw=frame,
            codec=CODEC_ZSTD,
            dict_id=0,
        )
        store = single_slab_store([store_drop(DICTIONARY_BYTES), drop])
        store.install_dictionaries(text_ref_section())
        with pytest.raises(CorruptError, match="does not match plaintext_len"):
            store.plaintext_for(drop.drop_id)

    def test_standalone_zstd_drop_decodes(self) -> None:
        import zstandard

        plaintext = b"standalone zstd frame " * 100
        frame = zstandard.ZstdCompressor(level=3).compress(plaintext)
        drop = DropSpec(
            drop_id=blake3(plaintext).digest(),
            plaintext_len=len(plaintext),
            raw=frame,
            codec=CODEC_ZSTD,
        )
        view = parse_slab(make_slab([drop]))
        ok, result = view.plaintext_for(drop.drop_id)
        assert ok and result == plaintext


class TestZstdWithoutExtra:
    """Simulate an install without the ``zstd`` extra (the base install)."""

    def test_dict_aided_drop_raises_unsupported_feature(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(codec_module, "_zstandard", None)
        assert not zstd_available()
        drop = DropSpec(
            drop_id=bytes(32),
            plaintext_len=10,
            raw=b"\x28\xb5\x2f\xfd\x00" * 2,
            codec=CODEC_ZSTD,
            dict_id=0,
        )
        view = parse_slab(make_slab([drop]))
        with pytest.raises(UnsupportedFeatureError, match="zstd codec") as info:
            view.decode_record(view.drop_records[0], {0: ResolvedDictionary(CODEC_ZSTD, 0, b"d")})
        assert "extra" in str(info.value)


# --------------------------------------------------------------------------
# 6. Real writer output (Rust ``limni``).
# --------------------------------------------------------------------------


def _limni_binary() -> str | None:
    explicit = os.environ.get("LIMNI_BIN")
    binary = explicit if explicit else shutil.which("limni")
    if not binary or not Path(binary).is_file():
        return None
    # Older limni builds predate profiles/transforms; skip the Rust
    # interop tests rather than failing on an incompatible binary.
    try:
        proc = subprocess.run(
            [binary, "limn", "--help"], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return binary if "--profile" in proc.stdout else None


requires_limni = pytest.mark.skipif(
    _limni_binary() is None, reason="Rust limni not on PATH (set LIMNI_BIN to run)"
)

#: Files in the corpus; comfortably above the writer's training floor
#: (``max-read`` needs 50 samples per class and 1 MiB sampled) and large
#: enough that the trained dictionary pays for itself.
CORPUS_FILES = 160


def _binary_content(i: int) -> bytes:
    """Same shape as ``limnifs-write/tests/dict_section_v2.rs``: a shared
    3 KiB low-entropy block plus a per-file varied tail, 12 KiB total."""
    x = 0x1234_5678
    shared = bytearray()
    while len(shared) < 3 * 1024:
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        shared.append(((x >> 24) & 0x0F) | 0x80)
    out = bytearray(shared)
    n = (i + 1) & 0xFFFFFFFF
    while len(out) < 12 * 1024:
        n ^= (n << 13) & 0xFFFFFFFF
        n ^= n >> 17
        n ^= (n << 5) & 0xFFFFFFFF
        out.append(((n >> 24) & 0x0F) | 0x80)
        out.extend([0x01, 0x02, 0xFE])
    return bytes(out)


@dataclass
class RealImage:
    dir: Path
    manifest: bytes
    writer_root: str
    corpus: dict[str, bytes] = field(default_factory=dict)


@pytest.fixture(scope="session")
def real_image(tmp_path_factory: pytest.TempPathFactory) -> RealImage:
    """Build a dictionary-bearing image with ``limni limn --profile max-read``."""
    limni = _limni_binary()
    if limni is None:
        pytest.skip("Rust limni not available")
    base = tmp_path_factory.mktemp("limnifs-dict-v2")
    corpus_dir = base / "corpus"
    corpus_dir.mkdir()
    corpus: dict[str, bytes] = {}
    for i in range(CORPUS_FILES):
        content = _binary_content(i)
        name = f"bin-{i:03}.dat"
        (corpus_dir / name).write_bytes(content)
        corpus[name] = content
    image_dir = base / "image"
    image_dir.mkdir()
    image = image_dir / "dict.lim"
    proc = subprocess.run(
        [limni, "limn", "--profile", "max-read", str(corpus_dir), str(image)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"limni failed:\n{proc.stdout}\n{proc.stderr}"
    writer_root = None
    for line in proc.stdout.splitlines():
        if line.startswith(f"{image}: wrote") and "b3:" in line:
            writer_root = "b3:" + line.split("b3:", 1)[1].strip()
    assert writer_root is not None, proc.stdout
    return RealImage(
        dir=image_dir,
        manifest=image.read_bytes(),
        writer_root=writer_root,
        corpus=corpus,
    )


@requires_limni
class TestRealDictionaryImage:
    def test_writer_root_is_reproduced(self, real_image: RealImage) -> None:
        manifest = parse_manifest(real_image.manifest)
        assert str(manifest.merkle_root) == real_image.writer_root

    def test_v2_section_is_found_in_the_trailer(self, real_image: RealImage) -> None:
        manifest = parse_manifest(real_image.manifest)
        section = manifest.dictionary_section
        assert section is not None, "fixture must carry a dictionary section"
        assert section.version == 2
        assert not section.is_empty
        # The trailer starts with an optional profile descriptor; the
        # dictionary section is the final member (writer order, §5.11).
        section_offset = len(real_image.manifest) - (2 + 34 * len(section))
        assert section_offset >= manifest.walk.trailer_start
        assert real_image.manifest[section_offset] == 2
        assert real_image.manifest[section_offset + 1] == len(section)
        for entry in section.entries:
            assert isinstance(entry, DictionaryRef)
            assert entry.codec_id == CODEC_ZSTD
            assert entry.class_id != NO_DICT

    def test_dictionary_drop_resolves_from_the_slab(self, real_image: RealImage) -> None:
        manifest = parse_manifest(real_image.manifest)
        assert manifest.dictionary_section is not None
        section = manifest.dictionary_section
        store = SlabStore.load(real_image.dir, manifest.walk.slab_index)
        store.install_dictionaries(section)
        assert len(store.dictionaries) == len(section)
        for entry in section.entries:
            assert isinstance(entry, DictionaryRef)
            resolved = store.dictionaries[entry.class_id]
            assert resolved.codec_id == entry.codec_id
            assert blake3(resolved.data).digest() == entry.drop_id.raw
            located = store.record_for(entry.drop_id.raw)
            assert located is not None
            _, record = located
            assert record.representation.codec == CODEC_STORE
            assert record.dict_id == NO_DICT
            assert record.flags == 0
            assert record.plaintext_len == len(resolved.data)

    def test_tampered_dictionary_bytes_in_a_real_slab_are_corrupt(
        self, real_image: RealImage
    ) -> None:
        manifest = parse_manifest(real_image.manifest)
        assert manifest.dictionary_section is not None
        section = manifest.dictionary_section
        entry = section.entries[0]
        assert isinstance(entry, DictionaryRef)
        store = SlabStore.load(real_image.dir, manifest.walk.slab_index)
        located = store.record_for(entry.drop_id.raw)
        assert located is not None
        slab_view, record = located
        slab_bytes = bytearray(slab_view.bytes_)
        slab_bytes[slab_view.solid_window_start + record.offset_in_window + 100] ^= 0x5A
        tampered_store = SlabStore(slabs=[parse_slab(bytes(slab_bytes))])
        with pytest.raises(CorruptError, match="commitment mismatch"):
            tampered_store.install_dictionaries(section)

    def test_tampered_section_drop_id_is_corrupt(self, real_image: RealImage) -> None:
        manifest = parse_manifest(real_image.manifest)
        assert manifest.dictionary_section is not None
        original_section = manifest.dictionary_section
        store = SlabStore.load(real_image.dir, manifest.walk.slab_index)
        # Flip the first drop_id byte of the first v2 entry: the section
        # is the trailer's final member (an optional profile descriptor
        # may precede it), entries start at +2 and drop_id at +2 within
        # an entry.
        section_offset = len(real_image.manifest) - (2 + 34 * len(original_section))
        tampered = bytearray(real_image.manifest)
        tampered[section_offset + 4] ^= 0x01
        section = dictionary_section_from_manifest(bytes(tampered))
        assert section is not None
        with pytest.raises(CorruptError, match="not present in any slab"):
            store.install_dictionaries(section)

    def test_store_drops_decode_without_the_extra(self, real_image: RealImage) -> None:
        """The dictionary drop (and other STORE drops) decode on the base install."""
        manifest = parse_manifest(real_image.manifest)
        assert manifest.dictionary_section is not None
        store = SlabStore.load(real_image.dir, manifest.walk.slab_index)
        store.install_dictionaries(manifest.dictionary_section)
        decoded = 0
        for slab in store.slabs:
            for record in slab.drop_records:
                if record.uses_dictionary or record.representation.codec != CODEC_STORE:
                    continue
                plain = store.plaintext_for(record.drop_id.raw)
                assert plain is not None
                assert blake3(plain).digest() == record.drop_id.raw
                decoded += 1
        assert decoded >= len(manifest.dictionary_section)

    @requires_zstd
    def test_dict_aided_drops_decode_byte_exact(self, real_image: RealImage) -> None:
        manifest = parse_manifest(real_image.manifest)
        assert manifest.dictionary_section is not None
        store = SlabStore.load(real_image.dir, manifest.walk.slab_index)
        store.install_dictionaries(manifest.dictionary_section)
        corpus_by_id = {blake3(v).digest(): v for v in real_image.corpus.values()}
        dict_aided = 0
        matched_files = 0
        for slab in store.slabs:
            for record in slab.drop_records:
                if not record.uses_dictionary:
                    continue
                dict_aided += 1
                plain = store.plaintext_for(record.drop_id.raw)
                assert plain is not None
                assert len(plain) == record.plaintext_len
                assert blake3(plain).digest() == record.drop_id.raw
                if record.drop_id.raw in corpus_by_id:
                    assert plain == corpus_by_id[record.drop_id.raw]
                    matched_files += 1
        assert dict_aided > 0
        assert matched_files > 0

    @requires_zstd
    def test_cli_report_names_the_dictionary_section(self, real_image: RealImage) -> None:
        from limnifs.cli import _verify_bytes

        report = _verify_bytes(real_image.manifest)
        assert report["merkle_root"] == real_image.writer_root
        dictionary = report["dictionary_section"]
        assert dictionary is not None and dictionary["version"] == 2
        assert dictionary["entries"] >= 1

    def test_dict_aided_drop_without_extra_raises_cleanly(
        self, real_image: RealImage, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manifest = parse_manifest(real_image.manifest)
        assert manifest.dictionary_section is not None
        store = SlabStore.load(real_image.dir, manifest.walk.slab_index)
        store.install_dictionaries(manifest.dictionary_section)
        dict_aided = [r for slab in store.slabs for r in slab.drop_records if r.uses_dictionary]
        assert dict_aided, "fixture must carry dict-aided drops"
        monkeypatch.setattr(codec_module, "_zstandard", None)
        with pytest.raises(UnsupportedFeatureError, match="zstd codec"):
            store.plaintext_for(dict_aided[0].drop_id.raw)
