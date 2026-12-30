"""Dictionary section version 3 (warm-start prefix entries, spec
bit-level/55 and 59) and lazy prefix resolution through ``SlabStore``.

Three layers:

1. Hand-built section bytes (the spec's worked example, validation
   rules, encoding through the manifest builder).
2. A fully hand-built Python image (manifest + slab sidecar) whose
   warm-started drop is decoded through a version-3 prefix entry; the
   static warm vectors cover every prefix-capable codec (xz,
   text-xform, shuffle+xz, xml-xform), chained sources, caching, and
   every fail-closed path.
3. Rust ``limni`` cross-checks: a ``max-ratio`` image exercising the
   profile transform codecs (guarded on ``limni`` being on ``PATH`` or
   ``LIMNI_BIN``), and, when ``LIMNI_V3_IMAGE`` names a warm-start
   ``max-ratio`` image directory, its version-3 section and drops.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import warm_vectors as wv
from blake3 import blake3

from limnifs.builder import (
    DictionaryRefSpec,
    DictionarySectionSpec,
    HistoryEntrySpec,
    HistoryOpSpec,
    InlineDictionarySpec,
    ManifestBuilder,
    ManifestSpec,
    MetadataReferenceInlinedSpec,
    PrefixSourceSpec,
    ProfileDescriptorSpec,
    SlabIndexEntrySpec,
)
from limnifs.codec import (
    CODEC_SHUFFLE_XZ,
    CODEC_STORE,
    CODEC_TEXT_XFORM,
    CODEC_XML_XFORM,
    CODEC_XZ,
    CODEC_ZSTD,
)
from limnifs.cursor import Cursor
from limnifs.dictionary_section import (
    DICT_ENTRY_V2_LEN,
    DICTIONARY_SECTION_VERSION_2,
    DICTIONARY_SECTION_VERSION_3,
    DictionaryRef,
    PrefixSource,
    ResolvedDictionary,
    parse_dictionary_section,
    parse_dictionary_section_any,
    resolve_dictionaries,
    resolve_dictionary_section,
)
from limnifs.drop_record import NO_DICT
from limnifs.error import CorruptError, TruncatedError, UnsupportedFeatureError
from limnifs.format_types import SlabId
from limnifs.manifest import dictionary_section_from_manifest, parse_manifest
from limnifs.slab_header import SLAB_FORMAT_VERSION, SLAB_HEADER_LEN
from limnifs.slab_reader import MAX_PREFIX_CHAIN, SlabStore, parse_slab

# Spec worked example (bit-level/59): one xml-xform warm-start prefix
# entry naming group 0's drop, class 2.
V3_WORKED_EXAMPLE = bytes.fromhex("03 01 34 02") + bytes(range(32))
V3_EMPTY = bytes.fromhex("03 00")


def v3_section(*entries: tuple[int, int, bytes]) -> bytes:
    out = bytearray([DICTIONARY_SECTION_VERSION_3, len(entries)])
    for codec_id, class_id, drop_id in entries:
        assert len(drop_id) == 32
        out.append(codec_id)
        out.append(class_id)
        out += drop_id
    return bytes(out)


# --------------------------------------------------------------------------
# Hand-built slabs (same 50-byte drop-record layout as the other tests).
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


def store_drop(plaintext: bytes) -> DropSpec:
    return DropSpec(
        drop_id=blake3(plaintext).digest(),
        plaintext_len=len(plaintext),
        raw=plaintext,
    )


def warm_drop(
    plaintext: bytes, codec_id: int, container: bytes, dict_id: int
) -> DropSpec:
    return DropSpec(
        drop_id=blake3(plaintext).digest(),
        plaintext_len=len(plaintext),
        raw=container,
        codec=codec_id,
        dict_id=dict_id,
    )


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


# --------------------------------------------------------------------------
# 1. Parsing and building version 3.
# --------------------------------------------------------------------------


class TestParseV3:
    def test_worked_example(self) -> None:
        cursor = Cursor(V3_WORKED_EXAMPLE)
        section = parse_dictionary_section_any(cursor)
        assert section.version == DICTIONARY_SECTION_VERSION_3 == 3
        assert len(section) == 1
        assert cursor.position == len(V3_WORKED_EXAMPLE) == 2 + DICT_ENTRY_V2_LEN
        entry = section.entries[0]
        assert isinstance(entry, DictionaryRef)
        assert entry.codec_id == CODEC_XML_XFORM
        assert entry.class_id == 2
        assert entry.drop_id.raw == bytes(range(32))
        assert entry.is_prefix_source
        assert section.has_prefix_sources
        assert section.prefix_entries == [entry]

    def test_empty_section(self) -> None:
        section = parse_dictionary_section_any(Cursor(V3_EMPTY))
        assert section.version == 3
        assert section.is_empty
        assert not section.has_prefix_sources

    def test_zstd_entry_in_v3_is_not_a_prefix_source(self) -> None:
        drop_id = bytes(32)
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_ZSTD, 0, drop_id)))
        )
        entry = section.entries[0]
        assert isinstance(entry, DictionaryRef)
        assert not entry.is_prefix_source
        assert not section.has_prefix_sources
        assert section.prefix_entries == []

    @pytest.mark.parametrize("codec_id", [CODEC_XZ, CODEC_TEXT_XFORM, CODEC_SHUFFLE_XZ, CODEC_XML_XFORM])
    def test_all_prefix_capable_codecs_parse(self, codec_id: int) -> None:
        drop_id = bytes([codec_id]) * 32
        section = parse_dictionary_section_any(Cursor(v3_section((codec_id, 1, drop_id))))
        assert section.version == 3
        assert section.entries[0].is_prefix_source
        assert section.entry_for(1, codec_id) is not None
        assert section.entry_for(1, CODEC_STORE) is None

    def test_mixed_zstd_and_prefix_entries(self) -> None:
        d0, d1 = bytes([0x11]) * 32, bytes([0x22]) * 32
        encoded = v3_section((CODEC_ZSTD, 0, d0), (CODEC_XML_XFORM, 2, d1))
        assert len(encoded) == 2 + 2 * DICT_ENTRY_V2_LEN
        section = parse_dictionary_section_any(Cursor(encoded))
        assert [e.class_id for e in section.entries] == [0, 2]
        assert [e.is_prefix_source for e in section.entries] == [False, True]

    @pytest.mark.parametrize("cut", [1, 5, 33, 35])
    def test_truncated_entry_is_too_short(self, cut: int) -> None:
        encoded = v3_section((CODEC_XML_XFORM, 2, bytes(32)))
        with pytest.raises(TruncatedError):
            parse_dictionary_section_any(Cursor(encoded[:-cut]))

    def test_duplicate_class_id_is_corrupt(self) -> None:
        encoded = v3_section((CODEC_XML_XFORM, 2, bytes(32)), (CODEC_XZ, 2, bytes(32)))
        with pytest.raises(CorruptError, match="duplicate dictionary id 2"):
            parse_dictionary_section_any(Cursor(encoded))

    def test_no_dict_sentinel_class_id_is_corrupt(self) -> None:
        encoded = v3_section((CODEC_XML_XFORM, NO_DICT, bytes(32)))
        with pytest.raises(CorruptError, match="NO_DICT sentinel"):
            parse_dictionary_section_any(Cursor(encoded))

    @pytest.mark.parametrize("version", [0, 4, 5, 0xFF])
    def test_unknown_version_fails_closed(self, version: int) -> None:
        with pytest.raises(UnsupportedFeatureError, match=f"dictionary_section version {version}"):
            parse_dictionary_section_any(Cursor(bytes([version, 0])))

    def test_v1_only_parser_rejects_v3(self) -> None:
        with pytest.raises(UnsupportedFeatureError, match="dictionary_section version 3"):
            parse_dictionary_section(Cursor(V3_WORKED_EXAMPLE))


class TestBuilderV3:
    def test_prefix_entry_encodes_version_3(self) -> None:
        drop_id = bytes(range(32))
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(
                entries=(PrefixSourceSpec(CODEC_XML_XFORM, 2, drop_id),)
            )
        )
        artifact = ManifestBuilder(spec).build()
        assert artifact.bytes_[-36:] == v3_section((CODEC_XML_XFORM, 2, drop_id))
        section = dictionary_section_from_manifest(artifact.bytes_)
        assert section is not None and section.version == 3
        assert section.entries == [
            DictionaryRef(codec_id=CODEC_XML_XFORM, class_id=2, drop_id=section.entries[0].drop_id)
        ]
        assert section.entries[0].drop_id.raw == drop_id

    def test_mixed_zstd_ref_and_prefix_source_encodes_version_3(self) -> None:
        d0, d1 = bytes([0xAA]) * 32, bytes([0xBB]) * 32
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(
                entries=(
                    DictionaryRefSpec(CODEC_ZSTD, 0, d0),
                    PrefixSourceSpec(CODEC_XML_XFORM, 2, d1),
                )
            )
        )
        artifact = ManifestBuilder(spec).build()
        expected = v3_section((CODEC_ZSTD, 0, d0), (CODEC_XML_XFORM, 2, d1))
        assert artifact.bytes_[-len(expected) :] == expected
        section = dictionary_section_from_manifest(artifact.bytes_)
        assert section is not None and section.version == 3
        assert [e.class_id for e in section.entries] == [0, 2]

    def test_explicit_version_3_with_drop_ref_entries(self) -> None:
        drop_id = bytes(32)
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(
                entries=(DictionaryRefSpec(CODEC_ZSTD, 1, drop_id),), version=3
            )
        )
        artifact = ManifestBuilder(spec).build()
        assert artifact.bytes_[-36:] == v3_section((CODEC_ZSTD, 1, drop_id))

    def test_version_mismatch_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="version"):
            ManifestBuilder(
                spec_with_trailer(
                    dictionary=DictionarySectionSpec(
                        entries=(DictionaryRefSpec(CODEC_ZSTD, 0, bytes(32)),), version=1
                    )
                )
            ).build()
        with pytest.raises(ValueError, match="version"):
            ManifestBuilder(
                spec_with_trailer(
                    dictionary=DictionarySectionSpec(
                        entries=(PrefixSourceSpec(CODEC_XML_XFORM, 0, bytes(32)),), version=2
                    )
                )
            ).build()

    def test_inline_and_prefix_mix_is_rejected(self) -> None:
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(
                entries=(
                    InlineDictionarySpec(CODEC_ZSTD, 0, b"dict"),
                    PrefixSourceSpec(CODEC_XML_XFORM, 1, bytes(32)),
                )
            )
        )
        with pytest.raises(ValueError, match="cannot mix inline"):
            ManifestBuilder(spec).build()

    def test_source_drop_id_must_be_32_bytes(self) -> None:
        spec = spec_with_trailer(
            dictionary=DictionarySectionSpec(
                entries=(PrefixSourceSpec(CODEC_XML_XFORM, 0, bytes(31)),)
            )
        )
        with pytest.raises(ValueError, match="source_drop_id must be 32 bytes"):
            ManifestBuilder(spec).build()

    def test_profile_descriptor_then_v3_section_probes_both_layouts(self) -> None:
        drop_id = bytes(range(32))
        buf = ManifestBuilder(
            spec_with_trailer(
                profile=ProfileDescriptorSpec("max-ratio", 0x0F),
                dictionary=DictionarySectionSpec(
                    entries=(PrefixSourceSpec(CODEC_XML_XFORM, 2, drop_id),)
                ),
            )
        ).build().bytes_
        section = dictionary_section_from_manifest(buf)
        assert section is not None and section.version == 3
        assert isinstance(section.entries[0], DictionaryRef)
        assert section.entries[0].drop_id.raw == drop_id

    def test_v3_section_has_no_merkle_slot(self) -> None:
        plain = ManifestBuilder(spec_with_trailer()).build()
        with_v3 = ManifestBuilder(
            spec_with_trailer(
                dictionary=DictionarySectionSpec(
                    entries=(PrefixSourceSpec(CODEC_XML_XFORM, 2, bytes(32)),)
                )
            )
        ).build()
        assert with_v3.merkle_root == plain.merkle_root


# --------------------------------------------------------------------------
# 2. Resolution of version-3 entries.
# --------------------------------------------------------------------------


class TestResolveV3:
    def test_prefix_entry_becomes_a_prefix_source_without_lookup(self) -> None:
        drop_id = bytes(range(32))
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_XML_XFORM, 2, drop_id)))
        )
        resolved = resolve_dictionary_section(
            section, lambda _id: pytest.fail("prefix entries resolve lazily")
        )
        assert resolved.dictionaries == {}
        assert resolved.prefix_sources == {
            2: PrefixSource(
                codec_id=CODEC_XML_XFORM,
                class_id=2,
                source_drop_id=section.entries[0].drop_id,
            )
        }
        assert resolved.prefix_sources[2].source_drop_id.raw == drop_id

    def test_v3_zstd_entry_resolves_as_a_dictionary_drop(self) -> None:
        dictionary = b"trained dictionary bytes" * 40
        drop_id = blake3(dictionary).digest()
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_ZSTD, 0, drop_id), (CODEC_XML_XFORM, 2, bytes(32))))
        )
        resolved = resolve_dictionary_section(
            section, lambda raw: dictionary if raw == drop_id else None
        )
        assert resolved.dictionaries == {0: ResolvedDictionary(CODEC_ZSTD, 0, dictionary)}
        assert list(resolved.prefix_sources) == [2]

    def test_v3_zstd_entry_verifies_commitment(self) -> None:
        drop_id = bytes(32)
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_ZSTD, 0, drop_id)))
        )
        with pytest.raises(CorruptError, match="commitment mismatch"):
            resolve_dictionary_section(section, lambda _raw: b"not matching")

    def test_resolve_dictionaries_skips_prefix_entries(self) -> None:
        dictionary = b"trained" * 30
        drop_id = blake3(dictionary).digest()
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_ZSTD, 0, drop_id), (CODEC_XZ, 3, bytes(32))))
        )
        dictionaries = resolve_dictionaries(
            section, lambda raw: dictionary if raw == drop_id else None
        )
        assert list(dictionaries) == [0]
        assert dictionaries[0].data == dictionary

    @pytest.mark.parametrize("codec_id", [0x04, 0x09, 0x25, 0x35, 0xFE])
    def test_unknown_v3_entry_codec_is_unsupported(self, codec_id: int) -> None:
        section = parse_dictionary_section_any(
            Cursor(v3_section((codec_id, 1, bytes(32))))
        )
        with pytest.raises(
            UnsupportedFeatureError,
            match="neither ZSTD nor a warm-start prefix codec",
        ):
            resolve_dictionary_section(section, lambda _raw: None)

    def test_v2_prefix_codec_entry_keeps_v2_dictionary_semantics(self) -> None:
        # In version 2 every entry names a dictionary drop regardless of
        # codec id; only version 3 gives prefix-capable codecs the
        # source-drop meaning.
        dictionary = b"v2 dictionary bytes" * 20
        drop_id = blake3(dictionary).digest()
        encoded = bytearray([DICTIONARY_SECTION_VERSION_2, 1, CODEC_XML_XFORM, 2])
        encoded += drop_id
        section = parse_dictionary_section_any(Cursor(bytes(encoded)))
        resolved = resolve_dictionaries(section, lambda raw: dictionary if raw == drop_id else None)
        assert resolved[2] == ResolvedDictionary(CODEC_XML_XFORM, 2, dictionary)


# --------------------------------------------------------------------------
# 3. Lazy prefix resolution through SlabStore.
# --------------------------------------------------------------------------

PREFIX_CASES = [
    pytest.param(
        CODEC_XZ, wv.XZ_SOURCE, wv.XZ_PAYLOAD, wv.XZ_WARM, id="xz"
    ),
    pytest.param(
        CODEC_TEXT_XFORM,
        wv.TEXT_SOURCE,
        wv.TEXT_PLAINTEXT,
        wv.TEXT_WARM_MODE0,
        id="text-xform",
    ),
    pytest.param(
        CODEC_XML_XFORM,
        wv.XML_SOURCE,
        wv.XML_PLAINTEXT,
        wv.XML_WARM_MODE0,
        id="xml-xform",
    ),
    pytest.param(
        CODEC_SHUFFLE_XZ,
        wv.SHUFFLE_SOURCE,
        wv.SHUFFLE_PLAINTEXT,
        wv.SHUFFLE_WARM,
        id="shuffle+xz",
    ),
]


def build_prefix_store(
    codec_id: int,
    source: bytes,
    plaintext: bytes,
    container: bytes,
    *,
    class_id: int = 2,
) -> tuple[SlabStore, bytes]:
    source_drop = store_drop(source)
    consumer_drop = warm_drop(plaintext, codec_id, container, class_id)
    section = parse_dictionary_section_any(
        Cursor(v3_section((codec_id, class_id, source_drop.drop_id)))
    )
    store = SlabStore(slabs=[parse_slab(make_slab([source_drop, consumer_drop]))])
    store.install_dictionaries(section)
    return store, consumer_drop.drop_id


class TestSlabStorePrefix:
    @pytest.mark.parametrize(
        ("codec_id", "source", "plaintext", "container"), PREFIX_CASES
    )
    def test_warm_drop_decodes_byte_exact(
        self, codec_id: int, source: bytes, plaintext: bytes, container: bytes
    ) -> None:
        store, drop_id = build_prefix_store(codec_id, source, plaintext, container)
        assert store.dictionaries == {}
        assert list(store.prefix_sources) == [2]
        source_entry = store.prefix_sources[2]
        assert source_entry.codec_id == codec_id
        assert source_entry.source_drop_id.raw == blake3(source).digest()
        decoded = store.plaintext_for(drop_id)
        assert decoded == plaintext
        assert blake3(decoded).digest() == drop_id
        # The source drop itself decodes standalone.
        assert store.plaintext_for(blake3(source).digest()) == source

    def test_cached_view_reused_on_second_decode(self) -> None:
        store, drop_id = build_prefix_store(
            CODEC_XML_XFORM, wv.XML_SOURCE, wv.XML_PLAINTEXT, wv.XML_WARM_MODE0
        )
        assert store.plaintext_for(drop_id) == wv.XML_PLAINTEXT
        assert store.plaintext_for(drop_id) == wv.XML_PLAINTEXT
        assert 2 in store.prefix_sources
        # The source drop is STORE; decoding again did not disturb state.
        assert store._prefix_depth == 0

    def test_chained_prefix_sources_resolve_recursively(self) -> None:
        drop_a = store_drop(wv.CHAIN_A)
        drop_b = warm_drop(wv.CHAIN_B, CODEC_XZ, wv.CHAIN_WARM_AB, 7)
        drop_c = warm_drop(wv.CHAIN_C, CODEC_XZ, wv.CHAIN_WARM_BC, 8)
        section = parse_dictionary_section_any(
            Cursor(
                v3_section(
                    (CODEC_XZ, 7, drop_a.drop_id),
                    (CODEC_XZ, 8, drop_b.drop_id),
                )
            )
        )
        store = SlabStore(slabs=[parse_slab(make_slab([drop_a, drop_b, drop_c]))])
        store.install_dictionaries(section)
        assert store.plaintext_for(drop_c.drop_id) == wv.CHAIN_C
        assert store.plaintext_for(drop_b.drop_id) == wv.CHAIN_B
        assert store.plaintext_for(drop_a.drop_id) == wv.CHAIN_A
        assert store._prefix_depth == 0

    def test_full_manifest_plus_slab_sidecar_round_trip(self, tmp_path: Path) -> None:
        source_drop = store_drop(wv.XML_SOURCE)
        consumer_drop = warm_drop(
            wv.XML_PLAINTEXT, CODEC_XML_XFORM, wv.XML_WARM_MODE0, 2
        )
        slab = make_slab([source_drop, consumer_drop])
        (tmp_path / "slab-0.bin").write_bytes(slab)
        spec = ManifestSpec(
            metadata_reference=MetadataReferenceInlinedSpec(metadata=b"\xCC" * 64),
            history=[HistoryEntrySpec(op=HistoryOpSpec.BUILD)],
            slab_index=[
                SlabIndexEntrySpec(
                    slab_id=SlabId(ordinal=0, hash_=blake3(slab).digest()),
                    locators=["file:slab-0.bin"],
                )
            ],
            profile_descriptor=ProfileDescriptorSpec("max-ratio", 0x0F),
            dictionary_section=DictionarySectionSpec(
                entries=(PrefixSourceSpec(CODEC_XML_XFORM, 2, source_drop.drop_id),)
            ),
        )
        artifact = ManifestBuilder(spec).build()
        (tmp_path / "image.lim").write_bytes(artifact.bytes_)
        manifest = parse_manifest(artifact.bytes_)
        assert manifest.merkle_root == artifact.merkle_root
        assert manifest.dictionary_section is not None
        assert manifest.dictionary_section.version == 3
        assert manifest.dictionary_section.has_prefix_sources
        store = SlabStore.load(tmp_path, manifest.walk.slab_index)
        store.install_dictionaries(manifest.dictionary_section)
        assert store.plaintext_for(consumer_drop.drop_id) == wv.XML_PLAINTEXT

    def test_missing_source_drop_is_corrupt(self) -> None:
        source_drop = store_drop(wv.XML_SOURCE)
        consumer_drop = warm_drop(
            wv.XML_PLAINTEXT, CODEC_XML_XFORM, wv.XML_WARM_MODE0, 2
        )
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_XML_XFORM, 2, blake3(b"absent").digest())))
        )
        store = SlabStore(slabs=[parse_slab(make_slab([source_drop, consumer_drop]))])
        store.install_dictionaries(section)
        with pytest.raises(CorruptError, match="not present in any slab"):
            store.plaintext_for(consumer_drop.drop_id)

    def test_source_commitment_mismatch_is_corrupt(self) -> None:
        source_drop = store_drop(wv.XML_SOURCE)
        consumer_drop = warm_drop(
            wv.XML_PLAINTEXT, CODEC_XML_XFORM, wv.XML_WARM_MODE0, 2
        )
        slab = bytearray(make_slab([source_drop, consumer_drop]))
        # Flip a byte inside the source drop's STORE bytes.
        slab[SLAB_HEADER_LEN + 2 * 50 + 7] ^= 0x5A
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_XML_XFORM, 2, source_drop.drop_id)))
        )
        store = SlabStore(slabs=[parse_slab(bytes(slab))])
        store.install_dictionaries(section)
        with pytest.raises(CorruptError, match="commitment mismatch"):
            store.plaintext_for(consumer_drop.drop_id)

    def test_consumer_codec_must_match_entry_codec(self) -> None:
        source_drop = store_drop(wv.XML_SOURCE)
        # Entry says xml-xform (0x34); consumer claims xz (0x03).
        consumer_drop = warm_drop(wv.XML_PLAINTEXT, CODEC_XZ, wv.XML_WARM_MODE0, 2)
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_XML_XFORM, 2, source_drop.drop_id)))
        )
        store = SlabStore(slabs=[parse_slab(make_slab([source_drop, consumer_drop]))])
        store.install_dictionaries(section)
        with pytest.raises(
            CorruptError, match=r"dict_id 0x02 \(codec 0x03\) but no dictionary_section entry matches"
        ):
            store.plaintext_for(consumer_drop.drop_id)

    def test_wrong_source_plaintext_fails_closed(self) -> None:
        # The entry commits to a valid, present drop, but not the one
        # the warm stream was seeded from: the derived prefix view is
        # wrong and the consumer's inner XZ stream fails closed.
        other_source = b"unrelated source plaintext " * 80
        other_drop = store_drop(other_source)
        consumer_drop = warm_drop(
            wv.XML_PLAINTEXT, CODEC_XML_XFORM, wv.XML_WARM_MODE0, 2
        )
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_XML_XFORM, 2, other_drop.drop_id)))
        )
        store = SlabStore(slabs=[parse_slab(make_slab([other_drop, consumer_drop]))])
        store.install_dictionaries(section)
        with pytest.raises(CorruptError):
            store.plaintext_for(consumer_drop.drop_id)

    def test_unknown_v3_codec_fails_at_install(self) -> None:
        source_drop = store_drop(wv.XML_SOURCE)
        section = parse_dictionary_section_any(
            Cursor(v3_section((0x04, 2, source_drop.drop_id)))
        )
        store = SlabStore(slabs=[parse_slab(make_slab([source_drop]))])
        with pytest.raises(UnsupportedFeatureError, match="neither ZSTD"):
            store.install_dictionaries(section)

    def test_source_decode_failure_is_corrupt(self) -> None:
        # Source drop uses an unimplemented codec: resolving the prefix
        # fails closed as a corrupt decode failure.
        source_plain = b"source plaintext"
        source_drop = DropSpec(
            drop_id=blake3(source_plain).digest(),
            plaintext_len=len(source_plain),
            raw=b"opaque",
            codec=0x36,  # precomp-deflate: not decoded by this reader
        )
        consumer_drop = warm_drop(b"consumer", CODEC_XZ, wv.XZ_WARM, 2)
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_XZ, 2, source_drop.drop_id)))
        )
        store = SlabStore(slabs=[parse_slab(make_slab([source_drop, consumer_drop]))])
        store.install_dictionaries(section)
        with pytest.raises(CorruptError, match="decode failed"):
            store.plaintext_for(consumer_drop.drop_id)

    def test_self_referential_prefix_chain_is_depth_bounded(self) -> None:
        assert MAX_PREFIX_CHAIN == 64
        plain = b"self"
        drop = DropSpec(
            drop_id=blake3(plain).digest(),
            plaintext_len=len(plain),
            raw=b"x",
            codec=CODEC_XML_XFORM,
            dict_id=2,
        )
        section = parse_dictionary_section_any(
            Cursor(v3_section((CODEC_XML_XFORM, 2, drop.drop_id)))
        )
        store = SlabStore(slabs=[parse_slab(make_slab([drop]))])
        store.install_dictionaries(section)
        with pytest.raises(CorruptError, match="exceeds depth 64"):
            store.plaintext_for(drop.drop_id)
        assert store._prefix_depth == 0

    def test_source_itself_warm_uses_recursive_decode(self) -> None:
        # A chain with a broken link fails closed and names the source.
        drop_a = store_drop(wv.CHAIN_A)
        drop_b = warm_drop(wv.CHAIN_B, CODEC_XZ, wv.CHAIN_WARM_AB, 7)
        drop_c = warm_drop(wv.CHAIN_C, CODEC_XZ, wv.CHAIN_WARM_BC, 8)
        # Entry for class 7 names a missing source: decoding drop C
        # resolves drop B, whose own prefix lookup fails.
        section = parse_dictionary_section_any(
            Cursor(
                v3_section(
                    (CODEC_XZ, 7, blake3(b"missing").digest()),
                    (CODEC_XZ, 8, drop_b.drop_id),
                )
            )
        )
        store = SlabStore(slabs=[parse_slab(make_slab([drop_a, drop_b, drop_c]))])
        store.install_dictionaries(section)
        with pytest.raises(CorruptError, match="decode failed"):
            store.plaintext_for(drop_c.drop_id)
        assert store._prefix_depth == 0


# --------------------------------------------------------------------------
# 4. Rust limni cross-checks.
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


def _xml_corpus(files: int, size: int) -> dict[str, bytes]:
    tags = ["ATOM", "NAME", "SYMBOL", "WEIGHT", "NUMBER", "STATE", "POINT", "DENSITY"]
    corpus: dict[str, bytes] = {}
    for f in range(files):
        data = bytearray(b'<?xml version="1.0"?>\n<PERIODIC_TABLE>\n')
        i = 0
        while len(data) < size:
            tag = tags[(f + i) % len(tags)]
            value = (f * 97 + i * 13) % 10_000
            data += (
                f"  <ATOM><{tag}>Element_{i % 50}</{tag}>"
                f'<UNITS UNITS="Kelvin">{value}</UNITS>'
                f"<NOTE>the quick brown fox jumps over the lazy dog {value}</NOTE>"
                f"</ATOM>\n"
            ).encode()
            i += 1
        corpus[f"table-{f:03}.xml"] = bytes(data[:size])
    return corpus


def _weights_corpus(files: int, size: int) -> dict[str, bytes]:
    corpus: dict[str, bytes] = {}
    for f in range(files):
        corpus[f"layer-{f:02}.bin"] = wv.weights(f, size)
    return corpus


@pytest.fixture(scope="module")
def max_ratio_image(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, bytes]]:
    limni = _limni_binary()
    assert limni is not None
    base = tmp_path_factory.mktemp("limnifs-max-ratio")
    src = base / "src"
    src.mkdir()
    corpus = {**_xml_corpus(16, 48 * 1024), **_weights_corpus(4, 300 * 1024)}
    for name, data in corpus.items():
        (src / name).write_bytes(data)
    image_dir = base / "image"
    image_dir.mkdir()
    image = image_dir / "image.lim"
    proc = subprocess.run(
        [limni, "limn", "--profile", "max-ratio", str(src), str(image)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not image.exists():
        pytest.skip(f"limni does not support --profile max-ratio:\n{proc.stderr}")
    return image_dir, corpus


@requires_limni
class TestRustMaxRatioImage:
    def test_every_drop_decodes_byte_exact(
        self, max_ratio_image: tuple[Path, dict[str, bytes]]
    ) -> None:
        image_dir, corpus = max_ratio_image
        manifest = parse_manifest((image_dir / "image.lim").read_bytes())
        store = SlabStore.load(image_dir, manifest.walk.slab_index)
        if manifest.dictionary_section is not None:
            store.install_dictionaries(manifest.dictionary_section)
        codecs: set[int] = set()
        all_plain = bytearray()
        for slab in store.slabs:
            for record in slab.drop_records:
                codecs.add(record.representation.codec)
                decoded = store.plaintext_for(record.drop_id.raw)
                assert decoded is not None
                assert len(decoded) == record.plaintext_len
                assert blake3(decoded).digest() == record.drop_id.raw
                all_plain += decoded
        for name, data in corpus.items():
            assert data in all_plain, f"{name} bytes not recovered from the decoded drops"
        if not codecs & {CODEC_TEXT_XFORM, CODEC_SHUFFLE_XZ, CODEC_XML_XFORM}:
            pytest.skip(f"limni writer emitted no profile transform codec: {codecs}")

    def test_warm_start_image_from_env(self) -> None:
        path = os.environ.get("LIMNI_V3_IMAGE")
        if not path:
            pytest.skip("set LIMNI_V3_IMAGE to a warm-start max-ratio image dir")
        image_dir = Path(path)
        manifest = parse_manifest((image_dir / "image.lim").read_bytes())
        section = manifest.dictionary_section
        assert section is not None and section.version == 3
        assert section.has_prefix_sources
        store = SlabStore.load(image_dir, manifest.walk.slab_index)
        store.install_dictionaries(section)
        decoded_count = 0
        for slab in store.slabs:
            for record in slab.drop_records:
                decoded = store.plaintext_for(record.drop_id.raw)
                assert decoded is not None
                assert blake3(decoded).digest() == record.drop_id.raw
                decoded_count += 1
        assert decoded_count > 0
