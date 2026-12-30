"""LimniFS Python reference reader.

Independent Python implementation of the LimniFS wire format, written
from the specification only. Never reads the Rust implementation; serves
as the spec-sufficiency oracle.

Public API:

- :class:`ManifestRoot`, :class:`DropId`, :class:`SlabId` -- identity types.
- :class:`ManifestHeader`, :class:`FeatureFlags`, :class:`MetadataReference`,
  :class:`SlabIndex`, :class:`History`, :class:`DictionarySection` --
  parsed section types.
- :func:`parse_manifest` -- one-shot entry point that walks every required
  section, locates the optional dictionary section and computes the
  :class:`ManifestRoot`.
- :func:`dictionary_section_from_manifest` -- trailer probe for the
  dictionary section (version 1, 2 or 3).
- :func:`resolve_dictionaries` / :func:`resolve_dictionary_section` /
  :class:`SlabStore` -- version-2 dictionary resolution through the
  slab store with the ``BLAKE3(plaintext) == drop_id`` commitment
  check, and version-3 warm-start prefix sources: the source drop is
  decoded, hash-verified and turned into the codec's canonical prefix
  view (:func:`derive_prefix`) lazily with a bounded chain depth.
- :func:`compute_merkle_root` -- the image-identity primitive.
- :class:`ManifestBuilder` -- encoder for declarative specs (used by the
  test harness; not needed for read-only consumers).

Architecture mirrors the spec's section structure: one module per
section. The :class:`Cursor` centralises bounds checking so every
parser focuses on its own structural invariants.

Install extras: the base install is ``blake3`` + ``lz4`` only. ZSTD
decoding (including dictionary-aided ZSTD drops) needs the optional
``zstd`` extra (``pip install limnifs[zstd]``); Brotli decoding needs
the optional ``brotli`` extra (``pip install limnifs[brotli]``); the
``all`` extra pulls both. ``xz`` (0x03) and the profile transforms
``text-xform`` (0x32), ``shuffle+xz`` (0x33) and ``xml-xform`` (0x34)
decode on Python's stdlib ``lzma`` module (no third-party package),
including warm-start LZMA preset-dictionary streams from dictionary
section version 3.
"""

from __future__ import annotations

from limnifs.builder import (
    DictionaryRefSpec,
    DictionarySectionEntrySpec,
    DictionarySectionSpec,
    InlineDictionarySpec,
    ManifestArtifact,
    ManifestBuilder,
    ManifestSpec,
    PrefixSourceSpec,
    ProfileDescriptorSpec,
)
from limnifs.codec import (
    BROTLI_EXTRA_HINT,
    CODEC_BROTLI,
    CODEC_LZ4,
    CODEC_ML_XFORM,
    CODEC_PRECOMP_DEFLATE,
    CODEC_PRECOMP_JPEG,
    CODEC_SHUFFLE_XZ,
    CODEC_STORE,
    CODEC_TEXT_XFORM,
    CODEC_XML_XFORM,
    CODEC_XZ,
    CODEC_ZSTD,
    PREFIX_CAPABLE_CODECS,
    XZ_EXTRA_HINT,
    ZSTD_EXTRA_HINT,
    brotli_available,
    compress,
    compress_lz4_with_size,
    decompress,
    decompress_brotli,
    decompress_with_prefix,
    decompress_zstd,
    derive_prefix,
    supports_prefix,
    xz_available,
    zstd_available,
)
from limnifs.cursor import Cursor
from limnifs.dictionary_section import (
    DICTIONARY_SECTION_VERSION,
    DICTIONARY_SECTION_VERSION_2,
    DICTIONARY_SECTION_VERSION_3,
    MAX_DICT_SIZE,
    DictionaryEntry,
    DictionaryRef,
    DictionarySection,
    InlineDictionary,
    PrefixSource,
    ResolvedDictionary,
    ResolvedDictionarySection,
    parse_dictionary_section,
    parse_dictionary_section_any,
    resolve_dictionaries,
    resolve_dictionary_section,
)
from limnifs.directory_node import (
    DIRECTORY_NODE_VERSION,
    DirectoryNode,
    DirEntry,
    EntryType,
    parse_directory_node,
)
from limnifs.drop_record import (
    DROP_FLAG_SEEKABLE,
    DROP_RECORD_LEN,
    NO_DICT,
    DropRecord,
    parse_drop_record,
)
from limnifs.error import ParseError
from limnifs.feature_flags import FeatureFlag, FeatureFlags, parse_feature_flags_section
from limnifs.format_types import DropId, ManifestRoot, Representation, SlabId, Tier
from limnifs.header import ManifestHeader, parse_manifest_header
from limnifs.history import History, HistoryEntry, HistoryOp, parse_history_section
from limnifs.inode import (
    DEFAULT_INLINE_DATA_MAX_BYTES,
    INODE_FIXED_PREFIX_LEN,
    INODE_FLAG_ATIME,
    INODE_FLAG_INLINE_DATA,
    INODE_FLAG_RESERVED_MASK,
    ContentHandle,
    ContentHandleKind,
    Inode,
    SliceRef,
    XAttr,
    parse_inode,
)
from limnifs.manifest import (
    Manifest,
    ManifestWalk,
    dictionary_section_from_manifest,
    parse_manifest,
    section_hashes,
    walk_required_sections,
)
from limnifs.merkle import (
    MERKLE_DOMAIN_SEPARATOR,
    SectionHashes,
    compute_merkle_root,
    hash_empty_section,
    hash_section,
)
from limnifs.metadata import (
    MetadataBlob,
    dir_node_hash,
    parse_metadata_blob,
)
from limnifs.metadata_reference import (
    METADATA_REFERENCE_SECTION_VERSION,
    METADATA_REFERENCE_SECTION_VERSION_2,
    MetadataReference,
    parse_metadata_reference_section,
)
from limnifs.profile_descriptor import (
    ProfileDescriptor,
    parse_profile_descriptor,
)
from limnifs.slab_header import (
    DEFAULT_SLAB_MAX_BYTES,
    SLAB_FORMAT_VERSION,
    SLAB_HEADER_LEN,
    SlabHeader,
    parse_slab_header,
)
from limnifs.slab_index import SlabIndex, SlabIndexEntry, parse_slab_index_section
from limnifs.slab_reader import (
    MAX_PREFIX_CHAIN,
    PREFIX_CACHE_MAX_BYTES,
    SlabStore,
    SlabView,
    local_sidecar_name,
    parse_slab,
)

__all__ = [
    "BROTLI_EXTRA_HINT",
    "CODEC_BROTLI",
    "CODEC_LZ4",
    "CODEC_ML_XFORM",
    "CODEC_PRECOMP_DEFLATE",
    "CODEC_PRECOMP_JPEG",
    "CODEC_SHUFFLE_XZ",
    "CODEC_STORE",
    "CODEC_TEXT_XFORM",
    "CODEC_XML_XFORM",
    "CODEC_XZ",
    "CODEC_ZSTD",
    "DEFAULT_INLINE_DATA_MAX_BYTES",
    "DEFAULT_SLAB_MAX_BYTES",
    "DICTIONARY_SECTION_VERSION",
    "DICTIONARY_SECTION_VERSION_2",
    "DICTIONARY_SECTION_VERSION_3",
    "DIRECTORY_NODE_VERSION",
    "DROP_FLAG_SEEKABLE",
    "DROP_RECORD_LEN",
    "INODE_FIXED_PREFIX_LEN",
    "INODE_FLAG_ATIME",
    "INODE_FLAG_INLINE_DATA",
    "INODE_FLAG_RESERVED_MASK",
    "MAX_DICT_SIZE",
    "MAX_PREFIX_CHAIN",
    "MERKLE_DOMAIN_SEPARATOR",
    "METADATA_REFERENCE_SECTION_VERSION",
    "METADATA_REFERENCE_SECTION_VERSION_2",
    "NO_DICT",
    "PREFIX_CACHE_MAX_BYTES",
    "PREFIX_CAPABLE_CODECS",
    "SLAB_FORMAT_VERSION",
    "SLAB_HEADER_LEN",
    "XZ_EXTRA_HINT",
    "ZSTD_EXTRA_HINT",
    "ContentHandle",
    "ContentHandleKind",
    "Cursor",
    "DictionaryEntry",
    "DictionaryRef",
    "DictionaryRefSpec",
    "DictionarySection",
    "DictionarySectionEntrySpec",
    "DictionarySectionSpec",
    "DirEntry",
    "DirectoryNode",
    "DropId",
    "DropRecord",
    "EntryType",
    "FeatureFlag",
    "FeatureFlags",
    "History",
    "HistoryEntry",
    "HistoryOp",
    "InlineDictionary",
    "InlineDictionarySpec",
    "Inode",
    "Manifest",
    "ManifestArtifact",
    "ManifestBuilder",
    "ManifestHeader",
    "ManifestRoot",
    "ManifestSpec",
    "ManifestWalk",
    "MetadataBlob",
    "MetadataReference",
    "ParseError",
    "PrefixSource",
    "PrefixSourceSpec",
    "ProfileDescriptor",
    "ProfileDescriptorSpec",
    "Representation",
    "ResolvedDictionary",
    "ResolvedDictionarySection",
    "SectionHashes",
    "SlabHeader",
    "SlabId",
    "SlabIndex",
    "SlabIndexEntry",
    "SlabStore",
    "SlabView",
    "SliceRef",
    "Tier",
    "XAttr",
    "brotli_available",
    "compress",
    "compress_lz4_with_size",
    "compute_merkle_root",
    "decompress",
    "decompress_brotli",
    "decompress_with_prefix",
    "decompress_zstd",
    "derive_prefix",
    "dictionary_section_from_manifest",
    "dir_node_hash",
    "hash_empty_section",
    "hash_section",
    "local_sidecar_name",
    "parse_dictionary_section",
    "parse_dictionary_section_any",
    "parse_directory_node",
    "parse_drop_record",
    "parse_feature_flags_section",
    "parse_history_section",
    "parse_inode",
    "parse_manifest",
    "parse_manifest_header",
    "parse_metadata_blob",
    "parse_metadata_reference_section",
    "parse_profile_descriptor",
    "parse_slab",
    "parse_slab_header",
    "parse_slab_index_section",
    "resolve_dictionaries",
    "resolve_dictionary_section",
    "section_hashes",
    "supports_prefix",
    "walk_required_sections",
    "xz_available",
    "zstd_available",
]
