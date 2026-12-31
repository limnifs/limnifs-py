"""Codec registry — dispatches compression/decompression by codec id.

Mirrors ``limnifs-core::codec``. Each drop record carries a
``representation`` triple (codec, aead, ec). This module centralises
the codec dispatch so the slab reader and the deepening stage share a
single source of truth.

Supported codecs:

- ``0x00`` store: no compression; bytes are plaintext
- ``0x01`` lz4: LZ4 block format with size prefix
- ``0x02`` zstd: ZSTD frames — **optional**, backed by the
  ``zstandard`` package (``pip install limnifs[zstd]``). Without the
  extra every zstd path raises :class:`UnsupportedFeatureError`.
  Dictionary-aided frames (drop records with ``dict_id != NO_DICT``,
  spec §5.13) pass the dictionary bytes as the decoder's
  raw-content dictionary.
- ``0x03`` xz: LZMA2 in an XZ container, via Python's stdlib ``lzma``
  (no third-party package). Accepts a warm-start LZMA preset dictionary
  (dictionary section version 3, spec bit-level/59).
- ``0x04`` brotli: Brotli frames — **optional**, backed by the
  ``brotli`` package (``pip install limnifs[brotli]``).
- ``0x32`` text-xform, ``0x33`` shuffle+xz, ``0x34`` xml-xform: the
  profile transforms ahead of an XZ stream (spec bit-level/57, 58), all
  decoded through the stdlib ``lzma`` module; they accept the canonical
  warm-start prefix view too.
- ``0x35`` ml-xform, ``0x36`` precomp-deflate, ``0x37`` precomp-jpeg:
  container-aware profile transforms (spec bit-level/60, 61, 62), all
  decoded through Python's standard library (stdlib ``lzma`` for the
  inner XZ stream; ``zlib``-compatible DEFLATE token prediction and
  JPEG entropy re-encoding in pure Python).

Warm-start prefix codecs (``supports_prefix``) take their preset
dictionary from :func:`derive_prefix` of the source drop's plaintext
(``decompress(..., prefix_view=...)``).
"""

from __future__ import annotations

import lz4.block

from limnifs.error import CorruptError, UnsupportedFeatureError
from limnifs.ml_xform import decode_ml_xform
from limnifs.precomp_deflate import decode_precomp_deflate
from limnifs.precomp_jpeg import decode_precomp_jpeg
from limnifs.transforms import (
    decode_shuffle_xz,
    decode_text_xform,
    decode_xml_xform,
    shuffle_prefix_view,
    text_xform_prefix_view,
    xml_xform_prefix_view,
)
from limnifs.xz import XZ_EXTRA_HINT, xz_available, xz_decompress

# Codec id 0x00: store (no compression).
CODEC_STORE = 0x00
# Codec id 0x01: LZ4 block format.
CODEC_LZ4 = 0x01
# Codec id 0x02: ZSTD (optional extra ``zstd``).
CODEC_ZSTD = 0x02
# Codec id 0x03: xz / LZMA2 (stdlib lzma).
CODEC_XZ = 0x03
# Codec id 0x04: Brotli (optional extra ``brotli``).
CODEC_BROTLI = 0x04
# Codec id 0x32: text-xform (TXF1 container over xz).
CODEC_TEXT_XFORM = 0x32
# Codec id 0x33: shuffle+xz (ByteShuffle ahead of xz).
CODEC_SHUFFLE_XZ = 0x33
# Codec id 0x34: xml-xform (XMF1 container over xz).
CODEC_XML_XFORM = 0x34
# Codec id 0x35: ml-xform (MLF1 container over xz).
CODEC_ML_XFORM = 0x35
# Codec id 0x36: precomp-deflate (PCD1/PCD2 containers over xz).
CODEC_PRECOMP_DEFLATE = 0x36
# Codec id 0x37: precomp-jpeg (PCJ1/PCJ2/PCJ3 containers).
CODEC_PRECOMP_JPEG = 0x37

#: Codecs whose inner XZ stream accepts a warm-start preset dictionary.
PREFIX_CAPABLE_CODECS = frozenset(
    {CODEC_XZ, CODEC_TEXT_XFORM, CODEC_SHUFFLE_XZ, CODEC_XML_XFORM}
)

#: Registered profile codecs this reader names but does not decode.
#: Empty since 0x35-0x37 gained decoders; kept for API compatibility.
UNIMPLEMENTED_CODEC_NAMES: dict[int, str] = {}

#: Message fragment naming the extra that unlocks ZSTD.
ZSTD_EXTRA_HINT = "install the 'zstd' extra (pip install limnifs[zstd])"
#: Message fragment naming the extra that unlocks Brotli.
BROTLI_EXTRA_HINT = "install the 'brotli' extra (pip install limnifs[brotli])"

try:  # pragma: no cover - exercised implicitly by the extra's presence
    import zstandard as _zstandard
except ImportError:  # the default install stays blake3 + lz4 only
    _zstandard = None

try:  # pragma: no cover - exercised implicitly by the extra's presence
    import brotli as _brotli
except ImportError:  # the default install stays blake3 + lz4 only
    _brotli = None


class CodecError(Exception):
    """Base for codec dispatch errors."""


def zstd_available() -> bool:
    """True when the optional ``zstandard`` backend is importable."""
    return _zstandard is not None


def brotli_available() -> bool:
    """True when the optional ``brotli`` backend is importable."""
    return _brotli is not None


def supports_prefix(codec_id: int) -> bool:
    """True for codecs whose inner XZ stream accepts a preset dictionary."""
    return codec_id in PREFIX_CAPABLE_CODECS


def derive_prefix(codec_id: int, source_plaintext: bytes) -> bytes | None:
    """The canonical warm-start prefix view of a source drop's plaintext.

    Spec bit-level/59: the bytes the codec's inner XZ stream reads —
    the plaintext itself for ``xz``, the word payload for
    ``text-xform`` / ``xml-xform``, the shuffled stream for
    ``shuffle+xz``. Returns ``None`` for codecs without an xz layer.
    Deterministic, so writer and reader derive identical preset
    dictionaries from the same source drop.
    """
    if codec_id == CODEC_XZ:
        return source_plaintext
    if codec_id == CODEC_TEXT_XFORM:
        return text_xform_prefix_view(source_plaintext)
    if codec_id == CODEC_SHUFFLE_XZ:
        return shuffle_prefix_view(source_plaintext)
    if codec_id == CODEC_XML_XFORM:
        return xml_xform_prefix_view(source_plaintext)
    return None


def compress(codec_id: int, plaintext: bytes) -> bytes:
    """Compress ``plaintext`` using the codec identified by ``codec_id``.

    For ``CODEC_STORE`` the input is returned unchanged. For
    ``CODEC_LZ4`` the input is compressed with the LZ4 block format
    using size-prepend mode (the 4-byte LE original length prefix
    that the Rust ``lz4_flex::compress_prepend_size`` produces).
    """
    if codec_id == CODEC_STORE:
        return plaintext
    if codec_id == CODEC_LZ4:
        block = lz4.block.compress(plaintext, store_size=False)
        return len(plaintext).to_bytes(4, "little") + block
    raise UnsupportedFeatureError(f"compress codec 0x{codec_id:02X}")


def decompress(
    codec_id: int,
    compressed: bytes,
    expected_len: int,
    dictionary: bytes | None = None,
    prefix_view: bytes | None = None,
) -> bytes:
    """Decompress ``compressed`` using the codec identified by ``codec_id``.

    The ``expected_len`` is the plaintext_len from the drop record; the
    decompressed output MUST match it exactly.

    ``dictionary`` is the raw dictionary entry bytes for a dict-aided
    drop (spec §5.13): ZSTD takes a trained raw-content dictionary;
    a prefix-capable codec takes the *source drop's plaintext* and
    derives the canonical prefix view from it.

    ``prefix_view`` is an already-derived canonical prefix view for a
    prefix-capable codec (dictionary section version 3) — used as-is,
    never derived a second time. It is mutually exclusive with
    ``dictionary``.
    """
    if codec_id == CODEC_STORE:
        if dictionary is not None:
            raise CorruptError("store codec drop must not reference a dictionary")
        if prefix_view is not None:
            raise CorruptError("store codec drop must not take a prefix view")
        actual = len(compressed)
        if actual != expected_len:
            raise CorruptError(
                f"store codec: compressed length {actual} does not match plaintext_len {expected_len}"
            )
        return compressed
    if codec_id == CODEC_LZ4:
        if dictionary is not None:
            raise CorruptError("lz4 codec drop must not reference a dictionary")
        if prefix_view is not None:
            raise CorruptError("lz4 codec drop must not take a prefix view")
        if len(compressed) < 4:
            raise CorruptError("lz4: compressed data too short for size prefix")
        # The Rust writer (lz4_flex::compress_prepend_size) prepends a
        # 4-byte LE original-length header. Python's lz4.block doesn't
        # auto-read this prefix via uncompressed_size=0, so we skip it
        # manually and pass the explicit expected size.
        try:
            result = lz4.block.decompress(compressed[4:], uncompressed_size=expected_len)
        except Exception as e:
            raise CorruptError(f"lz4 decompress failed: {e}") from e
        if len(result) != expected_len:
            raise CorruptError(
                f"lz4 decompress: result length {len(result)} does not match "
                f"plaintext_len {expected_len}"
            )
        return result
    if codec_id == CODEC_ZSTD:
        if prefix_view is not None:
            raise CorruptError("zstd codec drop must not take a prefix view")
        return decompress_zstd(compressed, expected_len, dictionary=dictionary)
    if codec_id == CODEC_BROTLI:
        if dictionary is not None:
            raise CorruptError("brotli codec drop must not reference a dictionary")
        if prefix_view is not None:
            raise CorruptError("brotli codec drop must not take a prefix view")
        return decompress_brotli(compressed, expected_len)
    if supports_prefix(codec_id):
        if dictionary is not None and prefix_view is not None:
            raise CorruptError(
                "drop provides both a dictionary entry and a derived prefix view"
            )
        if prefix_view is None and dictionary is not None:
            prefix_view = derive_prefix(codec_id, dictionary)
        if codec_id == CODEC_XZ:
            return xz_decompress(compressed, expected_len, prefix=prefix_view)
        if codec_id == CODEC_TEXT_XFORM:
            return decode_text_xform(compressed, expected_len, prefix_view=prefix_view)
        if codec_id == CODEC_SHUFFLE_XZ:
            return decode_shuffle_xz(compressed, expected_len, prefix_view=prefix_view)
        return decode_xml_xform(compressed, expected_len, prefix_view=prefix_view)
    if codec_id == CODEC_ML_XFORM:
        if dictionary is not None:
            raise CorruptError("ml-xform codec drop must not reference a dictionary")
        if prefix_view is not None:
            raise CorruptError("ml-xform codec drop must not take a prefix view")
        return decode_ml_xform(compressed, expected_len)
    if codec_id == CODEC_PRECOMP_DEFLATE:
        if dictionary is not None:
            raise CorruptError(
                "precomp-deflate codec drop must not reference a dictionary"
            )
        if prefix_view is not None:
            raise CorruptError(
                "precomp-deflate codec drop must not take a prefix view"
            )
        return decode_precomp_deflate(compressed, expected_len)
    if codec_id == CODEC_PRECOMP_JPEG:
        if dictionary is not None:
            raise CorruptError(
                "precomp-jpeg codec drop must not reference a dictionary"
            )
        if prefix_view is not None:
            raise CorruptError(
                "precomp-jpeg codec drop must not take a prefix view"
            )
        return decode_precomp_jpeg(compressed, expected_len)
    if codec_id in UNIMPLEMENTED_CODEC_NAMES:
        raise UnsupportedFeatureError(
            f"decompress codec 0x{codec_id:02X} "
            f"({UNIMPLEMENTED_CODEC_NAMES[codec_id]}) has no decoder in the "
            "Python reference reader"
        )
    raise UnsupportedFeatureError(f"decompress codec 0x{codec_id:02X}")


def decompress_zstd(
    compressed: bytes,
    expected_len: int,
    dictionary: bytes | None = None,
) -> bytes:
    """Decode one ZSTD frame, optionally against a raw-content dictionary.

    Raises :class:`UnsupportedFeatureError` when the ``zstd`` extra is
    not installed, and :class:`CorruptError` on a truncated frame,
    trailing bytes after the frame, or a length mismatch.
    """
    if _zstandard is None:
        raise UnsupportedFeatureError(f"zstd codec ({ZSTD_EXTRA_HINT})")
    dict_data = None
    if dictionary is not None:
        if not dictionary:
            raise CorruptError("zstd: empty dictionary")
        # The writer treats trained dictionaries as raw content
        # (``ZstdDictionary::from_raw``): a plain LZ77 prefix, not the
        # serialised ``ZstdDictionary`` container.
        dict_data = _zstandard.ZstdCompressionDict(
            dictionary, dict_type=_zstandard.DICT_TYPE_RAWCONTENT
        )
    decompressor = _zstandard.ZstdDecompressor(dict_data=dict_data)
    obj = decompressor.decompressobj()
    try:
        result = obj.decompress(compressed)
    except Exception as e:
        raise CorruptError(f"zstd decompress failed: {e}") from e
    if not obj.eof:
        raise CorruptError("zstd: frame truncated (end of frame not reached)")
    if obj.unused_data:
        raise CorruptError(
            f"zstd: {len(obj.unused_data)} trailing bytes after frame"
        )
    if len(result) != expected_len:
        raise CorruptError(
            f"zstd decompress: result length {len(result)} does not match "
            f"plaintext_len {expected_len}"
        )
    return result


def decompress_brotli(compressed: bytes, expected_len: int) -> bytes:
    """Decode one Brotli stream (codec ``0x04``).

    Raises :class:`UnsupportedFeatureError` when the ``brotli`` extra is
    not installed, and :class:`CorruptError` on a malformed or truncated
    stream, trailing bytes, or a length mismatch.
    """
    if _brotli is None:
        raise UnsupportedFeatureError(f"brotli codec ({BROTLI_EXTRA_HINT})")
    if not compressed:
        raise CorruptError("brotli: empty input")
    decompressor = _brotli.Decompressor()
    try:
        result = decompressor.process(compressed)
    except Exception as e:
        raise CorruptError(f"brotli decompress failed: {e}") from e
    if not decompressor.is_finished():
        raise CorruptError("brotli: stream truncated (end of stream not reached)")
    if len(result) != expected_len:
        raise CorruptError(
            f"brotli decompress: result length {len(result)} does not match "
            f"plaintext_len {expected_len}"
        )
    return result


def decompress_with_prefix(
    codec_id: int,
    compressed: bytes,
    expected_len: int,
    source_plaintext: bytes,
) -> bytes:
    """Decode a prefix-capable drop from ``source_plaintext``.

    Derives the codec's canonical prefix view from the source drop's
    plaintext (spec bit-level/59) and decodes with it as the LZMA
    preset dictionary.
    """
    view = derive_prefix(codec_id, source_plaintext)
    if view is None:
        raise UnsupportedFeatureError(
            f"codec 0x{codec_id:02X} has no warm-start prefix (xz layer)"
        )
    return decompress(codec_id, compressed, expected_len, prefix_view=view)


def compress_lz4_with_size(plaintext: bytes) -> bytes:
    """Compress with LZ4, prepending the original size as a 4-byte LE
    header."""
    return compress(CODEC_LZ4, plaintext)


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
    "PREFIX_CAPABLE_CODECS",
    "UNIMPLEMENTED_CODEC_NAMES",
    "XZ_EXTRA_HINT",
    "ZSTD_EXTRA_HINT",
    "CodecError",
    "brotli_available",
    "compress",
    "compress_lz4_with_size",
    "decompress",
    "decompress_brotli",
    "decompress_with_prefix",
    "decompress_zstd",
    "derive_prefix",
    "supports_prefix",
    "xz_available",
    "zstd_available",
]
