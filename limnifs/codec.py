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
"""

from __future__ import annotations

import lz4.block

from limnifs.error import CorruptError, UnsupportedFeatureError

# Codec id 0x00: store (no compression).
CODEC_STORE = 0x00
# Codec id 0x01: LZ4 block format.
CODEC_LZ4 = 0x01
# Codec id 0x02: ZSTD (optional extra ``zstd``).
CODEC_ZSTD = 0x02

#: Message fragment naming the extra that unlocks ZSTD.
ZSTD_EXTRA_HINT = "install the 'zstd' extra (pip install limnifs[zstd])"

try:  # pragma: no cover - exercised implicitly by the extra's presence
    import zstandard as _zstandard
except ImportError:  # the default install stays blake3 + lz4 only
    _zstandard = None


class CodecError(Exception):
    """Base for codec dispatch errors."""


def zstd_available() -> bool:
    """True when the optional ``zstandard`` backend is importable."""
    return _zstandard is not None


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
) -> bytes:
    """Decompress ``compressed`` using the codec identified by ``codec_id``.

    The ``expected_len`` is the plaintext_len from the drop record; the
    decompressed output MUST match it exactly. ``dictionary`` is the
    raw dictionary bytes for a dict-aided drop (spec §5.13); only ZSTD
    takes one — a dictionary handed to store or LZ4 is ``Corrupt``.
    """
    if codec_id == CODEC_STORE:
        if dictionary is not None:
            raise CorruptError("store codec drop must not reference a dictionary")
        actual = len(compressed)
        if actual != expected_len:
            raise CorruptError(
                f"store codec: compressed length {actual} does not match plaintext_len {expected_len}"
            )
        return compressed
    if codec_id == CODEC_LZ4:
        if dictionary is not None:
            raise CorruptError("lz4 codec drop must not reference a dictionary")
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
        return decompress_zstd(compressed, expected_len, dictionary=dictionary)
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


def compress_lz4_with_size(plaintext: bytes) -> bytes:
    """Compress with LZ4, prepending the original size as a 4-byte LE
    header."""
    return compress(CODEC_LZ4, plaintext)


__all__ = [
    "CODEC_LZ4",
    "CODEC_STORE",
    "CODEC_ZSTD",
    "ZSTD_EXTRA_HINT",
    "CodecError",
    "compress",
    "compress_lz4_with_size",
    "decompress",
    "decompress_zstd",
    "zstd_available",
]
