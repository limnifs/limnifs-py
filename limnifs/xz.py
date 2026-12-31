"""XZ container decode, with LZMA2 preset-dictionary warm start.

Implements codec ``0x03`` (xz) per spec bit-level/59 and the XZ file
format for the block layouts the LimniFS writer emits.

Cold streams (no preset dictionary) decode through Python's stdlib
``lzma`` module directly. A warm-started stream (dictionary section
version 3, ``prefix_view`` supplied) carries an LZMA2 chunk whose first
chunk resets the LZMA state and properties but *keeps* the preset
dictionary history; a cold decoder rejects that chunk. The stdlib
``lzma`` API has no way to hand a decoder a preset dictionary, so the
warm path parses the XZ container, splices the kept prefix tail into
the block's LZMA2 stream as ordinary uncompressed chunks (``0x01``
dictionary reset followed by ``0x02`` chunks — the bytes enter the
dictionary history exactly as the preset dictionary would), and hands
that synthetic raw LZMA2 stream to ``lzma.LZMADecompressor`` with
``FORMAT_RAW``. The original warm chunks then decode unchanged, and the
prefix tail is stripped from the front of the decoded output.

Only the last ``min(len(prefix_view), dict_size)`` bytes of the prefix
view are used (liblzma ``lzma_options_lzma.preset_dict`` semantics),
where ``dict_size`` comes from the block header's LZMA2 property byte.
The container's block CRC32 check is verified on the warm path.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

from limnifs.error import CorruptError, UnsupportedFeatureError

try:  # pragma: no cover - lzma is in the standard library on CPython
    import lzma as _lzma
except ImportError:  # pragma: no cover - Python built without liblzma
    _lzma = None

_XZ_MAGIC = b"\xfd7zXZ\x00"
_FOOTER_MAGIC = b"YZ"
_STREAM_HEADER_LEN = 12
_STREAM_FOOTER_LEN = 12
_FILTER_LZMA2 = 0x21
_MAX_RAW_CHUNK = 65536
_MIN_LZMA2_DICT_SIZE = 4096

#: XZ check type -> check size in bytes (reserved types are rejected).
_CHECK_SIZES = {0x00: 0, 0x01: 4, 0x04: 8, 0x0A: 32}

#: Message fragment naming the missing backend (stdlib lzma is bundled).
XZ_EXTRA_HINT = "Python's stdlib lzma module is not available"


def xz_available() -> bool:
    """True when Python's stdlib ``lzma`` module is importable."""
    return _lzma is not None


@dataclass(frozen=True, slots=True)
class _Block:
    dict_size: int
    chunk_stream: bytes
    uncompressed_size: int | None
    check_type: int
    check_bytes: bytes


def xz_decompress(
    compressed: bytes,
    expected_len: int,
    prefix: bytes | None = None,
) -> bytes:
    """Decode an XZ stream to exactly ``expected_len`` bytes.

    ``prefix`` is the preset dictionary (the canonical prefix view for
    a dictionary-section version-3 warm-start drop). An absent or empty
    prefix decodes a cold stream through the stdlib decoder.
    """
    if _lzma is None:
        raise UnsupportedFeatureError(f"xz codec ({XZ_EXTRA_HINT})")
    if prefix:
        result = _decompress_warm(compressed, prefix)
    else:
        result = _decompress_cold(compressed)
    if len(result) != expected_len:
        raise CorruptError(
            f"xz decompress: result length {len(result)} does not match "
            f"plaintext_len {expected_len}"
        )
    return result


def xz_decompress_bounded(compressed: bytes, expected_len: int) -> bytes:
    """Decode a cold XZ stream without decompressing past ``expected_len``.

    Same result as :func:`xz_decompress` with no prefix, but the stdlib
    decoder is capped at ``expected_len + 1`` output bytes so a crafted
    stream cannot expand past the container's declared payload length and
    exhaust memory before the length check fires.
    """
    if _lzma is None:
        raise UnsupportedFeatureError(f"xz codec ({XZ_EXTRA_HINT})")
    if not compressed:
        raise CorruptError("xz: empty input")
    out = bytearray()
    remaining = compressed
    while remaining:
        dec = _lzma.LZMADecompressor(format=_lzma.FORMAT_XZ)
        limit = expected_len - len(out) + 1
        if limit < 1:
            raise CorruptError(
                f"xz decompress: result length exceeds expected_len {expected_len}"
            )
        try:
            out += dec.decompress(remaining, max_length=limit)
        except _lzma.LZMAError as e:
            raise CorruptError(f"xz decompress failed: {e}") from e
        if len(out) > expected_len:
            raise CorruptError(
                f"xz decompress: result length exceeds expected_len {expected_len}"
            )
        if not dec.eof:
            raise CorruptError("xz: stream truncated (end of stream not reached)")
        remaining = dec.unused_data
        if remaining:
            # Stream padding between/after streams: zero bytes, a
            # multiple of four (XZ spec).
            pad = 0
            while pad < len(remaining) and remaining[pad] == 0:
                pad += 1
            if pad:
                if pad % 4 != 0:
                    raise CorruptError("xz: stream padding is not a multiple of 4")
                remaining = remaining[pad:]
    if len(out) != expected_len:
        raise CorruptError(
            f"xz decompress: result length {len(out)} does not match "
            f"plaintext_len {expected_len}"
        )
    return bytes(out)


def _decompress_cold(compressed: bytes) -> bytes:
    """Decode a cold XZ stream (possibly concatenated streams)."""
    if not compressed:
        raise CorruptError("xz: empty input")
    out = bytearray()
    remaining = compressed
    while remaining:
        dec = _lzma.LZMADecompressor(format=_lzma.FORMAT_XZ)
        try:
            out += dec.decompress(remaining)
        except _lzma.LZMAError as e:
            raise CorruptError(f"xz decompress failed: {e}") from e
        if not dec.eof:
            raise CorruptError("xz: stream truncated (end of stream not reached)")
        remaining = dec.unused_data
        if remaining:
            # Stream padding between/after streams: zero bytes, a
            # multiple of four (XZ spec).
            pad = 0
            while pad < len(remaining) and remaining[pad] == 0:
                pad += 1
            if pad:
                if pad % 4 != 0:
                    raise CorruptError("xz: stream padding is not a multiple of 4")
                remaining = remaining[pad:]
    return bytes(out)


def _decompress_warm(compressed: bytes, prefix: bytes) -> bytes:
    """Decode an XZ stream whose blocks were warm-started from ``prefix``."""
    out = bytearray()
    pos = 0
    saw_stream = False
    while pos < len(compressed):
        if saw_stream:
            pad_start = pos
            while pos < len(compressed) and compressed[pos] == 0:
                pos += 1
            if pos == len(compressed):
                break
            if (pos - pad_start) % 4 != 0:
                raise CorruptError("xz: stream padding is not a multiple of 4")
        blocks, end = _parse_stream(compressed, pos)
        for block in blocks:
            block_out = _decode_warm_block(block, prefix)
            if block.uncompressed_size is not None and len(block_out) != block.uncompressed_size:
                raise CorruptError(
                    f"xz: block decoded {len(block_out)} bytes, header declares "
                    f"{block.uncompressed_size}"
                )
            if block.check_type == 0x01:
                actual = zlib.crc32(block_out) & 0xFFFFFFFF
                expected = int.from_bytes(block.check_bytes, "little")
                if actual != expected:
                    raise CorruptError(
                        f"xz: block CRC32 mismatch (computed 0x{actual:08X}, "
                        f"stored 0x{expected:08X})"
                    )
            out += block_out
        pos = end
        saw_stream = True
    if not saw_stream:
        raise CorruptError("xz: empty input")
    return bytes(out)


def _decode_warm_block(block: _Block, prefix: bytes) -> bytes:
    keep = prefix[-min(len(prefix), block.dict_size) :]
    raw = bytearray()
    first = True
    for off in range(0, len(keep), _MAX_RAW_CHUNK):
        piece = keep[off : off + _MAX_RAW_CHUNK]
        raw.append(0x01 if first else 0x02)
        raw += (len(piece) - 1).to_bytes(2, "big")
        raw += piece
        first = False
    raw += block.chunk_stream
    dec = _lzma.LZMADecompressor(
        format=_lzma.FORMAT_RAW,
        filters=[{"id": _lzma.FILTER_LZMA2, "dict_size": block.dict_size}],
    )
    try:
        decoded = dec.decompress(bytes(raw))
    except _lzma.LZMAError as e:
        raise CorruptError(f"xz decompress (prefixed) failed: {e}") from e
    if not dec.eof:
        raise CorruptError("xz: LZMA2 stream truncated (end of stream not reached)")
    if dec.unused_data:
        raise CorruptError(
            f"xz: {len(dec.unused_data)} trailing bytes after LZMA2 stream"
        )
    if len(decoded) < len(keep) or decoded[: len(keep)] != keep:
        raise CorruptError("xz: prefixed decode did not reproduce the preset dictionary tail")
    return decoded[len(keep) :]


def lzma2_dict_size_from_prop(prop: int) -> int:
    """Decode the LZMA2 dictionary-size property byte (XZ spec)."""
    if prop > 40:
        raise CorruptError(f"xz: invalid LZMA2 dictionary size property {prop}")
    if prop == 40:
        return 0xFFFFFFFF
    return (2 | (prop & 1)) << (prop // 2 + 11)


def _read_vli(data: bytes, pos: int, limit: int) -> tuple[int, int]:
    """Read an XZ variable-length integer (max 9 bytes, <= 2^63 - 1)."""
    value = 0
    shift = 0
    for i in range(9):
        if pos >= limit:
            raise CorruptError("xz: truncated variable-length integer")
        b = data[pos]
        pos += 1
        if i == 8 and b > 1:
            raise CorruptError("xz: variable-length integer overflows u64")
        value |= (b & 0x7F) << shift
        if not (b & 0x80):
            return value, pos
        shift += 7
    raise CorruptError("xz: variable-length integer exceeds 9 bytes")


def _parse_stream(data: bytes, stream_start: int) -> tuple[list[_Block], int]:
    """Parse one XZ stream at ``stream_start``: header, blocks, index, footer.

    Returns the parsed blocks and the offset just past the stream's
    footer.
    """
    end_limit = len(data)
    if stream_start + _STREAM_HEADER_LEN + _STREAM_FOOTER_LEN > end_limit:
        raise CorruptError("xz: stream too short")
    header = data[stream_start : stream_start + _STREAM_HEADER_LEN]
    if header[:6] != _XZ_MAGIC:
        raise CorruptError("xz: bad stream header magic")
    flags = header[6:8]
    if flags[0] != 0 or (flags[1] & 0xF0) != 0:
        raise CorruptError("xz: reserved stream header flag bits set")
    check_type = flags[1] & 0x0F
    if check_type not in _CHECK_SIZES:
        raise CorruptError(f"xz: unsupported check type 0x{check_type:02X}")
    if zlib.crc32(flags) & 0xFFFFFFFF != int.from_bytes(header[8:12], "little"):
        raise CorruptError("xz: stream header CRC32 mismatch")
    check_size = _CHECK_SIZES[check_type]

    blocks: list[_Block] = []
    records: list[tuple[int, int]] = []
    cursor = stream_start + _STREAM_HEADER_LEN
    while True:
        if cursor >= end_limit:
            raise CorruptError("xz: stream truncated before index")
        if data[cursor] == 0x00:
            index_start = cursor
            break
        block, after_block, record = _parse_block(data, cursor, end_limit, check_type, check_size)
        blocks.append(block)
        records.append(record)
        cursor = after_block

    index_end = _validate_index(data, index_start, end_limit, records)
    footer_start = index_end
    if footer_start + _STREAM_FOOTER_LEN > end_limit:
        raise CorruptError("xz: index overruns the stream")
    footer = data[footer_start : footer_start + _STREAM_FOOTER_LEN]
    if footer[10:12] != _FOOTER_MAGIC:
        raise CorruptError("xz: footer magic mismatch")
    if zlib.crc32(footer[4:10]) & 0xFFFFFFFF != int.from_bytes(footer[0:4], "little"):
        raise CorruptError("xz: footer CRC32 mismatch")
    backward_size = int.from_bytes(footer[4:8], "little")
    index_size = footer_start - index_start
    if (backward_size + 1) * 4 != index_size:
        raise CorruptError(
            f"xz: footer backward size {(backward_size + 1) * 4} does not match "
            f"index size {index_size}"
        )
    if footer[8:10] != flags:
        raise CorruptError("xz: footer stream flags differ from the header")
    return blocks, footer_start + _STREAM_FOOTER_LEN


def _parse_block(
    data: bytes,
    block_start: int,
    end_limit: int,
    check_type: int,
    check_size: int,
) -> tuple[_Block, int, tuple[int, int]]:
    """Parse one block: header, LZMA2 chunk stream, padding and check."""
    if block_start + 2 > end_limit:
        raise CorruptError("xz: block header truncated")
    header_size = (data[block_start] + 1) * 4
    if block_start + header_size > end_limit or header_size < 8:
        raise CorruptError("xz: invalid block header size")
    hdr = data[block_start : block_start + header_size]
    if zlib.crc32(hdr[:-4]) & 0xFFFFFFFF != int.from_bytes(hdr[-4:], "little"):
        raise CorruptError("xz: block header CRC32 mismatch")
    block_flags = hdr[1]
    if block_flags & 0x3C:
        raise CorruptError("xz: reserved block flag bits set")
    filter_count = (block_flags & 0x03) + 1
    if filter_count != 1:
        raise CorruptError(
            f"xz: filter chain of {filter_count} filters (only LZMA2 is supported)"
        )

    p = 2
    body_limit = header_size - 4
    declared_compressed: int | None = None
    declared_uncompressed: int | None = None
    if block_flags & 0x40:
        declared_compressed, p = _read_vli(hdr, p, body_limit)
    if block_flags & 0x80:
        declared_uncompressed, p = _read_vli(hdr, p, body_limit)
    filter_id, p = _read_vli(hdr, p, body_limit)
    props_size, p = _read_vli(hdr, p, body_limit)
    if filter_id != _FILTER_LZMA2 or props_size != 1 or p + 1 > body_limit:
        raise CorruptError("xz: block filter is not a single LZMA2 filter")
    dict_size = lzma2_dict_size_from_prop(hdr[p])
    p += 1
    while p < body_limit:
        if hdr[p] != 0:
            raise CorruptError("xz: non-zero padding in block header")
        p += 1

    data_start = block_start + header_size
    q = data_start
    total_uncompressed = 0
    while True:
        if q >= end_limit:
            raise CorruptError("xz: LZMA2 chunk header truncated")
        control = data[q]
        q += 1
        if control == 0x00:
            break
        if control <= 0x02:
            if q + 2 > end_limit:
                raise CorruptError("xz: uncompressed LZMA2 chunk header truncated")
            size = int.from_bytes(data[q : q + 2], "big") + 1
            q += 2
            if q + size > end_limit:
                raise CorruptError("xz: uncompressed LZMA2 chunk truncated")
            q += size
            total_uncompressed += size
        elif control < 0x80:
            raise CorruptError(f"xz: reserved LZMA2 control byte 0x{control:02X}")
        else:
            if q + 4 > end_limit:
                raise CorruptError("xz: LZMA2 chunk header truncated")
            u_size = (
                ((control & 0x1F) << 16) | int.from_bytes(data[q : q + 2], "big")
            ) + 1
            c_size = int.from_bytes(data[q + 2 : q + 4], "big") + 1
            q += 4
            reset_level = (control >> 5) & 0x03
            if reset_level >= 2:
                if q >= end_limit:
                    raise CorruptError("xz: LZMA2 properties byte truncated")
                props = data[q]
                q += 1
                lc = props % 9
                remainder = props // 9
                lp = remainder % 5
                pb = remainder // 5
                if lc > 8 or lp > 4 or pb > 4 or lc + lp > 4:
                    raise CorruptError(
                        f"xz: invalid LZMA2 properties lc={lc} lp={lp} pb={pb}"
                    )
            if q + c_size > end_limit:
                raise CorruptError("xz: LZMA2 compressed chunk truncated")
            q += c_size
            total_uncompressed += u_size
    chunk_stream = data[data_start:q]
    if declared_compressed is not None and declared_compressed != len(chunk_stream):
        raise CorruptError(
            f"xz: block compressed size {len(chunk_stream)} != declared "
            f"{declared_compressed}"
        )
    if declared_uncompressed is not None and declared_uncompressed != total_uncompressed:
        raise CorruptError(
            f"xz: block uncompressed size {total_uncompressed} != declared "
            f"{declared_uncompressed}"
        )

    pad_start = q
    while (q - block_start) % 4 != 0:
        if q >= end_limit or data[q] != 0:
            raise CorruptError("xz: non-zero or truncated block padding")
        q += 1
    padding_len = q - pad_start
    if q + check_size > end_limit:
        raise CorruptError("xz: block check field truncated")
    check_bytes = data[q : q + check_size]
    q += check_size
    unpadded = (q - block_start) - padding_len
    block = _Block(
        dict_size=dict_size,
        chunk_stream=chunk_stream,
        uncompressed_size=declared_uncompressed,
        check_type=check_type,
        check_bytes=check_bytes,
    )
    return block, q, (unpadded, total_uncompressed)


def _validate_index(
    data: bytes, index_start: int, end_limit: int, records: list[tuple[int, int]]
) -> int:
    """Validate the index and return the offset just past its CRC32."""
    if data[index_start] != 0x00:
        raise CorruptError("xz: missing index indicator")
    p = index_start + 1
    count, p = _read_vli(data, p, end_limit)
    if count != len(records):
        raise CorruptError(
            f"xz: index record count {count} != parsed block count {len(records)}"
        )
    for want_unpadded, want_uncompressed in records:
        unpadded, p = _read_vli(data, p, end_limit)
        uncompressed, p = _read_vli(data, p, end_limit)
        if unpadded != want_unpadded or uncompressed != want_uncompressed:
            raise CorruptError(
                "xz: index record does not match the parsed block "
                f"(index {unpadded}/{uncompressed}, block {want_unpadded}/{want_uncompressed})"
            )
    while (p - index_start) % 4 != 0:
        if p >= end_limit or data[p] != 0:
            raise CorruptError("xz: non-zero or truncated index padding")
        p += 1
    if p + 4 > end_limit:
        raise CorruptError("xz: index CRC32 truncated")
    if zlib.crc32(data[index_start:p]) & 0xFFFFFFFF != int.from_bytes(data[p : p + 4], "little"):
        raise CorruptError("xz: index CRC32 mismatch")
    return p + 4


__all__ = [
    "XZ_EXTRA_HINT",
    "lzma2_dict_size_from_prop",
    "xz_available",
    "xz_decompress",
    "xz_decompress_bounded",
]
