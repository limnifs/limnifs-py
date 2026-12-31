"""Shared helpers for the precomp container decoders.

Used by ``precomp-deflate`` (``0x36``, spec bit-level/61) and
``precomp-jpeg`` (``0x37``, spec bit-level/62). Mirrors the helper layer
of the Rust implementation: bounded byte cursor and LEB128 varints,
LSB-first DEFLATE bit I/O, MSB-first JPEG bit I/O with ``0xFF`` byte
stuffing, canonical Huffman decode/encode tables, and the shared
``[magic][mode][plaintext_len][payload_len][body]`` container header.

Everything is bounds-checked: untrusted input raises
:class:`~limnifs.error.CorruptError`, never a panic or an unbounded
allocation.
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.error import CorruptError
from limnifs.xz import xz_decompress_bounded

#: Shared container header length: magic (4) + mode (1) +
#: plaintext_len (4) + payload_len (4).
CONTAINER_HEADER_LEN = 13

#: Mode byte for a fully transformed payload.
MODE_TRANSFORMED = 0
#: Mode byte for a raw payload (the original bytes in the xz stream).
MODE_RAW = 1

U32_MAX = 0xFFFF_FFFF
U64_MAX = 0xFFFF_FFFF_FFFF_FFFF

#: Maximum Huffman code length anywhere in the precomp transforms:
#: RFC 1951 allows 15, JPEG allows 16.
MAX_CODE_BITS = 16
_HUFF_TABLE_LEN = MAX_CODE_BITS + 1


def corrupt(reason: str) -> CorruptError:
    """Build a :class:`CorruptError` for a malformed container."""
    return CorruptError(reason)


def max_payload_len(expected_len: int) -> int:
    """Upper bound on a transformed payload for a drop of ``expected_len``."""
    return min(expected_len * 4 + (1 << 20), U32_MAX)


def decode_xz_container(
    compressed: bytes,
    expected_len: int,
    magic: bytes,
    label: str,
) -> tuple[int, bytes]:
    """Decode the shared outer container: header checks plus XZ payload.

    Returns ``(mode, payload)``. Mirrors the Rust ``decode_container``.
    """
    if len(compressed) < CONTAINER_HEADER_LEN or compressed[:4] != magic:
        raise CorruptError(f"{label}: bad magic or truncated header")
    mode = compressed[4]
    plaintext_len = int.from_bytes(compressed[5:9], "little")
    payload_len = int.from_bytes(compressed[9:13], "little")
    if plaintext_len != expected_len:
        raise CorruptError(
            f"{label}: container plaintext_len {plaintext_len} != expected {expected_len}"
        )
    if payload_len > max_payload_len(expected_len):
        raise CorruptError(
            f"{label}: payload_len {payload_len} exceeds bound for expected {expected_len}"
        )
    payload = xz_decompress_bounded(bytes(compressed[CONTAINER_HEADER_LEN:]), payload_len)
    return mode, payload


class ByteCursor:
    """Bounded read cursor over a byte slice."""

    __slots__ = ("data", "pos")

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self.data = data
        self.pos = 0

    def remaining(self) -> int:
        return len(self.data) - self.pos

    def rest(self) -> bytes | bytearray | memoryview:
        return self.data[self.pos :]

    def read_u8(self, what: str) -> int:
        if self.pos >= len(self.data):
            raise CorruptError(f"precomp: truncated {what}")
        value = self.data[self.pos]
        self.pos += 1
        return value

    def take(self, n: int, what: str) -> bytes | bytearray | memoryview:
        end = self.pos + n
        if end > len(self.data):
            raise CorruptError(f"precomp: truncated {what}")
        data = self.data[self.pos : end]
        self.pos = end
        return data

    def read_varint(self, what: str) -> int:
        """Read an unsigned LEB128 varint (at most 10 bytes, no overflow)."""
        value = 0
        shift = 0
        for _ in range(10):
            byte = self.read_u8(what)
            part = byte & 0x7F
            if shift >= 64 or (shift == 63 and part > 1):
                raise CorruptError(f"precomp: {what} varint overflow")
            value |= part << shift
            if byte & 0x80 == 0:
                return value
            shift += 7
        raise CorruptError(f"precomp: {what} varint too long")

    def read_varint_usize(self, what: str) -> int:
        return self.read_varint(what)


def read_u16_be(buf: bytes | bytearray | memoryview, at: int, what: str) -> int:
    if at >= len(buf) or at + 1 >= len(buf):
        raise CorruptError(f"precomp-jpeg: truncated {what}")
    return (buf[at] << 8) | buf[at + 1]


def read_u16_le(buf: bytes | bytearray | memoryview, at: int) -> int:
    return buf[at] | (buf[at + 1] << 8)


class BitReader:
    """LSB-first bit reader for RFC 1951 DEFLATE streams."""

    __slots__ = ("bit_pos", "data")

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self.data = data
        self.bit_pos = 0

    def read_bits(self, n: int) -> int:
        if n == 0:
            return 0
        if n > 16:
            raise CorruptError("precomp: internal bit read > 16")
        end = self.bit_pos + n
        if end > len(self.data) * 8:
            raise CorruptError("precomp: deflate stream truncated")
        value = 0
        for i in range(n):
            bp = self.bit_pos + i
            bit = (self.data[bp >> 3] >> (bp & 7)) & 1
            value |= bit << i
        self.bit_pos = end
        return value

    def read_bit(self) -> int:
        return self.read_bits(1)


class BitWriter:
    """LSB-first bit writer producing the byte stream of DEFLATE data."""

    __slots__ = ("bit_len", "out")

    def __init__(self) -> None:
        self.out = bytearray()
        self.bit_len = 0

    def is_byte_aligned(self) -> bool:
        return self.bit_len % 8 == 0

    def write_bit(self, bit: int) -> None:
        byte_index = self.bit_len >> 3
        if byte_index == len(self.out):
            self.out.append(0)
        if bit & 1:
            self.out[byte_index] |= 1 << (self.bit_len & 7)
        self.bit_len += 1

    def write_bits(self, value: int, n: int) -> None:
        for i in range(n):
            self.write_bit((value >> i) & 1)

    def write_packed_bits(self, packed: bytes | bytearray | memoryview, nbits: int) -> None:
        for i in range(nbits):
            bit = (packed[i >> 3] >> (i & 7)) & 1
            self.write_bit(bit)

    def write_bytes_aligned(self, data: bytes | bytearray | memoryview) -> None:
        if not self.is_byte_aligned():
            raise CorruptError("precomp: internal unaligned byte write")
        self.out.extend(data)
        self.bit_len += len(data) * 8

    def finish_with_tail_pad(self, tail_pad: int) -> bytes:
        used = self.bit_len & 7
        if used != 0:
            if not self.out:
                raise CorruptError("precomp: tail")
            if tail_pad & ((1 << used) - 1):
                raise CorruptError("precomp: tail padding overlaps data bits")
            self.out[-1] |= tail_pad
        elif tail_pad != 0:
            raise CorruptError("precomp: non-zero tail padding on aligned stream")
        return bytes(self.out)


def pack_bits(data: bytes | bytearray | memoryview, start: int, nbits: int) -> bytes:
    """Pack the first ``nbits`` bits from ``start`` into LSB-first bytes."""
    out = bytearray((nbits + 7) // 8)
    for i in range(nbits):
        bp = start + i
        bit = (data[bp >> 3] >> (bp & 7)) & 1
        out[i >> 3] |= bit << (i & 7)
    return bytes(out)


def reverse_bits(value: int, n: int) -> int:
    v = value
    r = 0
    for _ in range(n):
        r = (r << 1) | (v & 1)
        v >>= 1
    return r


def validate_code_lengths(lens: list[int], max_bits: int, what: str) -> None:
    """Validate a canonical Huffman code-length vector."""
    if max_bits > MAX_CODE_BITS:
        raise CorruptError(f"precomp: {what} max bits > {MAX_CODE_BITS}")
    bl_count = [0] * _HUFF_TABLE_LEN
    for length in lens:
        if length > max_bits:
            raise CorruptError(f"precomp: {what} code length {length} > {max_bits}")
        if length > 0:
            bl_count[length] += 1
    left = 1
    for count in bl_count[1 : max_bits + 1]:
        left <<= 1
        left -= count
        if left < 0:
            raise CorruptError(f"precomp: {what} Huffman tree over-subscribed")


class CanonicalDecoder:
    """Canonical Huffman decoder (RFC 1951 §3.2.2 ordering)."""

    __slots__ = ("count", "max_len", "symbols")

    def __init__(self, lens: list[int], max_bits: int, what: str) -> None:
        validate_code_lengths(lens, max_bits, what)
        count = [0] * _HUFF_TABLE_LEN
        for length in lens:
            if length > 0:
                count[length] += 1
        offsets = [0] * _HUFF_TABLE_LEN
        total = 0
        for length in range(1, MAX_CODE_BITS + 1):
            offsets[length] = total
            total += count[length]
        symbols = [0] * total
        nxt = offsets[:]
        max_len = 0
        for sym, length in enumerate(lens):
            if length > 0:
                symbols[nxt[length]] = sym
                nxt[length] += 1
                if length > max_len:
                    max_len = length
        self.count = count
        self.symbols = symbols
        self.max_len = max_len

    def is_empty(self) -> bool:
        return not self.symbols

    def decode_lsb(self, br: BitReader, what: str) -> int:
        code = 0
        first = 0
        index = 0
        for length in range(1, self.max_len + 1):
            code |= br.read_bits(1)
            count = self.count[length]
            if code - count < first:
                si = index + (code - first)
                if si < 0 or si >= len(self.symbols):
                    raise CorruptError(f"precomp: {what} decode index")
                return self.symbols[si]
            index += count
            first += count
            first <<= 1
            code <<= 1
        raise CorruptError(f"precomp: {what} invalid Huffman code")


class CanonicalEncoder:
    """Canonical Huffman encoder (symbol -> bit pattern)."""

    __slots__ = ("codes",)

    def __init__(self, lens: list[int], max_bits: int, what: str) -> None:
        validate_code_lengths(lens, max_bits, what)
        bl_count = [0] * _HUFF_TABLE_LEN
        for length in lens:
            if length > 0:
                bl_count[length] += 1
        next_code = [0] * _HUFF_TABLE_LEN
        code = 0
        for bits in range(1, MAX_CODE_BITS + 1):
            code = (code + bl_count[bits - 1]) << 1
            next_code[bits] = code
        codes: list[tuple[int, int]] = [(0, 0)] * len(lens)
        for sym, length in enumerate(lens):
            if length > 0:
                c = next_code[length]
                next_code[length] += 1
                codes[sym] = (c, length)
        self.codes = codes

    def _lookup(self, sym: int, what: str) -> tuple[int, int]:
        if sym < 0 or sym >= len(self.codes):
            raise CorruptError(f"precomp: {what} symbol {sym} not in tree")
        canonical, length = self.codes[sym]
        if length == 0:
            raise CorruptError(f"precomp: {what} symbol {sym} not in tree")
        return canonical, length

    def write_lsb(self, bw: BitWriter, sym: int, what: str) -> None:
        """Write the symbol's Huffman code LSB-first (DEFLATE order)."""
        canonical, length = self._lookup(sym, what)
        bw.write_bits(reverse_bits(canonical, length), length)

    def write_msb(self, bw: MsbBitWriter, sym: int, what: str) -> None:
        """Write the symbol's Huffman code MSB-first (JPEG order)."""
        canonical, length = self._lookup(sym, what)
        bw.write_bits_msb(canonical, length)


class MsbBitWriter:
    """MSB-first bit accumulator with JPEG ``0xFF`` byte stuffing."""

    __slots__ = ("acc", "nbits", "out", "total_bits")

    def __init__(self) -> None:
        self.out = bytearray()
        self.acc = 0
        self.nbits = 0
        self.total_bits = 0

    def write_bits_msb(self, value: int, n: int) -> None:
        if n == 0:
            return
        masked = value & ((1 << n) - 1)
        self.acc = (self.acc << n) | masked
        self.nbits += n
        self.total_bits += n
        while self.nbits >= 8:
            shift = self.nbits - 8
            byte = (self.acc >> shift) & 0xFF
            self.nbits -= 8
            self.acc &= (1 << self.nbits) - 1
            self.out.append(byte)
            if byte == 0xFF:
                self.out.append(0x00)

    def bits_pending(self) -> int:
        return self.nbits

    def flush_with_pad(self, pad_bits: int, pad_value: int) -> None:
        """Flush the current partial byte using the recorded padding bits."""
        if self.nbits > 7:
            raise CorruptError("precomp: jpeg writer not near boundary")
        free = (8 - self.nbits) & 7
        if free != pad_bits:
            raise CorruptError("precomp: jpeg pad count mismatch")
        if pad_bits > 0 and pad_value >= (1 << pad_bits):
            raise CorruptError("precomp: jpeg pad value out of range")
        self.write_bits_msb(pad_value, pad_bits)
        self.acc = 0
        self.nbits = 0

    def push_marker(self, code: int) -> None:
        if self.nbits != 0:
            raise CorruptError("precomp: jpeg marker not byte aligned")
        self.out.append(0xFF)
        self.out.append(code)

    def into_bytes(self) -> bytes:
        return bytes(self.out)


@dataclass(frozen=True, slots=True)
class FrameComp:
    """A frame component from SOF."""

    id: int
    h: int
    v: int


@dataclass(frozen=True, slots=True)
class ScanComp:
    """A scan component from SOS, resolved against the frame."""

    frame_idx: int
    dc_tab: int
    ac_tab: int


def extend_bits(bits: int, size: int) -> int:
    """JPEG EXTEND: sign-extend an ``size``-bit magnitude to a signed value."""
    if size == 0:
        return 0
    threshold = 1 << (size - 1)
    if bits < threshold:
        return bits - ((1 << size) - 1)
    return bits


def magnitude(v: int) -> tuple[int, int]:
    """JPEG magnitude category and coded bits for a signed value."""
    if v == 0:
        return 0, 0
    if v > 0:
        return v.bit_length(), v & U32_MAX
    a = -v
    s = a.bit_length()
    return s, (v + (1 << s) - 1) & U32_MAX
