"""``ml-xform`` container decoder (codec ``0x35``, spec bit-level/60).

Decodes the self-describing ``MLF1`` container back to the exact original
model-container bytes. The canonical payload holds the tensor stream
(sorted by ``(name, shape, dtype)``) followed by the reconstruction
section: literal bytes plus a segment table that tiles the original file
with literal and tensor segments (direct or axis-reversed).

Pure standard library: the inner XZ stream goes through
:func:`limnifs.xz.xz_decompress_bounded`.
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.error import CorruptError
from limnifs.xz import xz_decompress_bounded

ML_XFORM_MAGIC = b"MLF1"
HEADER_LEN = 13
MODE_CANONICAL = 0
MODE_RAW = 1

FORMAT_SAFETENSORS = 1
FORMAT_PYTORCH = 2
FORMAT_HDF5 = 3

MAX_NAME_LEN = 4096
MAX_RANK = 32
MAX_TENSORS = 1 << 20
PAYLOAD_OVERHEAD_SLACK = 4 * 1024 * 1024

U32_MAX = 0xFFFF_FFFF
U64_MAX = 0xFFFF_FFFF_FFFF_FFFF

#: Element size in bytes for stable dtype codes 0..=12.
_DTYPE_ELEM_SIZE = {
    0: 4,   # F32
    1: 2,   # F16
    2: 2,   # BF16
    3: 8,   # F64
    4: 8,   # I64
    5: 4,   # I32
    6: 2,   # I16
    7: 1,   # I8
    8: 1,   # U8
    9: 2,   # U16
    10: 4,  # U32
    11: 8,  # U64
    12: 1,  # BOOL
}


class _Cursor:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            raise CorruptError("ml-xform: truncated payload")
        data = self.buf[self.pos : end]
        self.pos = end
        return data

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return int.from_bytes(self.take(2), "little")

    def u32(self) -> int:
        return int.from_bytes(self.take(4), "little")

    def u64(self) -> int:
        return int.from_bytes(self.take(8), "little")


@dataclass(frozen=True, slots=True)
class _DecTensor:
    elem_size: int
    shape: tuple[int, ...]
    payload: bytes


def _checked_numel(dims: tuple[int, ...]) -> int | None:
    product = 1
    for dim in dims:
        product *= dim
        if product > U64_MAX:
            return None
    return product


def _checked_payload_len(shape: tuple[int, ...], elem_size: int) -> int | None:
    numel = _checked_numel(shape)
    if numel is None:
        return None
    total = numel * elem_size
    if total > U64_MAX:
        return None
    return total


def _reverse_axes(src: bytes, shape: tuple[int, ...], elem_size: int) -> bytes | None:
    """Reverse the axis order of a row-major tensor payload (an involution)."""
    rank = len(shape)
    if rank <= 1:
        return src
    total = _checked_numel(shape)
    if total is None:
        return None
    if total * elem_size != len(src):
        return None
    if total == 0:
        return b""
    if rank == 2:
        d0, d1 = shape
        out = bytearray(len(src))
        row_bytes = d1 * elem_size
        for i in range(d0):
            src_row = i * row_bytes
            for j in range(d1):
                s = src_row + j * elem_size
                o = (j * d0 + i) * elem_size
                out[o : o + elem_size] = src[s : s + elem_size]
        return bytes(out)
    # Out shape is `shape` reversed; compute out strides (elements).
    out_strides = [1] * rank
    for a in range(rank - 2, -1, -1):
        out_strides[a] = out_strides[a + 1] * shape[rank - 2 - a]
    out = bytearray(len(src))
    idx = [0] * rank
    for lin in range(total):
        olin = 0
        for a in range(rank):
            olin += idx[a] * out_strides[rank - 1 - a]
        s = lin * elem_size
        o = olin * elem_size
        out[o : o + elem_size] = src[s : s + elem_size]
        for a in range(rank - 1, -1, -1):
            idx[a] += 1
            if idx[a] < shape[a]:
                break
            idx[a] = 0
    return bytes(out)


def _decode_payload(payload: bytes, expected: int) -> bytes:
    cur = _Cursor(payload)
    tensor_count = cur.u32()
    if tensor_count > MAX_TENSORS or tensor_count > len(payload) // 8 + 1:
        raise CorruptError(f"ml-xform: tensor count {tensor_count} out of range")
    tensors: list[_DecTensor] = []
    for _ in range(tensor_count):
        name_len = cur.u16()
        if name_len == 0 or name_len > MAX_NAME_LEN:
            raise CorruptError(
                f"ml-xform: tensor name length {name_len} out of range"
            )
        name_bytes = cur.take(name_len)
        try:
            name_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CorruptError("ml-xform: tensor name is not UTF-8") from exc
        dtype = cur.u8()
        elem_size = _DTYPE_ELEM_SIZE.get(dtype)
        if elem_size is None:
            raise CorruptError("ml-xform: unknown dtype code")
        rank = cur.u8()
        if rank > MAX_RANK:
            raise CorruptError(f"ml-xform: rank {rank} out of range")
        shape = tuple(cur.u64() for _ in range(rank))
        payload_len = cur.u64()
        if _checked_payload_len(shape, elem_size) != payload_len:
            raise CorruptError("ml-xform: tensor shape/length mismatch")
        if payload_len > len(payload) - cur.pos:
            raise CorruptError("ml-xform: truncated payload")
        data = cur.take(payload_len)
        tensors.append(_DecTensor(elem_size=elem_size, shape=shape, payload=data))

    fmt = cur.u8()
    if not FORMAT_SAFETENSORS <= fmt <= FORMAT_HDF5:
        raise CorruptError(f"ml-xform: unknown format id {fmt}")
    literal_len = cur.u32()
    literals = cur.take(literal_len)
    segment_count = cur.u32()
    if segment_count > len(payload) // 9 + 1:
        raise CorruptError(f"ml-xform: segment count {segment_count} out of range")

    parsed_segments: list[tuple[int, int, int, int]] = []
    total = 0
    for _ in range(segment_count):
        kind = cur.u8()
        seg_len = cur.u64()
        if kind == 0:
            arg0 = cur.u64()
            arg1 = 0
        elif kind == 1:
            arg0 = cur.u32()
            arg1 = cur.u8()
        else:
            raise CorruptError(f"ml-xform: unknown segment kind {kind}")
        total += seg_len
        if total > U64_MAX:
            raise CorruptError("ml-xform: total length overflow")
        parsed_segments.append((kind, seg_len, arg0, arg1))
    if total != expected:
        raise CorruptError(
            f"ml-xform: segments cover {total} bytes, expected {expected}"
        )

    out = bytearray()
    for kind, seg_len, arg0, arg1 in parsed_segments:
        if kind == 0:
            offset = arg0
            end = offset + seg_len
            if end > U64_MAX:
                raise CorruptError("ml-xform: literal range overflow")
            if offset > len(literals) or end > len(literals):
                raise CorruptError("ml-xform: literal range out of bounds")
            out += literals[offset:end]
        else:
            index = arg0
            if index >= len(tensors):
                raise CorruptError(f"ml-xform: tensor id {index} out of range")
            tensor = tensors[index]
            if len(tensor.payload) != seg_len:
                raise CorruptError("ml-xform: tensor segment length mismatch")
            if arg1 == 0:
                out += tensor.payload
            elif arg1 == 1:
                reversed_payload = _reverse_axes(
                    tensor.payload, tensor.shape, tensor.elem_size
                )
                if reversed_payload is None:
                    raise CorruptError("ml-xform: axis reversal overflow")
                if len(reversed_payload) != seg_len:
                    raise CorruptError("ml-xform: reversed tensor length mismatch")
                out += reversed_payload
            else:
                raise CorruptError(f"ml-xform: unknown layout {arg1}")
        if len(out) > expected:
            raise CorruptError("ml-xform: output exceeds plaintext_len")
    if len(out) != expected:
        raise CorruptError(
            f"ml-xform: decoded {len(out)} bytes, expected {expected}"
        )
    return bytes(out)


def decode_ml_xform(compressed: bytes, expected_len: int) -> bytes:
    """Decode one ``MLF1`` container to exactly ``expected_len`` bytes."""
    if len(compressed) < HEADER_LEN or compressed[:4] != ML_XFORM_MAGIC:
        raise CorruptError("ml-xform: bad magic or truncated header")
    mode = compressed[4]
    plaintext_len = int.from_bytes(compressed[5:9], "little")
    payload_len = int.from_bytes(compressed[9:13], "little")
    if plaintext_len != expected_len:
        raise CorruptError(
            f"ml-xform: container plaintext_len {plaintext_len} != expected {expected_len}"
        )
    body = bytes(compressed[HEADER_LEN:])
    if mode == MODE_RAW:
        if payload_len != plaintext_len:
            raise CorruptError("ml-xform: raw payload length != plaintext_len")
        out = xz_decompress_bounded(body, payload_len)
        if len(out) != expected_len:
            raise CorruptError(
                f"ml-xform: raw payload {len(out)} bytes != expected {expected_len}"
            )
        return out
    if mode == MODE_CANONICAL:
        sanity = expected_len * 2 + PAYLOAD_OVERHEAD_SLACK
        if payload_len > sanity:
            raise CorruptError(
                f"ml-xform: payload_len {payload_len} out of range for expected {expected_len}"
            )
        payload = xz_decompress_bounded(body, payload_len)
        return _decode_payload(payload, expected_len)
    raise CorruptError(f"ml-xform: unknown mode {mode}")


__all__ = [
    "FORMAT_HDF5",
    "FORMAT_PYTORCH",
    "FORMAT_SAFETENSORS",
    "HEADER_LEN",
    "ML_XFORM_MAGIC",
    "MODE_CANONICAL",
    "MODE_RAW",
    "decode_ml_xform",
]
