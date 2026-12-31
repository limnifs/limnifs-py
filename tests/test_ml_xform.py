"""Tests for the ml-xform container decoder (codec 0x35, spec bit-level/60)."""

from __future__ import annotations

import itertools
import lzma

import codec_container_vectors as cv
import pytest

from limnifs.codec import CODEC_ML_XFORM, decompress
from limnifs.error import CorruptError
from limnifs.ml_xform import decode_ml_xform


def xz(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ)


def mlf1_container(
    mode: int,
    plaintext_len: int,
    inner: bytes,
    *,
    payload_len: int | None = None,
    body: bytes | None = None,
) -> bytes:
    if payload_len is None:
        payload_len = len(inner)
    xz_body = body if body is not None else xz(inner)
    return (
        b"MLF1"
        + bytes([mode])
        + plaintext_len.to_bytes(4, "little")
        + payload_len.to_bytes(4, "little")
        + xz_body
    )


def tensor_entry(
    name: bytes,
    dtype: int,
    dims: list[int],
    payload: bytes,
) -> bytes:
    return (
        len(name).to_bytes(2, "little")
        + name
        + bytes([dtype, len(dims)])
        + b"".join(d.to_bytes(8, "little") for d in dims)
        + len(payload).to_bytes(8, "little")
        + payload
    )


def canonical_payload(
    tensors: list[tuple[bytes, int, list[int], bytes]],
    fmt: int,
    literals: bytes,
    segments: list[tuple],
) -> bytes:
    out = bytearray()
    out += len(tensors).to_bytes(4, "little")
    for name, dtype, dims, payload in tensors:
        out += tensor_entry(name, dtype, dims, payload)
    out += bytes([fmt])
    out += len(literals).to_bytes(4, "little")
    out += literals
    out += len(segments).to_bytes(4, "little")
    for seg in segments:
        if seg[0] == 0:
            _, length, offset = seg
            out += bytes([0])
            out += length.to_bytes(8, "little")
            out += offset.to_bytes(8, "little")
        else:
            _, length, index, layout = seg
            out += bytes([1])
            out += length.to_bytes(8, "little")
            out += index.to_bytes(4, "little")
            out += bytes([layout])
    return bytes(out)


def build_container(
    payload: bytes,
    plaintext_len: int,
    *,
    mode: int = 0,
    payload_len: int | None = None,
) -> bytes:
    return mlf1_container(mode, plaintext_len, payload, payload_len=payload_len)


ELEM_SIZES = {0: 4, 1: 2, 2: 2, 3: 8, 4: 8, 5: 4, 6: 2, 7: 1, 8: 1, 9: 2, 10: 4, 11: 8, 12: 1}


class TestPinnedVectors:
    @pytest.mark.parametrize(
        "name,plaintext,container",
        [
            (n, p, c)
            for n, cid, p, c in cv.VECTORS
            if cid == CODEC_ML_XFORM
        ],
    )
    def test_vector_decodes(self, name: str, plaintext: bytes, container: bytes) -> None:
        assert decompress(CODEC_ML_XFORM, container, len(plaintext)) == plaintext
        assert decode_ml_xform(container, len(plaintext)) == plaintext

    @pytest.mark.parametrize(
        "name,plaintext,container,expected_mode",
        [
            ("C.7", cv.C7_PLAINTEXT, cv.C7_CONTAINER, 0),
            ("C.8", cv.C8_PLAINTEXT, cv.C8_CONTAINER, 0),
            ("C.9", cv.C9_PLAINTEXT, cv.C9_CONTAINER, 0),
            ("C.10", cv.C10_PLAINTEXT, cv.C10_CONTAINER, 1),
        ],
    )
    def test_vector_mode_and_lengths(
        self,
        name: str,
        plaintext: bytes,
        container: bytes,
        expected_mode: int,
    ) -> None:
        assert container[:4] == b"MLF1"
        assert container[4] == expected_mode
        assert int.from_bytes(container[5:9], "little") == len(plaintext)
        dec = decode_ml_xform(container, len(plaintext))
        assert len(dec) == len(plaintext)


class TestMode1Raw:
    def test_handcrafted_round_trip(self) -> None:
        plain = bytes(range(256)) * 4 + b"raw fallback payload"
        container = mlf1_container(1, len(plain), plain)
        assert decode_ml_xform(container, len(plain)) == plain
        assert decompress(CODEC_ML_XFORM, container, len(plain)) == plain

    def test_empty_plaintext(self) -> None:
        container = mlf1_container(1, 0, b"")
        assert decode_ml_xform(container, 0) == b""

    def test_raw_payload_len_must_equal_plaintext_len(self) -> None:
        plain = b"abcdef"
        container = mlf1_container(1, len(plain), plain, payload_len=len(plain) + 1)
        with pytest.raises(CorruptError, match="raw payload length"):
            decode_ml_xform(container, len(plain))

    def test_raw_xz_must_decode_to_payload_len(self) -> None:
        plain = b"abcdef"
        body = xz(plain + b"x")
        container = mlf1_container(1, len(plain), plain, payload_len=len(plain), body=body)
        with pytest.raises(CorruptError, match=r"exceeds expected_len|does not match"):
            decode_ml_xform(container, len(plain))


class TestMode0Canonical:
    @pytest.mark.parametrize("dtype", range(13))
    def test_every_dtype_code_round_trips(self, dtype: int) -> None:
        elem = ELEM_SIZES[dtype]
        payload = bytes((i * 37 + dtype) & 0xFF for i in range(elem * 2))
        plain = b"HEAD" + payload + b"TAIL"
        literals = b"HEADTAIL"
        tensors = [(b"w", dtype, [2], payload)]
        segments = [
            (0, 4, 0),
            (1, len(payload), 0, 0),
            (0, 4, 4),
        ]
        inner = canonical_payload(tensors, 1 + dtype % 3, literals, segments)
        container = build_container(inner, len(plain))
        assert decode_ml_xform(container, len(plain)) == plain

    @pytest.mark.parametrize("fmt", [1, 2, 3])
    def test_every_format_id_accepted(self, fmt: int) -> None:
        payload = b"\x01\x02\x03\x04"
        plain = b"XX" + payload
        tensors = [(b"t", 0, [1], payload)]
        inner = canonical_payload(tensors, fmt, b"XX", [(0, 2, 0), (1, 4, 0, 0)])
        assert decode_ml_xform(build_container(inner, len(plain)), len(plain)) == plain

    def test_rank0_tensor(self) -> None:
        payload = b"\x00\x00\x80\x3f"  # scalar F32
        tensors = [(b"s", 0, [], payload)]
        plain = payload
        inner = canonical_payload(tensors, 1, b"", [(1, 4, 0, 0)])
        assert decode_ml_xform(build_container(inner, len(plain)), len(plain)) == plain

    def test_axis_reversal_rank2_transpose(self) -> None:
        # shape (2, 3), elem 2 -> canonical row-major [0*,1*,2*,3*,4*,5*]
        elem = 2
        shape = [2, 3]
        vals = [bytes([i, 10 + i])[:elem] for i in range(6)]
        payload = b"".join(vals)
        expected = b"".join(vals[i * 3 + j] for j in range(3) for i in range(2))
        tensors = [(b"t", 2, shape, payload)]  # BF16 elem 2
        inner = canonical_payload(tensors, 3, b"", [(1, len(payload), 0, 1)])
        container = build_container(inner, len(expected))
        assert decode_ml_xform(container, len(expected)) == expected

    @pytest.mark.parametrize("shape,elem", [([], 1), ([5], 4), ([2, 3, 4], 1), ([2, 2, 2, 3], 1)])
    def test_axis_reversal_general(self, shape: list[int], elem: int) -> None:
        total = 1
        for d in shape:
            total *= d
        elems = [
            bytes((i >> (8 * b)) & 0xFF for b in range(elem))
            for i in range(total)
        ]
        payload = b"".join(elems)
        rank = len(shape)
        if rank <= 1:
            expected = payload
        else:
            out_elems = [None] * total
            for lin, idx in enumerate(itertools.product(*[range(d) for d in shape])):
                reversed_idx = tuple(reversed(idx))
                # index in reversed shape
                out_lin = 0
                for a, d in zip(reversed_idx, reversed(shape), strict=True):
                    out_lin = out_lin * d + a
                out_elems[out_lin] = elems[lin]
            expected = b"".join(out_elems)  # type: ignore[arg-type]
        dtype = {1: 8, 4: 0}[elem]
        tensors = [(b"t", dtype, shape, payload)]
        inner = canonical_payload(tensors, 3, b"", [(1, len(payload), 0, 1)])
        assert decode_ml_xform(build_container(inner, len(expected)), len(expected)) == expected

    def test_segments_repeat_tensor_and_arbitrary_literals(self) -> None:
        payload = b"ABCD"
        literals = b"hello" + b"world"
        tensors = [(b"w", 8, [4], payload)]
        # Segments need not be sorted; a tensor may be referenced repeatedly;
        # literal ranges may be arbitrary and overlapping.
        segments = [
            (0, 5, 0),          # "hello"
            (1, 4, 0, 0),       # tensor
            (0, 5, 5),          # "world"
            (1, 4, 0, 0),       # tensor again
            (0, 3, 2),          # overlapping literal range "llo"
            (0, 1, 0),          # "h"
        ]
        plain = b"helloABCDworldABCDlloh"
        inner = canonical_payload(tensors, 1, literals, segments)
        # Trailing payload bytes after the last segment are accepted.
        inner += b"\xde\xad\xbe\xef"
        assert decode_ml_xform(build_container(inner, len(plain)), len(plain)) == plain

    def test_duplicate_and_unsorted_triples_accepted(self) -> None:
        t1 = b"zz"  # dtype U8, shape [2]
        t2 = b"aa"
        tensors = [(b"dup", 8, [2], t1), (b"dup", 8, [2], t2)]
        plain = t1 + t2
        inner = canonical_payload(
            tensors, 1, b"", [(1, 2, 0, 0), (1, 2, 1, 0)]
        )
        assert decode_ml_xform(build_container(inner, 4), 4) == plain

    def test_zero_length_tensor_segment(self) -> None:
        tensors = [(b"empty", 8, [0], b"")]
        plain = b"tail"
        inner = canonical_payload(tensors, 1, b"tail", [(0, 4, 0)])
        assert decode_ml_xform(build_container(inner, 4), 4) == plain


class TestMalformed:
    def test_bad_magic_and_short_header(self) -> None:
        for blob in [b"", b"M", b"MLF1", b"MLF1\x00\x01\x02", b"MLFX" + b"\x00" * 9]:
            with pytest.raises(CorruptError, match="magic"):
                decode_ml_xform(blob, 0)

    def test_unknown_mode(self) -> None:
        container = mlf1_container(2, 1, b"x")
        with pytest.raises(CorruptError, match="unknown mode"):
            decode_ml_xform(container, 1)

    def test_plaintext_len_mismatch(self) -> None:
        container = mlf1_container(1, 3, b"abc")
        with pytest.raises(CorruptError, match="plaintext_len"):
            decode_ml_xform(container, 4)

    def test_mode0_payload_bound_checked_before_xz(self) -> None:
        expected = 1
        bound = 2 * expected + 4 * 1024 * 1024
        container = mlf1_container(0, expected, b"", payload_len=bound + 1)
        with pytest.raises(CorruptError, match="out of range"):
            decode_ml_xform(container, expected)

    def test_mode0_xz_expansion_capped_at_declared_payload_len(self) -> None:
        # A 200 KB expansion behind a header claiming payload_len 100 must be
        # rejected without decompressing the whole stream.
        expected = 10
        bomb = xz(b"\x00" * 200_000)
        container = mlf1_container(
            0, expected, b"", payload_len=100, body=bomb
        )
        with pytest.raises(CorruptError, match="exceeds expected_len"):
            decode_ml_xform(container, expected)

    def test_mode0_xz_wrong_length(self) -> None:
        inner = canonical_payload([], 1, b"x", [(0, 1, 0)])
        container = mlf1_container(0, 1, inner, payload_len=len(inner) + 1)
        with pytest.raises(CorruptError, match="does not match"):
            decode_ml_xform(container, 1)

    def _bad_payload(self, payload: bytes, expected: int = 1, *, mode: int = 0) -> None:
        container = build_container(payload, expected, mode=mode)
        with pytest.raises(CorruptError):
            decode_ml_xform(container, expected)

    def test_payload_structure_errors(self) -> None:
        # tensor_count out of range
        self._bad_payload((1 << 20 | 1).to_bytes(4, "little"))
        self._bad_payload(b"\x00" * 4 + b"\x00")  # payload.len()//8+1 == 1 < 16? no -> 16
        # Actually tensor_count=16 with payload len 5: 16 > 5//8+1=1
        self._bad_payload((16).to_bytes(4, "little"))
        # truncated tensor fields
        self._bad_payload(b"\x01\x00\x00\x00")
        # name_len 0 and 4097
        self._bad_payload(b"\x01\x00\x00\x00" + b"\x00\x00")
        self._bad_payload(b"\x01\x00\x00\x00" + (4097).to_bytes(2, "little"))
        # invalid UTF-8 name
        self._bad_payload(
            b"\x01\x00\x00\x00"
            + (1).to_bytes(2, "little")
            + b"\xff"
            + b"\x00\x00"
        )
        # dtype 13
        self._bad_payload(
            b"\x01\x00\x00\x00" + (1).to_bytes(2, "little") + b"w" + b"\x0d"
        )
        # rank 33
        self._bad_payload(
            b"\x01\x00\x00\x00" + (1).to_bytes(2, "little") + b"w" + b"\x00\x21"
        )
        # shape/length mismatch (dims [2], payload_len 5 != 8)
        self._bad_payload(
            b"\x01\x00\x00\x00"
            + (1).to_bytes(2, "little")
            + b"w"
            + b"\x00\x01"
            + (2).to_bytes(8, "little")
            + (5).to_bytes(8, "little")
        )
        # shape product overflow
        self._bad_payload(
            b"\x01\x00\x00\x00"
            + (1).to_bytes(2, "little")
            + b"w"
            + b"\x00\x02"
            + (1 << 63).to_bytes(8, "little")
            + (1 << 63).to_bytes(8, "little")
            + (0).to_bytes(8, "little")
        )
        # truncated tensor payload
        self._bad_payload(
            b"\x01\x00\x00\x00"
            + (1).to_bytes(2, "little")
            + b"w"
            + b"\x00\x01"
            + (2).to_bytes(8, "little")
            + (8).to_bytes(8, "little")
            + b"\x00\x00"
        )

    def test_reconstruction_section_errors(self) -> None:
        good_t = tensor_entry(b"w", 0, [1], b"\x00\x00\x00\x00")

        def payload_with(fmt: int = 1, literals: bytes = b"", segs: bytes = b"", seg_count: int = 0) -> bytes:
            return (
                b"\x01\x00\x00\x00"
                + good_t
                + bytes([fmt])
                + len(literals).to_bytes(4, "little")
                + literals
                + seg_count.to_bytes(4, "little")
                + segs
            )

        # format 0 and 4
        self._bad_payload(payload_with(fmt=0))
        self._bad_payload(payload_with(fmt=4))
        # segment count out of range
        self._bad_payload(payload_with(seg_count=100))
        # unknown segment kind
        seg = bytes([2]) + (4).to_bytes(8, "little")
        self._bad_payload(payload_with(seg_count=1, segs=seg))
        # segment sum != plaintext_len
        seg = bytes([0]) + (3).to_bytes(8, "little") + (0).to_bytes(8, "little")
        self._bad_payload(payload_with(literals=b"abc", seg_count=1, segs=seg), expected=4)
        # literal range out of bounds
        seg = bytes([0]) + (4).to_bytes(8, "little") + (0).to_bytes(8, "little")
        self._bad_payload(payload_with(literals=b"abc", seg_count=1, segs=seg), expected=4)
        # tensor index out of range
        seg = bytes([1]) + (4).to_bytes(8, "little") + (5).to_bytes(4, "little") + b"\x00"
        self._bad_payload(payload_with(seg_count=1, segs=seg), expected=4)
        # tensor segment length mismatch
        seg = bytes([1]) + (3).to_bytes(8, "little") + (0).to_bytes(4, "little") + b"\x00"
        self._bad_payload(payload_with(seg_count=1, segs=seg), expected=3)
        # unknown layout
        seg = bytes([1]) + (4).to_bytes(8, "little") + (0).to_bytes(4, "little") + b"\x02"
        self._bad_payload(payload_with(seg_count=1, segs=seg), expected=4)
        # axis reversal rank mismatch: tensor shape rank 2 with product 1 elem;
        # build a 2-D tensor whose payload length matches
        t2 = tensor_entry(b"t", 8, [1, 4], b"abcd")
        bad = (
            b"\x01\x00\x00\x00"
            + t2
            + b"\x01"
            + (0).to_bytes(4, "little")
            + (1).to_bytes(4, "little")
            + b"\x01"
            + (3).to_bytes(8, "little")
            + (0).to_bytes(4, "little")
            + b"\x01"
        )
        self._bad_payload(bad, expected=3)

    def test_dictionary_and_prefix_rejected(self) -> None:
        container = cv.C7_CONTAINER
        n = len(cv.C7_PLAINTEXT)
        with pytest.raises(CorruptError, match="dictionary"):
            decompress(CODEC_ML_XFORM, container, n, dictionary=b"d")
        with pytest.raises(CorruptError, match="prefix view"):
            decompress(CODEC_ML_XFORM, container, n, prefix_view=b"p")
