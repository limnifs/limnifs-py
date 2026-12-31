"""Tests for the precomp-jpeg container decoder (codec 0x37, spec bit-level/62).

Covers the pinned appendix-C vectors (PCJ1, PCJ2, PCJ3), skeleton and
candidate-table handling, synthetic baseline JPEG round trips through
PCJ1 planes, PCJ2 arithmetic streams and PCJ3 kind-0 candidates (including
restart intervals, multiple components and 4:2:0 interleaving), the
context-modelled arithmetic coder on its own, and malformed-container
rejection.
"""

from __future__ import annotations

import itertools
import lzma
from types import SimpleNamespace

import codec_container_vectors as cv
import pytest

from limnifs.codec import CODEC_PRECOMP_JPEG, decompress
from limnifs.error import CorruptError
from limnifs.precomp_common import (
    ByteCursor,
)
from limnifs.precomp_jpeg import (
    PRECOMP_JPEG_MAGIC,
    PRECOMP_JPEG_MAGIC_V1,
    PRECOMP_JPEG_MAGIC_V3,
    component_grids,
    decode_precomp_jpeg,
    derive_geometry,
    encode_entropy,
    parse_headers,
)
from limnifs.precomp_jpeg_arith import (
    COUNT_TREE,
    EXP_LEVELS,
    MANT_CTX,
    MAX_MAGNITUDE,
    N_BANDS,
    N_CLASS,
    N_NCTX,
    N_REM,
    BlockGrid,
    Prob,
    band_of,
    class_of,
    count_bucket,
    dc_activity,
    predict_dc,
    rem_bucket,
    sign_code,
)
from limnifs.precomp_jpeg_arith import decode as arith_decode
from limnifs.precomp_jpeg_prog import block_budget, grids_for


def xz(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ)


def write_varint(out: bytearray, value: int) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def varint(value: int) -> bytes:
    out = bytearray()
    write_varint(out, value)
    return bytes(out)


def zigzag_varint(v: int) -> bytes:
    zz = ((v << 1) ^ (v >> 31)) & 0xFFFFFFFF
    return varint(zz)


def wrap_pcj1(
    payload: bytes,
    plaintext_len: int,
    *,
    mode: int = 0,
    payload_len: int | None = None,
    body: bytes | None = None,
) -> bytes:
    if payload_len is None:
        payload_len = len(payload)
    xz_body = body if body is not None else xz(payload)
    return (
        PRECOMP_JPEG_MAGIC_V1
        + bytes([mode])
        + plaintext_len.to_bytes(4, "little")
        + payload_len.to_bytes(4, "little")
        + xz_body
    )


def wrap_pcj2(
    payload: bytes,
    plaintext_len: int,
    *,
    mode: int = 0,
    payload_len: int | None = None,
    body: bytes | None = None,
) -> bytes:
    if payload_len is None:
        payload_len = len(payload)
    if body is None:
        body = payload if mode == 0 else xz(payload)
    return (
        PRECOMP_JPEG_MAGIC
        + bytes([mode])
        + plaintext_len.to_bytes(4, "little")
        + payload_len.to_bytes(4, "little")
        + body
    )


def wrap_pcj3(
    payload: bytes,
    plaintext_len: int,
    *,
    mode: int = 0,
    payload_len: int | None = None,
    body: bytes | None = None,
) -> bytes:
    if payload_len is None:
        payload_len = len(payload)
    if body is None:
        body = payload if mode == 0 else xz(payload)
    return (
        PRECOMP_JPEG_MAGIC_V3
        + bytes([mode])
        + plaintext_len.to_bytes(4, "little")
        + payload_len.to_bytes(4, "little")
        + body
    )


# ---------------------------------------------------------------------------
# Test-side arithmetic encoder (mirrors the Rust encode path; verified
# byte-for-byte against the pinned PCJ2/PCJ3 arithmetic streams).
# ---------------------------------------------------------------------------


class RangeEncoder:
    def __init__(self) -> None:
        self.low = 0
        self.range = 0xFFFF_FFFF
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def encode_bit(self, prob0: int, bit: int) -> None:
        bound = (self.range >> 12) * prob0
        if bit == 0:
            self.range = bound
        else:
            self.low += bound
            self.range -= bound
        while self.range < (1 << 24):
            self.range <<= 8
            self.shift_low()

    def shift_low(self) -> None:
        low32 = self.low & 0xFFFF_FFFF
        carry = (self.low >> 32) & 0xFFFF_FFFF
        if low32 < 0xFF00_0000 or carry != 0:
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (low32 >> 24) & 0xFF
        self.cache_size += 1
        self.low = (low32 << 8) & 0xFFFF_FFFF

    def finish(self) -> bytes:
        for _ in range(5):
            self.shift_low()
        return bytes(self.out)


class EncModels:
    def __init__(self) -> None:
        self.nz = [Prob() for _ in range(N_BANDS * N_REM * N_NCTX * 2)]
        self.exp = [Prob() for _ in range(N_BANDS * N_NCTX * EXP_LEVELS)]
        self.mant = [Prob() for _ in range(MANT_CTX)]
        self.sign = [Prob() for _ in range(N_BANDS * 9)]
        self.n_tree = [Prob() for _ in range(25 * COUNT_TREE)]
        self.dc_nz = [Prob() for _ in range(64)]
        self.dc_sign = [Prob() for _ in range(9)]
        self.dc_exp = [Prob() for _ in range(64 * EXP_LEVELS)]
        self.dc_mant = [Prob() for _ in range(MANT_CTX)]


class EncCoder:
    def __init__(self) -> None:
        self.rc = RangeEncoder()

    def bit(self, model: Prob, want: int) -> int:
        want &= 1
        self.rc.encode_bit(model.p, want)
        model.update(want)
        return want


def encode_magnitude(
    coder: EncCoder,
    exp: list[Prob],
    mant: list[Prob],
    exp_ctx: int,
    mag: int,
) -> int:
    enc_e = mag.bit_length() - 1
    e = 0
    while True:
        level = min(e, EXP_LEVELS - 1)
        want = 1 if enc_e > e else 0
        more = coder.bit(exp[exp_ctx * EXP_LEVELS + level], want)
        if more == 0:
            break
        e += 1
    enc_mant = mag - (1 << e)
    decoded = 0
    exp_idx = min(e, 7)
    for pos in range(e):
        shift = e - 1 - pos
        want = (enc_mant >> shift) & 1
        pidx = min(pos, 7)
        bit = coder.bit(mant[exp_idx * 8 + pidx], want)
        decoded = (decoded << 1) | bit
    return (1 << e) | decoded


def encode_component(coder: EncCoder, grid: BlockGrid, coefs: list[int]) -> None:
    models = EncModels()
    w = grid.w
    blocks = w * grid.h
    residuals = [0] * blocks
    nz_counts = [0] * blocks
    for bi in range(blocks):
        row = bi // w
        col = bi % w
        base = bi * 64
        cur = coefs[base : base + 64]
        left_base = base - 64 if col > 0 else None
        above_base = base - w * 64 if row > 0 else None
        above_left_base = base - w * 64 - 64 if col > 0 and row > 0 else None
        left_dc = coefs[left_base] if left_base is not None else None
        above_dc = coefs[above_base] if above_base is not None else None
        above_left_dc = (
            coefs[above_left_base] if above_left_base is not None else None
        )
        pred = predict_dc(left_dc, above_dc, above_left_dc)
        assert pred is not None
        left_res = residuals[bi - 1] if left_base is not None else None
        above_res = residuals[bi - w] if above_base is not None else None
        act = dc_activity(left_res, above_res)
        dc_nz = coder.bit(models.dc_nz[act], 1 if cur[0] != pred else 0)
        residual = 0
        if dc_nz == 1:
            sign_ctx = sign_code(left_res or 0) * 3 + sign_code(above_res or 0)
            neg = coder.bit(models.dc_sign[sign_ctx], 1 if cur[0] < pred else 0)
            mag = encode_magnitude(
                coder, models.dc_exp, models.dc_mant, act, abs(cur[0] - pred)
            )
            residual = -mag if neg == 1 else mag
        assert pred + residual == cur[0]
        residuals[bi] = residual
        enc_n = sum(1 for v in cur[1:64] if v != 0)
        count_ctx = count_bucket(
            nz_counts[bi - 1] if left_base is not None else 0
        ) * 5 + count_bucket(
            nz_counts[bi - w] if above_base is not None else 0
        )
        node = 1
        for bit_pos in (5, 4, 3, 2, 1, 0):
            want = (enc_n >> bit_pos) & 1
            bit = coder.bit(models.n_tree[count_ctx * COUNT_TREE + node], want)
            node = node * 2 + bit
        nz_counts[bi] = enc_n
        remaining = enc_n
        prev_nonzero = False
        for k in range(1, 64):
            if remaining == 0:
                break
            slots_left = 64 - k
            assert remaining <= slots_left
            band = band_of(k)
            left_val = coefs[left_base + k] if left_base is not None else 0
            above_val = coefs[above_base + k] if above_base is not None else 0
            lclass = class_of(left_val)
            aclass = class_of(above_val)
            nctx = lclass * N_CLASS + aclass
            nonzero = 1 if cur[k] != 0 else 0
            if remaining == slots_left:
                assert nonzero == 1
            else:
                rem_b = rem_bucket(remaining)
                ctx = (
                    ((band * N_REM + rem_b) * N_NCTX + nctx) * 2
                    + (1 if prev_nonzero else 0)
                )
                coder.bit(models.nz[ctx], nonzero)
            if nonzero == 0:
                prev_nonzero = False
                continue
            sctx = sign_code(left_val) * 3 + sign_code(above_val)
            neg = coder.bit(
                models.sign[band * 9 + sctx], 1 if cur[k] < 0 else 0
            )
            mag = encode_magnitude(
                coder,
                models.exp,
                models.mant,
                band * N_NCTX + nctx,
                abs(cur[k]),
            )
            assert (-mag if neg == 1 else mag) == cur[k]
            prev_nonzero = True
            remaining -= 1
        coefs[base : base + 64] = cur


def encode_arith(coefs: list[list[int]], grids: list[BlockGrid]) -> bytes:
    coder = EncCoder()
    for si, grid in enumerate(grids):
        encode_component(coder, grid, coefs[si])
    return coder.rc.finish()


# ---------------------------------------------------------------------------
# Synthetic baseline JPEG builder.
# ---------------------------------------------------------------------------


def _segment(marker: int, body: bytes) -> bytes:
    return (
        bytes([0xFF, marker])
        + (len(body) + 2).to_bytes(2, "big")
        + body
    )


def build_dht_segment() -> bytes:
    dc_syms = list(range(12))
    dc_counts = bytes([0, 0, 0, 12] + [0] * 12)
    ac_syms = sorted(
        {0x00, 0xF0}
        | {(run << 4) | size for run in range(16) for size in (1, 2, 3)}
    )
    assert len(ac_syms) == 50
    ac_counts = bytes([0, 0, 0, 0, 0, 50] + [0] * 10)
    body = (
        bytes([0x00])
        + dc_counts
        + bytes(dc_syms)
        + bytes([0x10])
        + ac_counts
        + bytes(ac_syms)
    )
    return _segment(0xC4, body)


def build_prefix(
    width: int,
    height: int,
    comps: list[tuple[int, int, int]],
    restart_interval: int = 0,
) -> bytes:
    dqt = _segment(0xDB, bytes([0]) + bytes([1] * 64))
    sof_body = (
        bytes([8])
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + bytes([len(comps)])
        + b"".join(bytes([cid, (h << 4) | v, 0]) for cid, h, v in comps)
    )
    sof = _segment(0xC0, sof_body)
    parts = [b"\xff\xd8", dqt, sof, build_dht_segment()]
    if restart_interval:
        parts.append(_segment(0xDD, restart_interval.to_bytes(2, "big")))
    ns = len(comps)
    sos_body = (
        bytes([ns])
        + b"".join(bytes([cid, 0x00]) for cid, _, _ in comps)
        + bytes([0, 63, 0])
    )
    parts.append(_segment(0xDA, sos_body))
    return b"".join(parts)


def find_pads(header, geo, coefs: list[list[int]]) -> list[tuple[int, int]]:
    for pbs in itertools.product(range(8), repeat=geo.n_segments):
        pads = [(pb, 0) for pb in pbs]
        try:
            encode_entropy(header, geo, coefs, pads)
            return pads
        except CorruptError:
            continue
    raise AssertionError("no valid pad records found")


def synth_baseline(
    width: int,
    height: int,
    comps: list[tuple[int, int, int]],
    coefs: list[list[int]],
    *,
    restart_interval: int = 0,
    nonzero_pad_values: bool = True,
) -> SimpleNamespace:
    prefix = build_prefix(width, height, comps, restart_interval)
    header = parse_headers(prefix, 0, 0)
    assert header.entropy_start == len(prefix)
    geo = derive_geometry(header)
    assert len(coefs) == len(header.scan_comps)
    for i, sc in enumerate(header.scan_comps):
        del sc
        assert len(coefs[i]) == geo.block_counts[i] * 64
    pads = find_pads(header, geo, coefs)
    if nonzero_pad_values:
        pads = [
            (pb, (1 << pb) - 1 if pb > 0 else 0) for pb, _ in pads
        ]
    entropy = encode_entropy(header, geo, coefs, pads)
    plaintext = prefix + entropy + b"\xff\xd9"
    return SimpleNamespace(
        prefix=prefix,
        header=header,
        geo=geo,
        coefs=coefs,
        pads=pads,
        entropy=entropy,
        plaintext=plaintext,
        entropy_start=len(prefix),
    )


def make_coefs(nblocks: int, seed: int = 0) -> list[int]:
    coefs = [0] * (nblocks * 64)
    for b in range(nblocks):
        base = b * 64
        coefs[base] = ((seed + b * 3) % 9) - 4
        if b % 3 == 0:
            coefs[base + 1] = 2 if seed % 2 == 0 else -2
        coefs[base + 2 + (seed + b) % 4] = 3
        coefs[base + 63] = -1 if b % 2 else 1
        coefs[base + 10 + (seed + b) % 5] = -3 if b % 2 else 2
    return coefs


def grid_coefs_from_scan(
    synth: SimpleNamespace,
) -> tuple[list[BlockGrid], list[list[int]]]:
    grids = component_grids(synth.header, synth.geo)
    out: list[list[int]] = []
    for si, cg in enumerate(grids):
        nblocks = synth.geo.block_counts[si]
        g = [0] * (nblocks * 64)
        for s in range(nblocks):
            gg = cg.scan_to_grid(s)
            g[gg * 64 : (gg + 1) * 64] = synth.coefs[si][
                s * 64 : (s + 1) * 64
            ]
        out.append(g)
    return [cg.grid for cg in grids], out


def build_planes(synth: SimpleNamespace, coefs: list[list[int]]) -> bytes:
    out = bytearray()
    for si in range(len(synth.header.scan_comps)):
        blocks = synth.geo.block_counts[si]
        comp = coefs[si]
        for k in range(64):
            vals = [comp[b * 64 + k] for b in range(blocks)]
            nz = [(b, v) for b, v in enumerate(vals) if v != 0]
            write_varint(out, len(nz))
            if not nz:
                continue
            if len(nz) == blocks:
                for v in vals:
                    out += zigzag_varint(v)
            else:
                pos = 0
                for b, v in nz:
                    write_varint(out, b - pos)
                    out += zigzag_varint(v)
                    pos = b + 1
    return bytes(out)


def build_pcj1_payload(
    synth: SimpleNamespace,
    *,
    coefs: list[list[int]] | None = None,
    bit_flip_first_dc: int | None = None,
) -> bytes:
    coefs = synth.coefs if coefs is None else coefs
    off = synth.entropy_start
    length = len(synth.entropy)
    plaintext = synth.plaintext
    skeleton = plaintext[:off] + plaintext[off + length :]
    out = bytearray()
    write_varint(out, 1)
    write_varint(out, 0)
    write_varint(out, off)
    write_varint(out, length)
    out += skeleton
    write_varint(out, synth.geo.n_segments)
    for pb, pv in synth.pads:
        out += bytes([pb, pv])
    planes = build_planes(synth, coefs)
    if bit_flip_first_dc is not None:
        planes = bytes([planes[0] ^ 1]) + planes[1:]
        del bit_flip_first_dc
    out += planes
    return bytes(out)


def build_pcj2_payload(
    synth: SimpleNamespace,
    *,
    skeleton_codec: int = 0,
    arith: bytes | None = None,
    pads: list[tuple[int, int]] | None = None,
    n_segments: int | None = None,
    skeleton_override: bytes | None = None,
) -> bytes:
    if arith is None:
        grids, gcoefs = grid_coefs_from_scan(synth)
        arith = encode_arith(gcoefs, grids)
    pads = synth.pads if pads is None else pads
    off = synth.entropy_start
    length = len(synth.entropy)
    skeleton = (
        skeleton_override
        if skeleton_override is not None
        else synth.plaintext[:off] + synth.plaintext[off + length :]
    )
    out = bytearray()
    write_varint(out, 1)
    write_varint(out, 0)
    write_varint(out, off)
    write_varint(out, length)
    if skeleton_codec == 0:
        out.append(0)
        write_varint(out, len(skeleton))
        out += skeleton
    elif skeleton_codec == 1:
        stored = xz(skeleton)
        out.append(1)
        write_varint(out, len(stored))
        out += stored
    else:
        out.append(skeleton_codec)
        write_varint(out, 0)
    write_varint(
        out, synth.geo.n_segments if n_segments is None else n_segments
    )
    for pb, pv in pads:
        out += bytes([pb, pv])
    write_varint(out, len(arith))
    out += arith
    return bytes(out)


def build_pcj3_baseline_payload(
    synth: SimpleNamespace,
    *,
    skeleton_codec: int = 0,
    arith: bytes | None = None,
    pads: list[tuple[int, int]] | None = None,
    pad_count_override: int | None = None,
    skeleton_override: bytes | None = None,
) -> bytes:
    if arith is None:
        grids, gcoefs = grid_coefs_from_scan(synth)
        arith = encode_arith(gcoefs, grids)
    pads = synth.pads if pads is None else pads
    off = synth.entropy_start
    length = len(synth.entropy)
    skeleton = (
        skeleton_override
        if skeleton_override is not None
        else synth.plaintext[:off] + synth.plaintext[off + length :]
    )
    out = bytearray()
    write_varint(out, 1)  # n_candidates
    out.append(0)  # kind 0 baseline
    write_varint(out, 0)  # soi
    write_varint(out, 1)  # n_slices
    write_varint(out, off)
    write_varint(out, length)
    if skeleton_codec == 0:
        out.append(0)
        write_varint(out, len(skeleton))
        out += skeleton
    elif skeleton_codec == 1:
        stored = xz(skeleton)
        out.append(1)
        write_varint(out, len(stored))
        out += stored
    else:
        out.append(skeleton_codec)
        write_varint(out, 0)
    write_varint(out, len(arith))
    out += arith
    write_varint(
        out,
        synth.geo.n_segments
        if pad_count_override is None
        else pad_count_override,
    )
    for pb, pv in pads:
        out += bytes([pb, pv])
    return bytes(out)


def unpack_pcj2(payload: bytes):
    c = ByteCursor(payload)
    n = c.read_varint_usize("n")
    table = []
    for _ in range(n):
        table.append(
            (
                c.read_varint_usize("soi"),
                c.read_varint_usize("off"),
                c.read_varint_usize("len"),
            )
        )
    sk_codec = c.read_u8("skc")
    sk_len = c.read_varint_usize("skl")
    sk_stored = bytes(c.take(sk_len, "sk"))
    rest = bytes(c.rest())
    return table, sk_codec, sk_stored, rest


def pack_pcj2_table(table) -> bytes:
    out = bytearray()
    write_varint(out, len(table))
    for soi, off, length in table:
        write_varint(out, soi)
        write_varint(out, off)
        write_varint(out, length)
    return bytes(out)


def unpack_pcj3(payload: bytes):
    c = ByteCursor(payload)
    n = c.read_varint_usize("n")
    cands = []
    for _ in range(n):
        kind = c.read_u8("kind")
        soi = c.read_varint_usize("soi")
        ns = c.read_varint_usize("ns")
        slices = [
            (c.read_varint_usize("off"), c.read_varint_usize("len"))
            for _ in range(ns)
        ]
        cands.append((kind, soi, slices))
    sk_codec = c.read_u8("skc")
    sk_len = c.read_varint_usize("skl")
    sk_stored = bytes(c.take(sk_len, "sk"))
    rest = bytes(c.rest())
    return cands, sk_codec, sk_stored, rest


def pack_pcj3_table(cands) -> bytes:
    out = bytearray()
    write_varint(out, len(cands))
    for kind, soi, slices in cands:
        out.append(kind)
        write_varint(out, soi)
        write_varint(out, len(slices))
        for off, length in slices:
            write_varint(out, off)
            write_varint(out, length)
    return bytes(out)


# ---------------------------------------------------------------------------
# Pinned vectors.
# ---------------------------------------------------------------------------


class TestPinnedVectors:
    @pytest.mark.parametrize(
        "name,plaintext,container",
        [
            (n, p, c)
            for n, cid, p, c in cv.VECTORS
            if cid == CODEC_PRECOMP_JPEG
        ],
    )
    def test_vector_decodes(self, name: str, plaintext: bytes, container: bytes) -> None:
        assert decompress(CODEC_PRECOMP_JPEG, container, len(plaintext)) == plaintext
        assert decode_precomp_jpeg(container, len(plaintext)) == plaintext
        assert len(plaintext) == {
            "C.4": 167,
            "C.5": 312,
            "C.6": 542,
        }[name]

    @pytest.mark.parametrize(
        "name,plaintext,container,magic",
        [
            ("C.4", cv.C4_PLAINTEXT, cv.C4_CONTAINER, b"PCJ1"),
            ("C.5", cv.C5_PLAINTEXT, cv.C5_CONTAINER, b"PCJ2"),
            ("C.6", cv.C6_PLAINTEXT, cv.C6_CONTAINER, b"PCJ3"),
        ],
    )
    def test_vector_header_fields(
        self,
        name: str,
        plaintext: bytes,
        container: bytes,
        magic: bytes,
    ) -> None:
        assert container[:4] == magic
        assert container[4] == 0
        assert int.from_bytes(container[5:9], "little") == len(plaintext)

    def test_runtime_rewrap_to_xz_payload_mode(self) -> None:
        # C.5 PCJ2 and C.6 PCJ3 payloads re-wrapped in container mode 2.
        assert decode_precomp_jpeg(
            wrap_pcj2(cv.C5_CONTAINER[13:], len(cv.C5_PLAINTEXT), mode=2),
            len(cv.C5_PLAINTEXT),
        ) == cv.C5_PLAINTEXT
        assert decode_precomp_jpeg(
            wrap_pcj3(cv.C6_CONTAINER[13:], len(cv.C6_PLAINTEXT), mode=2),
            len(cv.C6_PLAINTEXT),
        ) == cv.C6_PLAINTEXT

    def test_runtime_rewrap_to_raw_skeleton(self) -> None:
        # C.5 PCJ2: rebuild the payload with an uncompressed (codec 0)
        # skeleton and decode it.
        table, sk_codec, sk_stored, rest = unpack_pcj2(cv.C5_CONTAINER[13:])
        assert sk_codec == 1
        skeleton = lzma.decompress(sk_stored, format=lzma.FORMAT_XZ)
        payload = (
            pack_pcj2_table(table)
            + b"\x00"
            + varint(len(skeleton))
            + skeleton
            + rest
        )
        assert decode_precomp_jpeg(
            wrap_pcj2(payload, len(cv.C5_PLAINTEXT), mode=0),
            len(cv.C5_PLAINTEXT),
        ) == cv.C5_PLAINTEXT

        # C.6 PCJ3: same rewrite for the progressive candidate.
        cands, sk_codec, sk_stored, rest = unpack_pcj3(cv.C6_CONTAINER[13:])
        assert sk_codec == 1
        skeleton = lzma.decompress(sk_stored, format=lzma.FORMAT_XZ)
        payload = (
            pack_pcj3_table(cands)
            + b"\x00"
            + varint(len(skeleton))
            + skeleton
            + rest
        )
        assert decode_precomp_jpeg(
            wrap_pcj3(payload, len(cv.C6_PLAINTEXT), mode=0),
            len(cv.C6_PLAINTEXT),
        ) == cv.C6_PLAINTEXT

    def test_classify_pinned_arith_streams(self) -> None:
        # Decode the pinned coefficient grids and re-encode their arithmetic
        # stream; the encoder (independent test implementation) must match
        # the Rust-produced bytes exactly.
        table, _sk_codec, sk_stored, rest = unpack_pcj2(cv.C5_CONTAINER[13:])
        skeleton = lzma.decompress(sk_stored, format=lzma.FORMAT_XZ)
        header = parse_headers(skeleton, table[0][0], 0)
        geo = derive_geometry(header)
        grids = [cg.grid for cg in component_grids(header, geo)]
        rc = ByteCursor(rest)
        n_seg = rc.read_varint_usize("nseg")
        for _ in range(n_seg):
            rc.read_u8("pb")
            rc.read_u8("pv")
        arith_len = rc.read_varint_usize("arith")
        arith = bytes(rc.take(arith_len, "arith"))
        coefs = arith_decode(arith, grids)
        assert encode_arith(coefs, grids) == arith

        cands, _sk_codec, sk_stored, rest = unpack_pcj3(cv.C6_CONTAINER[13:])
        skeleton = lzma.decompress(sk_stored, format=lzma.FORMAT_XZ)
        kind, soi, slices = cands[0]
        assert kind == 1
        from limnifs.precomp_jpeg_prog import parse_scan_at

        fr, _scan = parse_scan_at(skeleton, soi, slices, 0)
        grids = grids_for(fr)
        rc = ByteCursor(rest)
        arith_len = rc.read_varint_usize("arith")
        arith = bytes(rc.take(arith_len, "arith"))
        coefs = arith_decode(arith, grids)
        assert encode_arith(coefs, grids) == arith


# ---------------------------------------------------------------------------
# Skeleton-only and candidate table structure.
# ---------------------------------------------------------------------------


class TestSkeletonAndCandidates:
    def test_pcj1_zero_candidates_skeleton_only(self) -> None:
        plaintext = b"skeleton bytes for pcj1"
        payload = varint(0) + plaintext
        container = wrap_pcj1(payload, len(plaintext))
        assert decode_precomp_jpeg(container, len(plaintext)) == plaintext

    def test_pcj2_zero_candidates_raw_skeleton(self) -> None:
        plaintext = b"skeleton bytes for pcj2 raw"
        payload = varint(0) + b"\x00" + varint(len(plaintext)) + plaintext
        for mode in (0, 2):
            container = wrap_pcj2(payload, len(plaintext), mode=mode)
            assert decode_precomp_jpeg(container, len(plaintext)) == plaintext

    def test_pcj2_zero_candidates_xz_skeleton(self) -> None:
        plaintext = b"skeleton bytes for pcj2 xz " * 8
        stored = xz(plaintext)
        payload = varint(0) + b"\x01" + varint(len(stored)) + stored
        for mode in (0, 2):
            container = wrap_pcj2(payload, len(plaintext), mode=mode)
            assert decode_precomp_jpeg(container, len(plaintext)) == plaintext

    def test_pcj2_pc_mode_payload_xz_and_raw(self) -> None:
        # C.5 payload works raw (mode 0) and xz-compressed (mode 2).
        payload = cv.C5_CONTAINER[13:]
        n = len(cv.C5_PLAINTEXT)
        assert decode_precomp_jpeg(wrap_pcj2(payload, n, mode=0), n) == cv.C5_PLAINTEXT
        assert decode_precomp_jpeg(wrap_pcj2(payload, n, mode=2), n) == cv.C5_PLAINTEXT

    def test_pcj3_zero_candidates_rejected(self) -> None:
        with pytest.raises(CorruptError, match="candidate count"):
            decode_precomp_jpeg(wrap_pcj3(b"\x00", 0), 0)


# ---------------------------------------------------------------------------
# Synthetic baseline JPEG round trips.
# ---------------------------------------------------------------------------


class TestSyntheticBaseline:
    def test_pcj1_gray_no_restart(self) -> None:
        synth = synth_baseline(16, 8, [(1, 1, 1)], [make_coefs(2, seed=1)])
        payload = build_pcj1_payload(synth)
        container = wrap_pcj1(payload, len(synth.plaintext))
        assert decode_precomp_jpeg(container, len(synth.plaintext)) == synth.plaintext

    def test_pcj1_gray_all_zero_coefficients(self) -> None:
        synth = synth_baseline(16, 8, [(1, 1, 1)], [[0] * (2 * 64)])
        payload = build_pcj1_payload(synth)
        container = wrap_pcj1(payload, len(synth.plaintext))
        assert decode_precomp_jpeg(container, len(synth.plaintext)) == synth.plaintext

    def test_pcj1_gray_with_restarts(self) -> None:
        synth = synth_baseline(
            32, 8, [(1, 1, 1)], [make_coefs(4, seed=2)], restart_interval=1
        )
        assert synth.geo.n_segments == 4
        payload = build_pcj1_payload(synth)
        container = wrap_pcj1(payload, len(synth.plaintext))
        assert decode_precomp_jpeg(container, len(synth.plaintext)) == synth.plaintext

    def test_pcj1_420_interleaved(self) -> None:
        synth = synth_baseline(
            32,
            16,
            [(1, 2, 2), (2, 1, 1), (3, 1, 1)],
            [make_coefs(8, 3), make_coefs(2, 4), make_coefs(2, 5)],
        )
        payload = build_pcj1_payload(synth)
        container = wrap_pcj1(payload, len(synth.plaintext))
        assert decode_precomp_jpeg(container, len(synth.plaintext)) == synth.plaintext

    def test_pcj2_gray_modes_and_skeleton_codecs(self) -> None:
        synth = synth_baseline(16, 8, [(1, 1, 1)], [make_coefs(2, seed=6)])
        for sk_codec in (0, 1):
            payload = build_pcj2_payload(synth, skeleton_codec=sk_codec)
            for mode in (0, 2):
                container = wrap_pcj2(payload, len(synth.plaintext), mode=mode)
                assert (
                    decode_precomp_jpeg(container, len(synth.plaintext))
                    == synth.plaintext
                )

    def test_pcj2_gray_with_restarts(self) -> None:
        synth = synth_baseline(
            32, 8, [(1, 1, 1)], [make_coefs(4, seed=7)], restart_interval=1
        )
        payload = build_pcj2_payload(synth)
        container = wrap_pcj2(payload, len(synth.plaintext))
        assert decode_precomp_jpeg(container, len(synth.plaintext)) == synth.plaintext

    def test_pcj2_420_interleaved(self) -> None:
        synth = synth_baseline(
            32,
            16,
            [(1, 2, 2), (2, 1, 1), (3, 1, 1)],
            [make_coefs(8, 8), make_coefs(2, 9), make_coefs(2, 10)],
            restart_interval=2,
        )
        payload = build_pcj2_payload(synth, skeleton_codec=1)
        for mode in (0, 2):
            container = wrap_pcj2(payload, len(synth.plaintext), mode=mode)
            assert (
                decode_precomp_jpeg(container, len(synth.plaintext))
                == synth.plaintext
            )

    def test_pcj3_kind0_baseline(self) -> None:
        synth = synth_baseline(
            32, 8, [(1, 1, 1)], [make_coefs(4, seed=11)], restart_interval=1
        )
        for sk_codec in (0, 1):
            payload = build_pcj3_baseline_payload(synth, skeleton_codec=sk_codec)
            for mode in (0, 2):
                container = wrap_pcj3(payload, len(synth.plaintext), mode=mode)
                assert (
                    decode_precomp_jpeg(container, len(synth.plaintext))
                    == synth.plaintext
                )

    def test_pcj3_kind0_420_interleaved(self) -> None:
        synth = synth_baseline(
            32,
            16,
            [(1, 2, 2), (2, 1, 1), (3, 1, 1)],
            [make_coefs(8, 12), make_coefs(2, 13), make_coefs(2, 14)],
        )
        payload = build_pcj3_baseline_payload(synth)
        container = wrap_pcj3(payload, len(synth.plaintext))
        assert decode_precomp_jpeg(container, len(synth.plaintext)) == synth.plaintext


# ---------------------------------------------------------------------------
# Arithmetic coder unit tests.
# ---------------------------------------------------------------------------


def _arith_grid_cases():
        return [
            ([BlockGrid(1, 1)], [[0] * 64]),
            ([BlockGrid(1, 1)], [[5] + [0] * 63]),
            ([BlockGrid(1, 1)], [[-7, 3, 0, -2] + [0] * 60]),
            ([BlockGrid(2, 1)], [[1, 2] + [0] * 62 + [-1, 0] + [0] * 62]),
            (
                [BlockGrid(2, 2)],
                [
                    [
                        (-3) if (i % 7) == 0 else (i % 5)
                        for i in range(2 * 2 * 64)
                    ]
                ],
            ),
            (
                [BlockGrid(1, 1), BlockGrid(1, 1)],
                [
                    [1, 2] + [0] * 62,
                    [0, -1, 0, 3] + [0] * 60,
                ],
            ),
        ]


class TestArithmeticCoder:
    @pytest.mark.parametrize("grids,coefs", _arith_grid_cases())
    def test_round_trip(self, grids, coefs) -> None:
        stream = encode_arith([list(c) for c in coefs], grids)
        decoded = arith_decode(stream, grids)
        assert decoded == coefs

    def test_forced_nonzero_when_remaining_equals_slots(self) -> None:
        grid = [BlockGrid(1, 1)]
        # 63 AC coefficients nonzero: at k=1 remaining == slots_left, and the
        # forced flag path triggers for every position.
        block = [4] + [1 if i % 2 else -1 for i in range(1, 64)]
        stream = encode_arith([block], grid)
        assert arith_decode(stream, grid) == [block]

    def test_large_magnitudes_round_trip(self) -> None:
        grid = [BlockGrid(1, 1)]
        block = [0] * 64
        block[0] = 100000
        block[1] = 65535
        block[2] = -12345
        block[63] = 1000
        stream = encode_arith([block], grid)
        assert arith_decode(stream, grid) == [block]

    def test_truncated_or_garbage_stream_faults(self) -> None:
        grids = [BlockGrid(2, 2)]
        with pytest.raises(CorruptError, match="arith stream"):
            arith_decode(b"", grids)
        with pytest.raises(CorruptError, match="arith stream"):
            arith_decode(b"\x00\x00\x00\x00", grids)

    def test_magnitude_over_bound_faults(self) -> None:
        grid = [BlockGrid(1, 1)]
        block = [MAX_MAGNITUDE + 1] + [0] * 63
        stream = encode_arith([block], grid)
        with pytest.raises(CorruptError, match="arith stream"):
            arith_decode(stream, grid)


# ---------------------------------------------------------------------------
# Malformed containers.
# ---------------------------------------------------------------------------


class TestMalformed:
    def test_container_header_errors(self) -> None:
        payload = varint(0) + b"xyz"
        expected = 3
        for blob in [
            b"",
            b"PC",
            b"PCJ",
            b"PCJ9" + b"\x00" * 20,
            b"PCJ1\x00" + b"\x00" * 7,
            b"PCJ2\x00" + b"\x00" * 7,
        ]:
            with pytest.raises(CorruptError):
                decode_precomp_jpeg(blob, expected)
        # PCJ1 mode must be 0
        with pytest.raises(CorruptError, match="container mode"):
            decode_precomp_jpeg(
                wrap_pcj1(payload, expected, mode=1), expected
            )
        # PCJ2/PCJ3 modes 1 and 3 invalid
        for _magic, wrapper in [
            (PRECOMP_JPEG_MAGIC, wrap_pcj2),
            (PRECOMP_JPEG_MAGIC_V3, wrap_pcj3),
        ]:
            for mode in (1, 3, 255):
                with pytest.raises(CorruptError, match="container mode"):
                    decode_precomp_jpeg(wrapper(payload, expected, mode=mode), expected)
        # plaintext_len mismatch
        with pytest.raises(CorruptError, match="plaintext_len"):
            decode_precomp_jpeg(
                wrap_pcj2(payload, expected + 1, mode=0), expected
            )
        # payload_len bound checked before decoding
        bound = 4 * expected + (1 << 20)
        with pytest.raises(CorruptError, match="exceeds bound"):
            decode_precomp_jpeg(
                wrap_pcj2(payload, expected, mode=0, payload_len=bound + 1),
                expected,
            )
        with pytest.raises(CorruptError, match="exceeds bound"):
            decode_precomp_jpeg(
                wrap_pcj3(payload, expected, mode=0, payload_len=bound + 1),
                expected,
            )
        # raw mode body length must equal payload_len
        with pytest.raises(CorruptError, match="payload length"):
            decode_precomp_jpeg(
                wrap_pcj2(payload + b"!", expected, mode=0, payload_len=len(payload)),
                expected,
            )
        with pytest.raises(CorruptError, match="payload length"):
            decode_precomp_jpeg(
                wrap_pcj3(
                    payload + b"!", expected, mode=0, payload_len=len(payload)
                ),
                expected,
            )
        # xz mode output length mismatch
        with pytest.raises(CorruptError, match="does not match"):
            decode_precomp_jpeg(
                wrap_pcj2(
                    payload, expected, mode=2, payload_len=len(payload) + 1
                ),
                expected,
            )

    def test_pcj1_pcj2_candidate_table_errors(self) -> None:
        for _magic, wrapper in [
            (PRECOMP_JPEG_MAGIC_V1, wrap_pcj1),
            (PRECOMP_JPEG_MAGIC, wrap_pcj2),
        ]:
            # n_candidates > 4096
            with pytest.raises(CorruptError, match="candidate count"):
                decode_precomp_jpeg(wrapper(varint(4097), 0), 0)
            # n_candidates > payload.len() + 1
            with pytest.raises(CorruptError, match="candidate count"):
                decode_precomp_jpeg(wrapper(varint(10), 0), 0)
            # soi >= slice_offset and zero slice_len
            for table in [
                varint(1) + varint(5) + varint(5) + varint(1),
                varint(1) + varint(0) + varint(5) + varint(0),
            ]:
                with pytest.raises(CorruptError, match="slice geometry"):
                    decode_precomp_jpeg(wrapper(table, 10), 10)
            # slice past expected length
            table = varint(1) + varint(0) + varint(5) + varint(6)
            with pytest.raises(CorruptError, match="slice past"):
                decode_precomp_jpeg(wrapper(table, 10), 10)
            # slices out of order: two candidates overlapping
            table = (
                varint(2)
                + varint(0) + varint(2) + varint(5)
                + varint(0) + varint(6) + varint(1)
            )
            with pytest.raises(CorruptError, match="slices out of order"):
                decode_precomp_jpeg(wrapper(table, 20), 20)

    def test_pcj3_candidate_table_errors(self) -> None:
        cases = [
            varint(0),  # zero candidates
            varint(4097),  # too many candidates
            varint(1) + b"\x02" + varint(0) + varint(1) + varint(1) + varint(1),  # kind 2
            varint(1) + b"\x00" + varint(0) + varint(2) + varint(1) + varint(1),
            #                                    ^ kind 0 with two slices
            varint(1) + b"\x01" + varint(0) + varint(0),  # n_slices 0
            varint(1) + b"\x01" + varint(0) + varint(4097),  # n_slices too big
            # slices out of order inside a progressive candidate
            varint(1) + b"\x01" + varint(0) + varint(2)
            + varint(10) + varint(5) + varint(12) + varint(1),
        ]
        for payload in cases:
            with pytest.raises(CorruptError):
                decode_precomp_jpeg(wrap_pcj3(payload, 20), 20)
        # candidates out of order: soi decreases
        table = (
            varint(2)
            + b"\x01" + varint(5) + varint(1) + varint(10) + varint(1)
            + b"\x01" + varint(3) + varint(1) + varint(12) + varint(1)
        )
        with pytest.raises(CorruptError, match="out of order"):
            decode_precomp_jpeg(wrap_pcj3(table, 20), 20)
        # candidate overlaps the previous slice: soi < previous slice end
        table = (
            varint(2)
            + b"\x01" + varint(0) + varint(1) + varint(10) + varint(5)
            + b"\x01" + varint(12) + varint(1) + varint(16) + varint(1)
        )
        with pytest.raises(CorruptError, match="overlaps previous slice"):
            decode_precomp_jpeg(wrap_pcj3(table, 20), 20)
        # slice geometry: soi >= off; zero-length slice
        for tab in [
            varint(1) + b"\x01" + varint(5) + varint(1) + varint(5) + varint(1),
            varint(1) + b"\x01" + varint(0) + varint(1) + varint(5) + varint(0),
        ]:
            with pytest.raises(CorruptError, match="slice geometry"):
                decode_precomp_jpeg(wrap_pcj3(tab, 10), 10)
        # slice past expected
        tab = varint(1) + b"\x01" + varint(0) + varint(1) + varint(5) + varint(6)
        with pytest.raises(CorruptError, match="slice past"):
            decode_precomp_jpeg(wrap_pcj3(tab, 10), 10)

    def test_skeleton_errors(self) -> None:
        # PCJ2/PCJ3 invalid skeleton codec
        for wrapper in (wrap_pcj2, wrap_pcj3):
            if wrapper is wrap_pcj2:
                payload = varint(0) + b"\x02" + varint(0)
            else:
                payload = (
                    varint(1)
                    + b"\x01" + varint(0) + varint(1) + varint(5) + varint(1)
                    + b"\x02" + varint(0)
                )
            with pytest.raises(CorruptError, match="skeleton codec"):
                decode_precomp_jpeg(wrapper(payload, 10), 10)
        # raw skeleton length mismatch
        payload = varint(0) + b"\x00" + varint(3) + b"abcdef"
        with pytest.raises(CorruptError, match="skeleton size"):
            decode_precomp_jpeg(wrap_pcj2(payload, 5), 5)
        # xz skeleton wrong decoded length
        stored = xz(b"abcdef")
        payload = varint(0) + b"\x01" + varint(len(stored)) + stored
        with pytest.raises(CorruptError, match=r"exceeds expected_len|does not match"):
            decode_precomp_jpeg(wrap_pcj2(payload, 5), 5)
        # xz skeleton corrupt
        payload = varint(0) + b"\x01" + varint(3) + b"junk"
        with pytest.raises(CorruptError):
            decode_precomp_jpeg(wrap_pcj2(payload, 5), 5)
        # truncated skeleton fields
        with pytest.raises(CorruptError):
            decode_precomp_jpeg(wrap_pcj2(varint(0) + b"\x00", 5), 5)

    def test_pcj1_plane_errors(self) -> None:
        synth = synth_baseline(16, 8, [(1, 1, 1)], [make_coefs(2, seed=15)])
        good = build_pcj1_payload(synth)

        # trailing payload bytes
        with pytest.raises(CorruptError, match="trailing"):
            decode_precomp_jpeg(
                wrap_pcj1(good + b"\x00", len(synth.plaintext)),
                len(synth.plaintext),
            )
        # n_segments mismatch: mutate the segment-count varint. Its position
        # is after table + skeleton; compute it from the payload builder.
        off = synth.entropy_start
        length = len(synth.entropy)
        table_len = len(
            varint(1) + varint(0) + varint(off) + varint(length)
        )
        skel_len = len(synth.plaintext) - length
        seg_pos = table_len + skel_len
        bad = bytearray(good)
        assert bad[seg_pos] == synth.geo.n_segments
        bad[seg_pos] = synth.geo.n_segments + 1
        with pytest.raises(CorruptError, match="segment count"):
            decode_precomp_jpeg(
                wrap_pcj1(bytes(bad), len(synth.plaintext)),
                len(synth.plaintext),
            )
        # pad bits > 7: first pad byte follows the segment count
        bad = bytearray(good)
        bad[seg_pos + 1] = 8
        with pytest.raises(CorruptError, match="pad bits"):
            decode_precomp_jpeg(
                wrap_pcj1(bytes(bad), len(synth.plaintext)),
                len(synth.plaintext),
            )

        # n_nz > blocks: first plane byte is n_nz for k=0
        plane_pos = seg_pos + 1 + 2 * synth.geo.n_segments
        bad = bytearray(good)
        bad[plane_pos : plane_pos + 1] = varint(3)  # blocks = 2
        with pytest.raises(CorruptError, match="nonzero count"):
            decode_precomp_jpeg(
                wrap_pcj1(bytes(bad), len(synth.plaintext)),
                len(synth.plaintext),
            )

        # build a payload whose coefficient planes are empty (all zeros)
        zero_payload = build_pcj1_payload(
            synth, coefs=[[0] * (2 * 64)]
        )
        # zero run past blocks: k=0 n_nz=1 sparse then run=5 (blocks=2)
        seg_pos_z = seg_pos
        plane_pos_z = seg_pos_z + 1 + 2 * synth.geo.n_segments
        bad = bytearray(zero_payload)
        # varint(1), varint(5), zigzag(1)
        insert = varint(1) + varint(5) + zigzag_varint(1)
        bad = bad[:plane_pos_z] + insert + bad[plane_pos_z + 1 :]
        with pytest.raises(CorruptError, match="zero run past blocks"):
            decode_precomp_jpeg(
                wrap_pcj1(bytes(bad), len(synth.plaintext)),
                len(synth.plaintext),
            )
        # zigzag varint above u32: n_nz=blocks dense with value 2^32
        insert = varint(2) + varint(1 << 32) + varint(0)
        bad = zero_payload[:plane_pos_z] + insert + zero_payload[plane_pos_z + 1 :]
        with pytest.raises(CorruptError, match="coefficient out of range"):
            decode_precomp_jpeg(
                wrap_pcj1(bytes(bad), len(synth.plaintext)),
                len(synth.plaintext),
            )

    def test_pcj1_reencoded_scan_length_mismatch(self) -> None:
        synth = synth_baseline(16, 8, [(1, 1, 1)], [make_coefs(2, seed=16)])
        off = synth.entropy_start
        length = len(synth.entropy)
        planes = build_planes(synth, synth.coefs)
        rest = (
            varint(synth.geo.n_segments)
            + b"".join(bytes([pb, pv]) for pb, pv in synth.pads)
            + planes
        )
        # Declared slice length is one byte longer than the rebuilt scan;
        # skeleton has one extra byte so its length matches skeleton_len.
        bad_skeleton = synth.prefix + b"\x00"
        payload = (
            varint(1) + varint(0) + varint(off) + varint(length + 1)
            + bad_skeleton
            + rest
        )
        expected = len(synth.plaintext)
        with pytest.raises(CorruptError, match="re-encoded scan"):
            decode_precomp_jpeg(wrap_pcj1(payload, expected), expected)

    def test_header_reparse_errors(self) -> None:
        # skeleton at candidate SOI is not a JPEG
        expected = 11
        skeleton = b"not-a-jpeg"
        payload = (
            varint(1) + varint(0) + varint(10) + varint(1)
            + skeleton + varint(1) + b"\x00\x00"
        )
        with pytest.raises(CorruptError, match="header reparse"):
            decode_precomp_jpeg(wrap_pcj1(payload, expected), expected)
        # header replay ends off the recorded slice offset
        synth = synth_baseline(16, 8, [(1, 1, 1)], [make_coefs(2, seed=17)])
        off = synth.entropy_start
        length = len(synth.entropy)
        bad_off = off + 1
        bad_skeleton = synth.prefix + b"\x00"
        planes = build_planes(synth, synth.coefs)
        rest = (
            varint(synth.geo.n_segments)
            + b"".join(bytes([pb, pv]) for pb, pv in synth.pads)
            + planes
        )
        payload = (
            varint(1) + varint(0) + varint(bad_off) + varint(length)
            + bad_skeleton
            + rest
        )
        expected = len(synth.plaintext)
        with pytest.raises(CorruptError, match="ends off slice"):
            decode_precomp_jpeg(wrap_pcj1(payload, expected), expected)

    def test_pcj2_arith_and_pad_errors(self) -> None:
        synth = synth_baseline(
            32, 8, [(1, 1, 1)], [make_coefs(4, seed=18)], restart_interval=1
        )
        # empty arithmetic stream faults
        payload = build_pcj2_payload(synth, arith=b"")
        with pytest.raises(CorruptError, match="arith stream"):
            decode_precomp_jpeg(
                wrap_pcj2(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # truncated arithmetic stream faults
        full_arith = encode_arith(*grid_coefs_from_scan(synth)[::-1])
        payload = build_pcj2_payload(synth, arith=full_arith[:2])
        with pytest.raises(CorruptError):
            decode_precomp_jpeg(
                wrap_pcj2(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # n_segments mismatch
        payload = build_pcj2_payload(
            synth, n_segments=synth.geo.n_segments + 1
        )
        with pytest.raises(CorruptError, match="segment count"):
            decode_precomp_jpeg(
                wrap_pcj2(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # pad bits > 7
        bad_pads = [(8, 0), *list(synth.pads[1:])]
        payload = build_pcj2_payload(synth, pads=bad_pads)
        with pytest.raises(CorruptError, match="pad bits"):
            decode_precomp_jpeg(
                wrap_pcj2(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # wrong pad count (pad_bits != free bits)
        bad_pads = [((synth.pads[0][0] + 1) % 8, 0), *list(synth.pads[1:])]
        payload = build_pcj2_payload(synth, pads=bad_pads)
        with pytest.raises(CorruptError, match="pad"):
            decode_precomp_jpeg(
                wrap_pcj2(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # pad value out of range when pad_bits > 0
        first_pb = synth.pads[0][0]
        if first_pb > 0:
            bad_pads = [(first_pb, 1 << first_pb), *list(synth.pads[1:])]
            payload = build_pcj2_payload(synth, pads=bad_pads)
            with pytest.raises(CorruptError, match="pad value"):
                decode_precomp_jpeg(
                    wrap_pcj2(payload, len(synth.plaintext)),
                    len(synth.plaintext),
                )
        # trailing payload bytes
        payload = build_pcj2_payload(synth) + b"\x00"
        with pytest.raises(CorruptError, match="trailing payload"):
            decode_precomp_jpeg(
                wrap_pcj2(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )

    def test_pcj2_truncated_arith_stream_with_vector(self) -> None:
        table, _sk_codec, sk_stored, rest = unpack_pcj2(cv.C5_CONTAINER[13:])
        # parse rest: n_segments, pads, arith_len, arith
        rc = ByteCursor(rest)
        nseg = rc.read_varint_usize("nseg")
        for _ in range(nseg):
            rc.read_u8("pb")
            rc.read_u8("pv")
        al = rc.read_varint_usize("al")
        arith = bytes(rc.take(al, "arith"))
        assert rc.remaining() == 0
        skeleton = lzma.decompress(sk_stored, format=lzma.FORMAT_XZ)
        rest_bad = (
            varint(nseg)
            + b"\x00\x00" * nseg
            + varint(1)
            + arith[:1]
        )
        payload = (
            pack_pcj2_table(table)
            + b"\x00"
            + varint(len(skeleton))
            + skeleton
            + rest_bad
        )
        with pytest.raises(CorruptError):
            decode_precomp_jpeg(
                wrap_pcj2(payload, len(cv.C5_PLAINTEXT)),
                len(cv.C5_PLAINTEXT),
            )

    def test_pcj3_pad_and_arith_errors(self) -> None:
        synth = synth_baseline(
            32, 8, [(1, 1, 1)], [make_coefs(4, seed=19)], restart_interval=1
        )
        # pad count zero is invalid in PCJ3
        payload = build_pcj3_baseline_payload(synth, pad_count_override=0)
        with pytest.raises(CorruptError, match="segment count"):
            decode_precomp_jpeg(
                wrap_pcj3(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # pad bits > 7
        bad_pads = [(8, 0), *list(synth.pads[1:])]
        payload = build_pcj3_baseline_payload(synth, pads=bad_pads)
        with pytest.raises(CorruptError, match="pad bits"):
            decode_precomp_jpeg(
                wrap_pcj3(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # empty arithmetic stream
        payload = build_pcj3_baseline_payload(synth, arith=b"")
        with pytest.raises(CorruptError, match="arith stream"):
            decode_precomp_jpeg(
                wrap_pcj3(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )
        # trailing payload bytes
        payload = build_pcj3_baseline_payload(synth) + b"\x00"
        with pytest.raises(CorruptError, match="trailing payload"):
            decode_precomp_jpeg(
                wrap_pcj3(payload, len(synth.plaintext)),
                len(synth.plaintext),
            )

    def test_pcj3_progressive_vector_mutations(self) -> None:
        cands, _sk_codec, sk_stored, rest = unpack_pcj3(cv.C6_CONTAINER[13:])
        skeleton = lzma.decompress(sk_stored, format=lzma.FORMAT_XZ)
        table = pack_pcj3_table(cands)
        skel_part = b"\x00" + varint(len(skeleton)) + skeleton
        rc = ByteCursor(rest)
        al = rc.read_varint_usize("al")
        arith = bytes(rc.take(al, "arith"))
        pads_bytes = bytes(rc.rest())
        expected = len(cv.C6_PLAINTEXT)

        def wrap(rest_bytes: bytes) -> bytes:
            return wrap_pcj3(table + skel_part + rest_bytes, expected)

        # empty arithmetic stream -> arith fault
        bad = varint(0) + pads_bytes
        with pytest.raises(CorruptError, match="arith stream"):
            decode_precomp_jpeg(wrap(bad), expected)
        # truncated arithmetic stream -> fault or re-encode mismatch
        bad = varint(2) + arith[:2] + pads_bytes
        with pytest.raises(CorruptError):
            decode_precomp_jpeg(wrap(bad), expected)
        # first pad record count zero
        zero_pads = b"\x00" + pads_bytes[1:]
        bad = varint(al) + arith + zero_pads
        with pytest.raises(CorruptError, match="segment count"):
            decode_precomp_jpeg(wrap(bad), expected)
        # pad bits 8 in the first record
        # first record is: varint(1), pb, pv
        assert pads_bytes[0] == 1
        bad_pads = pads_bytes[:1] + bytes([8, 0]) + pads_bytes[3:]
        bad = varint(al) + arith + bad_pads
        with pytest.raises(CorruptError, match="pad bits"):
            decode_precomp_jpeg(wrap(bad), expected)
        # missing pads entirely (arith only)
        bad = varint(al) + arith
        with pytest.raises(CorruptError):
            decode_precomp_jpeg(wrap(bad), expected)
        # trailing payload byte
        with pytest.raises(CorruptError, match="trailing payload"):
            decode_precomp_jpeg(
                wrap(varint(al) + arith + pads_bytes + b"\x00"), expected
            )

    def test_block_count_budget_checked_before_allocation(self) -> None:
        # Huge frame dimensions with a small slice: the decoders reject on
        # the block-count budget before allocating coefficient grids.
        prefix = build_prefix(65535, 65535, [(1, 1, 1)])
        off = len(prefix)
        expected = off + 1
        # PCJ2 candidate with slice_len 1: budget is 1*4 + 64 = 68 blocks,
        # but the frame needs 8192 * 8192 blocks.
        payload = (
            varint(1) + varint(0) + varint(off) + varint(1)
            + b"\x00" + varint(off) + prefix
            + varint(1) + b"\x00\x00" + varint(0)
        )
        with pytest.raises(CorruptError, match="block count exceeds"):
            decode_precomp_jpeg(wrap_pcj2(payload, expected), expected)
        # PCJ3 kind 0 candidate: budget is min(16*len + 64KiB, 2M).
        payload = (
            varint(1) + b"\x00" + varint(0) + varint(1)
            + varint(off) + varint(1)
            + b"\x00" + varint(off) + prefix
            + varint(0) + varint(0)
        )
        with pytest.raises(CorruptError, match="block count exceeds"):
            decode_precomp_jpeg(wrap_pcj3(payload, expected), expected)
        # sanity: budget helper agrees the frame is far over budget
        assert block_budget(expected) < 8192 * 8192

    def test_dictionary_and_prefix_rejected(self) -> None:
        container = cv.C5_CONTAINER
        n = len(cv.C5_PLAINTEXT)
        with pytest.raises(CorruptError, match="dictionary"):
            decompress(CODEC_PRECOMP_JPEG, container, n, dictionary=b"d")
        with pytest.raises(CorruptError, match="prefix view"):
            decompress(CODEC_PRECOMP_JPEG, container, n, prefix_view=b"p")
