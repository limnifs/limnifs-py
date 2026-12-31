"""``precomp-jpeg`` decoder (codec ``0x37``, spec bit-level/62).

Decodes ``PCJ1`` (legacy zigzag-varint coefficient planes), ``PCJ2``
(baseline context-modelled arithmetic stream) and ``PCJ3`` (additive
progressive SOF2 container) back to the exact original JPEG bytes.

The payload carries a candidate table (SOI + entropy-coded slice offsets)
and the skeleton (all non-entropy bytes). Each candidate's scan header is
re-parsed from the rebuilt prefix; coefficients are recovered from the
payload (zigzag planes for PCJ1, arithmetic grids for PCJ2/PCJ3) and the
original entropy bytes are rebuilt bit-exactly (baseline entropy
re-encoder here, canonical progressive scan re-encoder in
:mod:`limnifs.precomp_jpeg_prog`).
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.error import CorruptError
from limnifs.precomp_common import (
    CONTAINER_HEADER_LEN,
    MODE_TRANSFORMED,
    ByteCursor,
    CanonicalEncoder,
    FrameComp,
    MsbBitWriter,
    ScanComp,
    decode_xz_container,
    magnitude,
    max_payload_len,
    read_u16_be,
)
from limnifs.precomp_jpeg_arith import BlockGrid
from limnifs.precomp_jpeg_arith import decode as arith_decode
from limnifs.precomp_jpeg_prog import (
    block_budget,
    encode_scan,
    grids_for,
    parse_scan_at,
)
from limnifs.xz import xz_decompress_bounded

PRECOMP_JPEG_MAGIC = b"PCJ2"
PRECOMP_JPEG_MAGIC_V1 = b"PCJ1"
PRECOMP_JPEG_MAGIC_V3 = b"PCJ3"
MODE_PCJ2_RAW = 0
MODE_PCJ2_XZ = 2
MAX_CANDIDATES = 4096
MAX_MARKERS = 100_000
U32_MAX = 0xFFFF_FFFF
U64_MAX = 0xFFFF_FFFF_FFFF_FFFF


def corrupt(reason: str) -> CorruptError:
    return CorruptError(reason)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _byte(buf: bytes | bytearray | memoryview, i: int) -> int | None:
    if i < 0 or i >= len(buf):
        return None
    return buf[i]


@dataclass(frozen=True, slots=True)
class ScanHeader:
    frame_width: int
    frame_height: int
    frame_comps: tuple[FrameComp, ...]
    scan_comps: tuple[ScanComp, ...]
    dc_lens: tuple[list[int] | None, ...]
    ac_lens: tuple[list[int] | None, ...]
    restart_interval: int
    entropy_start: int


def parse_dht_segment(
    seg: bytes | bytearray | memoryview,
    dc_lens: list[list[int] | None],
    ac_lens: list[list[int] | None],
) -> None:
    """Parse a DHT segment body into per-table symbol code lengths."""
    pos = 0
    while pos < len(seg):
        tcth = seg[pos]
        pos += 1
        table_class = tcth >> 4
        table_id = tcth & 0x0F
        if table_class > 1 or table_id > 3:
            raise corrupt("precomp-jpeg: DHT table class/id out of range")
        if pos + 16 > len(seg):
            raise corrupt("precomp-jpeg: truncated DHT counts")
        counts = seg[pos : pos + 16]
        pos += 16
        total = sum(counts)
        if total == 0 or total > 256:
            raise corrupt("precomp-jpeg: DHT symbol count out of range")
        if pos + total > len(seg):
            raise corrupt("precomp-jpeg: truncated DHT symbols")
        symbols = seg[pos : pos + total]
        pos += total
        lens = [0] * 256
        si = 0
        for li, count in enumerate(counts):
            length = li + 1
            prev = -1
            for _ in range(count):
                sym = symbols[si]
                si += 1
                if sym <= prev or lens[sym] != 0:
                    raise corrupt("precomp-jpeg: DHT symbols not canonical")
                prev = sym
                lens[sym] = length
        max_sym = max(symbols)
        lens = lens[: max_sym + 1]
        if table_class == 0:
            dc_lens[table_id] = lens
        else:
            ac_lens[table_id] = lens


def parse_headers(
    buf: bytes | bytearray | memoryview, start: int, base: int
) -> ScanHeader:
    """Parse markers from ``buf[start..]`` (SOI) up to the first SOS."""
    if buf[start : start + 2] != b"\xff\xd8":
        raise corrupt("precomp-jpeg: missing SOI")
    pos = start + 2
    frame_comps: list[FrameComp] | None = None
    frame_width = 0
    frame_height = 0
    dc_lens: list[list[int] | None] = [None, None, None, None]
    ac_lens: list[list[int] | None] = [None, None, None, None]
    restart_interval = 0
    for _ in range(MAX_MARKERS):
        if _byte(buf, pos) != 0xFF:
            raise corrupt("precomp-jpeg: expected marker")
        while _byte(buf, pos) == 0xFF and _byte(buf, pos + 1) == 0xFF:
            pos += 1
        code = _byte(buf, pos + 1)
        if code is None:
            raise corrupt("precomp-jpeg: truncated marker")
        pos += 2
        if code == 0xD8:
            raise corrupt("precomp-jpeg: duplicate SOI")
        if code == 0xD9:
            raise corrupt("precomp-jpeg: EOI before scan")
        if code == 0x01 or 0xD0 <= code <= 0xD7:
            continue
        if code == 0xDA:
            if frame_comps is None:
                raise corrupt("precomp-jpeg: SOS before SOF")
            seg_len = read_u16_be(buf, pos, "SOS length")
            if seg_len < 6:
                raise corrupt("precomp-jpeg: SOS length too short")
            if pos + seg_len > len(buf):
                raise corrupt("precomp-jpeg: truncated SOS")
            seg = buf[pos + 2 : pos + seg_len]
            ns = seg[0]
            if ns == 0:
                raise corrupt("precomp-jpeg: empty scan")
            if len(seg) != 1 + ns * 2 + 3:
                raise corrupt("precomp-jpeg: SOS length mismatch")
            scan_comps: list[ScanComp] = []
            for i in range(ns):
                cs = seg[1 + i * 2]
                tdta = seg[2 + i * 2]
                frame_idx = None
                for idx, comp in enumerate(frame_comps):
                    if comp.id == cs:
                        frame_idx = idx
                        break
                if frame_idx is None:
                    raise corrupt("precomp-jpeg: scan component not in SOF")
                dc_tab = tdta >> 4
                ac_tab = tdta & 0x0F
                if dc_tab > 3 or ac_tab > 3:
                    raise corrupt("precomp-jpeg: scan table id out of range")
                scan_comps.append(ScanComp(frame_idx, dc_tab, ac_tab))
            ss = seg[1 + ns * 2]
            se = seg[2 + ns * 2]
            ahal = seg[3 + ns * 2]
            if ss != 0 or se != 63 or ahal != 0:
                raise corrupt(
                    "precomp-jpeg: only baseline sequential scans are supported"
                )
            entropy_start = pos + seg_len
            if entropy_start > len(buf):
                raise corrupt("precomp-jpeg: SOS past buffer end")
            return ScanHeader(
                frame_width,
                frame_height,
                tuple(frame_comps),
                tuple(scan_comps),
                tuple(dc_lens),
                tuple(ac_lens),
                restart_interval,
                base + entropy_start,
            )
        if code in (0xC0, 0xC1):
            seg_len = read_u16_be(buf, pos, "SOF length")
            if seg_len < 8:
                raise corrupt("precomp-jpeg: SOF length too short")
            if pos + seg_len > len(buf):
                raise corrupt("precomp-jpeg: truncated SOF")
            seg = buf[pos + 2 : pos + seg_len]
            precision = seg[0]
            if precision != 8:
                raise corrupt(
                    "precomp-jpeg: only 8-bit precision is supported"
                )
            frame_height = (seg[1] << 8) | seg[2]
            frame_width = (seg[3] << 8) | seg[4]
            nf = seg[5]
            if nf == 0 or nf > 4 or len(seg) != 6 + nf * 3:
                raise corrupt("precomp-jpeg: bad SOF component count")
            if frame_width == 0 or frame_height == 0:
                raise corrupt("precomp-jpeg: zero frame dimension")
            comps: list[FrameComp] = []
            for i in range(nf):
                cid = seg[6 + i * 3]
                hv = seg[7 + i * 3]
                h = hv >> 4
                v = hv & 0x0F
                if not 1 <= h <= 4 or not 1 <= v <= 4:
                    raise corrupt("precomp-jpeg: sampling factor out of range")
                if any(c.id == cid for c in comps):
                    raise corrupt("precomp-jpeg: duplicate component id")
                comps.append(FrameComp(cid, h, v))
            frame_comps = comps
            pos += seg_len
            continue
        if code == 0xC4:
            seg_len = read_u16_be(buf, pos, "DHT length")
            if seg_len < 2:
                raise corrupt("precomp-jpeg: DHT length too short")
            if pos + seg_len > len(buf):
                raise corrupt("precomp-jpeg: truncated DHT")
            seg = buf[pos + 2 : pos + seg_len]
            parse_dht_segment(seg, dc_lens, ac_lens)
            pos += seg_len
            continue
        if code == 0xC2 or code == 0xC3 or 0xC5 <= code <= 0xCF:
            raise corrupt(
                f"precomp-jpeg: unsupported SOF marker 0x{code:02X}"
            )
        if code == 0xDD:
            seg_len = read_u16_be(buf, pos, "DRI length")
            if seg_len != 4:
                raise corrupt("precomp-jpeg: DRI length")
            restart_interval = read_u16_be(buf, pos + 2, "DRI interval")
            pos += seg_len
            continue
        if (
            code in (0xDB, 0xDC, 0xDE, 0xDF, 0xFE)
            or 0xE0 <= code <= 0xEF
        ):
            seg_len = read_u16_be(buf, pos, "marker segment length")
            if seg_len < 2:
                raise corrupt("precomp-jpeg: segment length too short")
            if pos + seg_len > len(buf):
                raise corrupt("precomp-jpeg: segment past buffer end")
            pos += seg_len
            continue
        raise corrupt(f"precomp-jpeg: unknown marker 0x{code:02X}")
    raise corrupt("precomp-jpeg: marker limit exceeded")


@dataclass(frozen=True, slots=True)
class Geometry:
    total_mcus: int
    blocks_per_mcu: tuple[int, ...]
    block_counts: tuple[int, ...]
    restart_interval: int
    n_segments: int
    interleaved: bool
    mcu_cols: int
    mcu_rows: int


def derive_geometry(header: ScanHeader) -> Geometry:
    ns = len(header.scan_comps)
    if not header.frame_comps:
        raise corrupt("precomp-jpeg: empty frame")
    max_h = max(c.h for c in header.frame_comps)
    max_v = max(c.v for c in header.frame_comps)
    blocks_per_mcu: list[int] = []
    block_counts: list[int] = []
    mcu_cols = 0
    mcu_rows = 0
    if ns > 1:
        mcu_cols = _div_ceil(header.frame_width, 8 * max_h)
        mcu_rows = _div_ceil(header.frame_height, 8 * max_v)
        total_mcus = mcu_cols * mcu_rows
        if total_mcus > U64_MAX:
            raise corrupt("precomp-jpeg: MCU count overflow")
        interleaved = True
    else:
        total_mcus = 0
        interleaved = False
    for sc in header.scan_comps:
        comp = header.frame_comps[sc.frame_idx]
        if interleaved:
            per = comp.h * comp.v
            blocks_per_mcu.append(per)
            count = total_mcus * per
            if count > U64_MAX:
                raise corrupt("precomp-jpeg: block count overflow")
            block_counts.append(count)
        else:
            comp_w = _div_ceil(header.frame_width * comp.h, max_h)
            comp_h = _div_ceil(header.frame_height * comp.v, max_v)
            bx = _div_ceil(comp_w, 8)
            by = _div_ceil(comp_h, 8)
            count = bx * by
            if count > U64_MAX:
                raise corrupt("precomp-jpeg: block count overflow")
            blocks_per_mcu.append(1)
            block_counts.append(count)
    if not interleaved:
        total_mcus = block_counts[0] if block_counts else 0
    restart_interval = header.restart_interval
    if restart_interval > 0 and total_mcus > 0:
        n_segments = _div_ceil(total_mcus, restart_interval)
    else:
        n_segments = 1
    return Geometry(
        total_mcus,
        tuple(blocks_per_mcu),
        tuple(block_counts),
        restart_interval,
        n_segments,
        interleaved,
        mcu_cols,
        mcu_rows,
    )


class CompGrid:
    __slots__ = ("grid", "h_blocks", "interleaved", "mcu_cols", "v_blocks")

    def __init__(
        self,
        grid: BlockGrid,
        interleaved: bool,
        mcu_cols: int,
        h_blocks: int,
        v_blocks: int,
    ) -> None:
        self.grid = grid
        self.interleaved = interleaved
        self.mcu_cols = mcu_cols
        self.h_blocks = h_blocks
        self.v_blocks = v_blocks

    def blocks_per_mcu(self) -> int:
        return self.h_blocks * self.v_blocks

    def scan_to_grid(self, scan_idx: int) -> int:
        if not self.interleaved:
            return scan_idx
        per = self.blocks_per_mcu()
        mcu = scan_idx // per
        rem = scan_idx % per
        by = rem // self.h_blocks
        bx = rem % self.h_blocks
        r = mcu // self.mcu_cols
        c = mcu % self.mcu_cols
        return (
            (r * self.v_blocks + by) * self.grid.w
            + c * self.h_blocks
            + bx
        )

    def grid_to_scan(self, grid_idx: int) -> int:
        if not self.interleaved:
            return grid_idx
        row = grid_idx // self.grid.w
        col = grid_idx % self.grid.w
        r = row // self.v_blocks
        by = row % self.v_blocks
        c = col // self.h_blocks
        bx = col % self.h_blocks
        return (
            (r * self.mcu_cols + c) * self.blocks_per_mcu()
            + by * self.h_blocks
            + bx
        )


def component_grids(header: ScanHeader, geo: Geometry) -> list[CompGrid]:
    max_h = max(c.h for c in header.frame_comps)
    max_v = max(c.v for c in header.frame_comps)
    out: list[CompGrid] = []
    for si, sc in enumerate(header.scan_comps):
        comp = header.frame_comps[sc.frame_idx]
        if geo.interleaved:
            w = geo.mcu_cols * comp.h
            h = geo.mcu_rows * comp.v
            cg = CompGrid(
                BlockGrid(w, h), True, geo.mcu_cols, comp.h, comp.v
            )
        else:
            comp_w = _div_ceil(header.frame_width * comp.h, max_h)
            comp_h = _div_ceil(header.frame_height * comp.v, max_v)
            cg = CompGrid(
                BlockGrid(_div_ceil(comp_w, 8), _div_ceil(comp_h, 8)),
                False,
                0,
                1,
                1,
            )
        blocks = cg.grid.w * cg.grid.h
        if blocks != geo.block_counts[si]:
            raise corrupt("precomp-jpeg: block grid does not match geometry")
        seen = [False] * blocks
        for s in range(blocks):
            g = cg.scan_to_grid(s)
            if g < 0 or g >= blocks or seen[g]:
                raise corrupt("precomp-jpeg: block grid map is not a bijection")
            seen[g] = True
        for g in range(blocks):
            if cg.grid_to_scan(g) < 0 or cg.grid_to_scan(g) >= blocks:
                raise corrupt("precomp-jpeg: block grid map is not a bijection")
        out.append(cg)
    return out


def encode_entropy(
    header: ScanHeader,
    geo: Geometry,
    coefs: list[list[int]],
    pads: list[tuple[int, int]],
) -> bytes:
    """Re-encode one baseline entropy segment from coefficient planes."""
    ns = len(header.scan_comps)
    dc_enc: list[CanonicalEncoder] = []
    ac_enc: list[CanonicalEncoder] = []
    for sc in header.scan_comps:
        dc_lens = header.dc_lens[sc.dc_tab]
        if dc_lens is None:
            raise corrupt("precomp-jpeg: missing DC Huffman table")
        ac_lens = header.ac_lens[sc.ac_tab]
        if ac_lens is None:
            raise corrupt("precomp-jpeg: missing AC Huffman table")
        dc_enc.append(CanonicalEncoder(dc_lens, 16, "jpeg dc"))
        ac_enc.append(CanonicalEncoder(ac_lens, 16, "jpeg ac"))
    if len(pads) != geo.n_segments:
        raise corrupt("precomp-jpeg: pad record count mismatch")
    bw = MsbBitWriter()
    dc_pred = [0] * ns
    seg_idx = 0
    block_idx = [0] * ns
    for mcu in range(geo.total_mcus):
        if (
            geo.restart_interval > 0
            and mcu > 0
            and mcu % geo.restart_interval == 0
        ):
            pb, pv = pads[seg_idx]
            bw.flush_with_pad(pb, pv)
            bw.push_marker(0xD0 + (seg_idx % 8))
            seg_idx += 1
            for i in range(ns):
                dc_pred[i] = 0
        for si in range(ns):
            per = geo.blocks_per_mcu[si]
            for _ in range(per):
                b = block_idx[si]
                if (b + 1) * 64 > len(coefs[si]):
                    raise corrupt("precomp-jpeg: coefficient plane short")
                block = coefs[si][b * 64 : b * 64 + 64]
                block_idx[si] = b + 1
                diff = block[0] - dc_pred[si]
                dc_pred[si] = block[0]
                size, bits = magnitude(diff)
                if size > 15:
                    raise corrupt("precomp-jpeg: DC category too large")
                dc_enc[si].write_msb(bw, size, "jpeg dc")
                if size > 0:
                    bw.write_bits_msb(bits, size)
                run = 0
                k = 1
                while k < 64:
                    v = block[k]
                    if v == 0:
                        run += 1
                        k += 1
                        continue
                    while run >= 16:
                        ac_enc[si].write_msb(bw, 0xF0, "jpeg ac zrl")
                        run -= 16
                    size, bits = magnitude(v)
                    if size > 15:
                        raise corrupt("precomp-jpeg: AC category too large")
                    sym = (run << 4) | size
                    ac_enc[si].write_msb(bw, sym, "jpeg ac")
                    bw.write_bits_msb(bits, size)
                    run = 0
                    k += 1
                if run > 0:
                    ac_enc[si].write_msb(bw, 0x00, "jpeg ac eob")
    if seg_idx >= len(pads):
        raise corrupt("precomp-jpeg: pad record count mismatch")
    pb, pv = pads[seg_idx]
    bw.flush_with_pad(pb, pv)
    return bw.into_bytes()


def read_zigzag(c: ByteCursor, what: str) -> int:
    zz = c.read_varint(what)
    if zz > U32_MAX:
        raise corrupt(f"precomp-jpeg: {what} out of range")
    return (zz >> 1) ^ -(zz & 1)


def _read_pad_records(mc: ByteCursor, max_segments: int) -> list[tuple[int, int]]:
    n = mc.read_varint_usize("jpeg segment count")
    if n == 0 or n > max_segments:
        raise corrupt("precomp-jpeg: segment count out of range")
    pads: list[tuple[int, int]] = []
    for _ in range(n):
        pb = mc.read_u8("jpeg pad bits")
        pv = mc.read_u8("jpeg pad value")
        if pb > 7:
            raise corrupt("precomp-jpeg: pad bits > 7")
        pads.append((pb, pv))
    return pads


def _decode_skeleton(
    c: ByteCursor, skeleton_len: int
) -> tuple[bytes, bytes]:
    sk_codec = c.read_u8("jpeg skeleton codec")
    sk_stored_len = c.read_varint_usize("jpeg skeleton length")
    sk_stored = bytes(c.take(sk_stored_len, "jpeg skeleton"))
    if sk_codec == 0:
        if len(sk_stored) != skeleton_len:
            raise corrupt("precomp-jpeg: skeleton size mismatch")
        skeleton = sk_stored
    elif sk_codec == 1:
        skeleton = xz_decompress_bounded(sk_stored, skeleton_len)
    else:
        raise corrupt("precomp-jpeg: unknown skeleton codec")
    if len(skeleton) != skeleton_len:
        raise corrupt("precomp-jpeg: decoded skeleton size mismatch")
    return skeleton, bytes(c.rest())


def _decode_candidate_table_v1_v2(
    c: ByteCursor, payload_len: int, expected_len: int
) -> tuple[list[tuple[int, int, int]], int]:
    n_cand = c.read_varint_usize("jpeg candidate count")
    if n_cand > MAX_CANDIDATES or n_cand > payload_len + 1:
        raise corrupt("precomp-jpeg: candidate count out of range")
    table: list[tuple[int, int, int]] = []
    slice_total = 0
    for _ in range(n_cand):
        soi = c.read_varint_usize("jpeg soi offset")
        off = c.read_varint_usize("jpeg slice offset")
        length = c.read_varint_usize("jpeg slice len")
        if length == 0 or soi >= off:
            raise corrupt("precomp-jpeg: bad slice geometry")
        end = off + length
        if end > U64_MAX:
            raise corrupt("precomp-jpeg: slice overflow")
        if end > expected_len:
            raise corrupt("precomp-jpeg: slice past expected length")
        if table:
            _psoi, p_off, p_len = table[-1]
            if off < p_off + p_len:
                raise corrupt("precomp-jpeg: slices out of order")
        slice_total += length
        if slice_total > U64_MAX:
            raise corrupt("precomp-jpeg: slice total overflow")
        table.append((soi, off, length))
    if slice_total > expected_len:
        raise corrupt("precomp-jpeg: slices exceed expected length")
    return table, expected_len - slice_total


def decode_payload_v1(payload: bytes, expected_len: int) -> bytes:
    c = ByteCursor(payload)
    table, skeleton_len = _decode_candidate_table_v1_v2(
        c, len(payload), expected_len
    )
    body = bytes(c.rest())
    if len(body) < skeleton_len:
        raise corrupt("precomp-jpeg: payload shorter than skeleton")
    skeleton = body[:skeleton_len]
    mc = ByteCursor(body[skeleton_len:])
    out = bytearray()
    skel_pos = 0
    for soi, off, length in table:
        if off < len(out):
            raise corrupt("precomp-jpeg: candidate overlaps output")
        gap = off - len(out)
        if skel_pos + gap > len(skeleton):
            raise corrupt("precomp-jpeg: skeleton underrun")
        out += skeleton[skel_pos : skel_pos + gap]
        skel_pos += gap
        try:
            header = parse_headers(out, soi, 0)
        except CorruptError as exc:
            raise corrupt(f"precomp-jpeg: header reparse: {exc}") from exc
        if header.entropy_start != off:
            raise corrupt("precomp-jpeg: replay header ends off slice")
        geo = derive_geometry(header)
        n_segments = mc.read_varint_usize("jpeg segment count")
        if n_segments != geo.n_segments:
            raise corrupt("precomp-jpeg: segment count mismatch")
        pads: list[tuple[int, int]] = []
        for _ in range(n_segments):
            pb = mc.read_u8("jpeg pad bits")
            pv = mc.read_u8("jpeg pad value")
            if pb > 7:
                raise corrupt("precomp-jpeg: pad bits > 7")
            pads.append((pb, pv))
        max_blocks_total = mc.remaining() * 8 + (1 << 16)
        total_blocks = sum(geo.block_counts)
        if total_blocks > max_blocks_total:
            raise corrupt("precomp-jpeg: block count exceeds payload")
        coefs: list[list[int]] = []
        for si in range(len(header.scan_comps)):
            blocks = geo.block_counts[si]
            comp_blocks = [0] * (blocks * 64)
            for k in range(64):
                n_nz = mc.read_varint_usize("jpeg plane nonzeros")
                if n_nz > blocks:
                    raise corrupt(
                        "precomp-jpeg: nonzero count exceeds blocks"
                    )
                if n_nz == 0:
                    continue
                if n_nz == blocks:
                    for b in range(blocks):
                        comp_blocks[b * 64 + k] = read_zigzag(
                            mc, "jpeg coefficient"
                        )
                else:
                    pos = 0
                    for _ in range(n_nz):
                        run = mc.read_varint_usize("jpeg zero run")
                        pos += run
                        if pos > U64_MAX:
                            raise corrupt("precomp-jpeg: zero run overflow")
                        if pos >= blocks:
                            raise corrupt(
                                "precomp-jpeg: zero run past blocks"
                            )
                        comp_blocks[pos * 64 + k] = read_zigzag(
                            mc, "jpeg coefficient"
                        )
                        pos += 1
            coefs.append(comp_blocks)
        scan_bytes = encode_entropy(header, geo, coefs, pads)
        if len(scan_bytes) != length:
            raise corrupt(
                f"precomp-jpeg: re-encoded scan {len(scan_bytes)} bytes, expected {length}"
            )
        out += scan_bytes
    if len(out) > expected_len:
        raise corrupt("precomp-jpeg: decoded output exceeds expected length")
    tail = expected_len - len(out)
    if skel_pos + tail != len(skeleton):
        raise corrupt("precomp-jpeg: skeleton size mismatch")
    out += skeleton[skel_pos:]
    if mc.remaining() != 0:
        raise corrupt("precomp-jpeg: trailing payload bytes")
    if len(out) != expected_len:
        raise corrupt("precomp-jpeg: decoded length mismatch")
    return bytes(out)


def decode_payload_v2(payload: bytes, expected_len: int) -> bytes:
    c = ByteCursor(payload)
    table, skeleton_len = _decode_candidate_table_v1_v2(
        c, len(payload), expected_len
    )
    skeleton, rest = _decode_skeleton(c, skeleton_len)
    mc = ByteCursor(rest)
    out = bytearray()
    skel_pos = 0
    for soi, off, length in table:
        if off < len(out):
            raise corrupt("precomp-jpeg: candidate overlaps output")
        gap = off - len(out)
        if skel_pos + gap > len(skeleton):
            raise corrupt("precomp-jpeg: skeleton underrun")
        out += skeleton[skel_pos : skel_pos + gap]
        skel_pos += gap
        try:
            header = parse_headers(out, soi, 0)
        except CorruptError as exc:
            raise corrupt(f"precomp-jpeg: header reparse: {exc}") from exc
        if header.entropy_start != off:
            raise corrupt("precomp-jpeg: replay header ends off slice")
        geo = derive_geometry(header)
        max_blocks_total = length * 4 + 64
        total_blocks = sum(geo.block_counts)
        if total_blocks > max_blocks_total:
            raise corrupt("precomp-jpeg: block count exceeds payload")
        grids = component_grids(header, geo)
        n_segments = mc.read_varint_usize("jpeg segment count")
        if n_segments != geo.n_segments:
            raise corrupt("precomp-jpeg: segment count mismatch")
        pads: list[tuple[int, int]] = []
        for _ in range(n_segments):
            pb = mc.read_u8("jpeg pad bits")
            pv = mc.read_u8("jpeg pad value")
            if pb > 7:
                raise corrupt("precomp-jpeg: pad bits > 7")
            pads.append((pb, pv))
        arith_len = mc.read_varint_usize("jpeg arithmetic length")
        arith = bytes(mc.take(arith_len, "jpeg arithmetic stream"))
        blocks = [cg.grid for cg in grids]
        grid_coefs = arith_decode(arith, blocks)
        coefs: list[list[int]] = []
        for si, cg in enumerate(grids):
            nblocks = geo.block_counts[si]
            scan = [0] * (nblocks * 64)
            for g in range(nblocks):
                s = cg.grid_to_scan(g)
                scan[s * 64 : s * 64 + 64] = grid_coefs[si][
                    g * 64 : g * 64 + 64
                ]
            coefs.append(scan)
        scan_bytes = encode_entropy(header, geo, coefs, pads)
        if len(scan_bytes) != length:
            raise corrupt(
                f"precomp-jpeg: re-encoded scan {len(scan_bytes)} bytes, expected {length}"
            )
        out += scan_bytes
    if len(out) > expected_len:
        raise corrupt("precomp-jpeg: decoded output exceeds expected length")
    tail = expected_len - len(out)
    if skel_pos + tail != len(skeleton):
        raise corrupt("precomp-jpeg: skeleton size mismatch")
    out += skeleton[skel_pos:]
    if mc.remaining() != 0:
        raise corrupt("precomp-jpeg: trailing payload bytes")
    if len(out) != expected_len:
        raise corrupt("precomp-jpeg: decoded length mismatch")
    return bytes(out)


@dataclass(frozen=True, slots=True)
class V3Cand:
    kind: int
    soi: int
    slices: tuple[tuple[int, int], ...]


def decode_payload_v3(payload: bytes, expected_len: int) -> bytes:
    c = ByteCursor(payload)
    n_cand = c.read_varint_usize("jpeg candidate count")
    if n_cand == 0 or n_cand > MAX_CANDIDATES or n_cand > len(payload) + 1:
        raise corrupt("precomp-jpeg: candidate count out of range")
    table: list[V3Cand] = []
    slice_total = 0
    prev_cand_soi = 0
    prev_slice_end = 0
    for ci in range(n_cand):
        kind = c.read_u8("jpeg candidate kind")
        if kind > 1:
            raise corrupt("precomp-jpeg: unknown candidate kind")
        soi = c.read_varint_usize("jpeg soi offset")
        n_slices = c.read_varint_usize("jpeg scan count")
        if n_slices == 0 or n_slices > 4096:
            raise corrupt("precomp-jpeg: scan count out of range")
        if kind == 0 and n_slices != 1:
            raise corrupt(
                "precomp-jpeg: baseline candidate must have one slice"
            )
        if ci > 0 and soi < prev_cand_soi:
            raise corrupt("precomp-jpeg: candidates out of order")
        if soi < prev_slice_end:
            raise corrupt(
                "precomp-jpeg: candidate overlaps previous slice"
            )
        slices: list[tuple[int, int]] = []
        for _ in range(n_slices):
            off = c.read_varint_usize("jpeg slice offset")
            length = c.read_varint_usize("jpeg slice len")
            if length == 0 or soi >= off:
                raise corrupt("precomp-jpeg: bad slice geometry")
            end = off + length
            if end > U64_MAX:
                raise corrupt("precomp-jpeg: slice overflow")
            if end > expected_len:
                raise corrupt("precomp-jpeg: slice past expected length")
            if off < prev_slice_end:
                raise corrupt("precomp-jpeg: slices out of order")
            slice_total += length
            if slice_total > U64_MAX:
                raise corrupt("precomp-jpeg: slice total overflow")
            slices.append((off, length))
            prev_slice_end = end
        prev_cand_soi = soi
        table.append(V3Cand(kind, soi, tuple(slices)))
    if slice_total > expected_len:
        raise corrupt("precomp-jpeg: slices exceed expected length")
    skeleton_len = expected_len - slice_total
    skeleton, rest = _decode_skeleton(c, skeleton_len)
    mc = ByteCursor(rest)
    out = bytearray()
    skel_pos = 0
    for cand in table:
        first_off = cand.slices[0][0]
        if first_off < len(out):
            raise corrupt("precomp-jpeg: candidate overlaps output")
        gap = first_off - len(out)
        if skel_pos + gap > len(skeleton):
            raise corrupt("precomp-jpeg: skeleton underrun")
        out += skeleton[skel_pos : skel_pos + gap]
        skel_pos += gap
        if len(out) != first_off:
            raise corrupt("precomp-jpeg: first slice offset mismatch")
        if cand.kind == 0:
            try:
                header = parse_headers(out, cand.soi, 0)
            except CorruptError as exc:
                raise corrupt(
                    f"precomp-jpeg: header reparse: {exc}"
                ) from exc
            if header.entropy_start != first_off:
                raise corrupt(
                    "precomp-jpeg: replay header ends off slice"
                )
            geo = derive_geometry(header)
            blocks_total = sum(geo.block_counts)
            if blocks_total > block_budget(expected_len):
                raise corrupt("precomp-jpeg: block count exceeds payload")
            grids = component_grids(header, geo)
            blocks = [cg.grid for cg in grids]
            arith_len = mc.read_varint_usize("jpeg arithmetic length")
            arith = bytes(mc.take(arith_len, "jpeg arithmetic stream"))
            grid_coefs = arith_decode(arith, blocks)
            coefs: list[list[int]] = []
            for si, cg in enumerate(grids):
                nblocks = geo.block_counts[si]
                scan = [0] * (nblocks * 64)
                for g in range(nblocks):
                    s = cg.grid_to_scan(g)
                    if s < 0 or s >= nblocks:
                        raise corrupt(
                            "precomp-jpeg: block grid map out of range"
                        )
                    scan[s * 64 : s * 64 + 64] = grid_coefs[si][
                        g * 64 : g * 64 + 64
                    ]
                coefs.append(scan)
            pads = _read_pad_records(mc, geo.n_segments)
            scan_bytes = encode_entropy(header, geo, coefs, pads)
            length = cand.slices[0][1]
            if len(scan_bytes) != length:
                raise corrupt(
                    f"precomp-jpeg: re-encoded scan {len(scan_bytes)} bytes, expected {length}"
                )
            out += scan_bytes
        else:
            fr0, _scan0 = parse_scan_at(
                out, cand.soi, list(cand.slices), 0
            )
            grids = grids_for(fr0)
            blocks_total = 0
            for g in grids:
                blocks_total += g.w * g.h
                if blocks_total > U64_MAX:
                    raise corrupt("precomp-jpeg: block count overflow")
            if blocks_total > block_budget(expected_len):
                raise corrupt("precomp-jpeg: block count exceeds payload")
            arith_len = mc.read_varint_usize("jpeg arithmetic length")
            arith = bytes(mc.take(arith_len, "jpeg arithmetic stream"))
            coefs = arith_decode(arith, grids)
            max_segments = blocks_total + 1
            pads_all: list[list[tuple[int, int]]] = []
            for _ in range(len(cand.slices)):
                pads_all.append(_read_pad_records(mc, max_segments))
            for j, (off, length) in enumerate(cand.slices):
                if j > 0:
                    if off < len(out):
                        raise corrupt(
                            "precomp-jpeg: slices out of order"
                        )
                    gap = off - len(out)
                    if skel_pos + gap > len(skeleton):
                        raise corrupt("precomp-jpeg: skeleton underrun")
                    out += skeleton[skel_pos : skel_pos + gap]
                    skel_pos += gap
                if len(out) != off:
                    raise corrupt("precomp-jpeg: slice offset mismatch")
                fr, scan = parse_scan_at(
                    out, cand.soi, list(cand.slices), j
                )
                if fr != fr0:
                    raise corrupt(
                        "precomp-jpeg: frame changed between scans"
                    )
                scan_bytes = encode_scan(fr, scan, coefs, pads_all[j])
                if len(scan_bytes) != length:
                    raise corrupt(
                        f"precomp-jpeg: re-encoded scan {len(scan_bytes)} bytes, expected {length}"
                    )
                out += scan_bytes
    if len(out) > expected_len:
        raise corrupt("precomp-jpeg: decoded output exceeds expected length")
    tail = expected_len - len(out)
    if skel_pos + tail != len(skeleton):
        raise corrupt("precomp-jpeg: skeleton size mismatch")
    out += skeleton[skel_pos:]
    if mc.remaining() != 0:
        raise corrupt("precomp-jpeg: trailing payload bytes")
    if len(out) != expected_len:
        raise corrupt("precomp-jpeg: decoded length mismatch")
    return bytes(out)


def _decode_transform_v2(compressed: bytes, expected_len: int) -> bytes:
    if len(compressed) < CONTAINER_HEADER_LEN or compressed[:4] != PRECOMP_JPEG_MAGIC:
        raise corrupt("precomp-jpeg: bad PCJ2 magic or truncated header")
    mode = compressed[4]
    plaintext_len = int.from_bytes(compressed[5:9], "little")
    payload_len = int.from_bytes(compressed[9:13], "little")
    if plaintext_len != expected_len:
        raise corrupt(
            f"precomp-jpeg: container plaintext_len {plaintext_len} != expected {expected_len}"
        )
    if payload_len > max_payload_len(expected_len):
        raise corrupt(
            f"precomp-jpeg: payload_len {payload_len} exceeds bound for expected {expected_len}"
        )
    body = bytes(compressed[CONTAINER_HEADER_LEN:])
    if mode == MODE_PCJ2_RAW:
        if len(body) != payload_len:
            raise corrupt("precomp-jpeg: PCJ2 payload length mismatch")
        payload = body
    elif mode == MODE_PCJ2_XZ:
        payload = xz_decompress_bounded(body, payload_len)
    else:
        raise corrupt(f"precomp-jpeg: unknown container mode {mode}")
    return decode_payload_v2(payload, expected_len)


def _decode_transform_v3(compressed: bytes, expected_len: int) -> bytes:
    if len(compressed) < CONTAINER_HEADER_LEN or compressed[:4] != PRECOMP_JPEG_MAGIC_V3:
        raise corrupt("precomp-jpeg: bad PCJ3 magic or truncated header")
    mode = compressed[4]
    plaintext_len = int.from_bytes(compressed[5:9], "little")
    payload_len = int.from_bytes(compressed[9:13], "little")
    if plaintext_len != expected_len:
        raise corrupt(
            f"precomp-jpeg: container plaintext_len {plaintext_len} != expected {expected_len}"
        )
    if payload_len > max_payload_len(expected_len):
        raise corrupt(
            f"precomp-jpeg: payload_len {payload_len} exceeds bound for expected {expected_len}"
        )
    body = bytes(compressed[CONTAINER_HEADER_LEN:])
    if mode == MODE_PCJ2_RAW:
        if len(body) != payload_len:
            raise corrupt("precomp-jpeg: PCJ3 payload length mismatch")
        payload = body
    elif mode == MODE_PCJ2_XZ:
        payload = xz_decompress_bounded(body, payload_len)
    else:
        raise corrupt(f"precomp-jpeg: unknown container mode {mode}")
    return decode_payload_v3(payload, expected_len)


def decode_precomp_jpeg(compressed: bytes, expected_len: int) -> bytes:
    """Decode one ``PCJ1``/``PCJ2``/``PCJ3`` container to exact JPEG bytes."""
    if len(compressed) >= 4 and compressed[:4] == PRECOMP_JPEG_MAGIC:
        return _decode_transform_v2(compressed, expected_len)
    if len(compressed) >= 4 and compressed[:4] == PRECOMP_JPEG_MAGIC_V3:
        return _decode_transform_v3(compressed, expected_len)
    mode, payload = decode_xz_container(
        compressed, expected_len, PRECOMP_JPEG_MAGIC_V1, "precomp-jpeg"
    )
    if mode != MODE_TRANSFORMED:
        raise corrupt(f"precomp-jpeg: unknown container mode {mode}")
    return decode_payload_v1(payload, expected_len)


__all__ = [
    "PRECOMP_JPEG_MAGIC",
    "PRECOMP_JPEG_MAGIC_V1",
    "PRECOMP_JPEG_MAGIC_V3",
    "decode_payload_v1",
    "decode_payload_v2",
    "decode_payload_v3",
    "decode_precomp_jpeg",
    "encode_entropy",
    "parse_headers",
]
