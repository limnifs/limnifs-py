"""Progressive (SOF2) scan script and canonical scan re-encoder.

Implements the ``PCJ3`` progressive side of spec bit-level/62: SOF2 frame
geometry, DHT tables that preserve ``HUFFVAL`` order, progressive SOS
validation, padded block-grid mapping, and the IJG/libjpeg-turbo
canonical progressive entropy re-encoder. Mirrors ``precomp_jpeg_prog.rs``.
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.error import CorruptError
from limnifs.precomp_common import (
    CanonicalEncoder,
    FrameComp,
    MsbBitWriter,
    ScanComp,
    magnitude,
    read_u16_be,
    validate_code_lengths,
)
from limnifs.precomp_jpeg_arith import BlockGrid

MAX_PROGRESSIVE_BLOCKS = 2_000_000
MAX_SCANS = 1024
MAX_MARKERS = 100_000
MAX_COEF = 1 << 20
MAX_CORR_BITS = 1000
CORR_BITS_FLUSH = MAX_CORR_BITS - 64 + 1
NO_POS = 0xFFFF
NO_TABLE = None


def corrupt(reason: str) -> CorruptError:
    return CorruptError(reason)


def block_budget(plaintext_len: int) -> int:
    return min(plaintext_len * 16 + (1 << 16), MAX_PROGRESSIVE_BLOCKS)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _byte(buf: bytes | bytearray | memoryview, i: int) -> int | None:
    if i < 0 or i >= len(buf):
        return None
    return buf[i]


@dataclass(frozen=True, slots=True)
class FrameInfo:
    width: int
    height: int
    comps: tuple[FrameComp, ...]
    max_h: int
    max_v: int


@dataclass(frozen=True, slots=True)
class CompGeom:
    real_w: int
    real_h: int
    pad_w: int
    pad_h: int

    def grid(self) -> BlockGrid:
        return BlockGrid(self.pad_w, self.pad_h)

    def blocks(self) -> int:
        return self.pad_w * self.pad_h


def parse_sof2(seg: bytes | bytearray | memoryview) -> FrameInfo:
    if len(seg) < 6:
        raise corrupt("precomp-jpeg: SOF2 length too short")
    precision = seg[0]
    if precision != 8:
        raise corrupt("precomp-jpeg: only 8-bit precision is supported")
    height = (seg[1] << 8) | seg[2]
    width = (seg[3] << 8) | seg[4]
    nf = seg[5]
    if nf == 0 or nf > 4 or len(seg) != 6 + nf * 3:
        raise corrupt("precomp-jpeg: bad SOF2 component count")
    if width == 0 or height == 0:
        raise corrupt("precomp-jpeg: zero frame dimension")
    comps: list[FrameComp] = []
    max_h = 0
    max_v = 0
    for i in range(nf):
        cid = seg[6 + i * 3]
        hv = seg[7 + i * 3]
        h = hv >> 4
        v = hv & 0x0F
        if not 1 <= h <= 4 or not 1 <= v <= 4:
            raise corrupt("precomp-jpeg: sampling factor out of range")
        if any(c.id == cid for c in comps):
            raise corrupt("precomp-jpeg: duplicate component id")
        max_h = max(max_h, h)
        max_v = max(max_v, v)
        comps.append(FrameComp(cid, h, v))
    return FrameInfo(width, height, tuple(comps), max_h, max_v)


def comp_geoms(frame: FrameInfo) -> list[CompGeom]:
    mcu_cols = _div_ceil(frame.width, 8 * frame.max_h)
    mcu_rows = _div_ceil(frame.height, 8 * frame.max_v)
    out: list[CompGeom] = []
    for comp in frame.comps:
        real_w = _div_ceil(frame.width * comp.h, 8 * frame.max_h)
        real_h = _div_ceil(frame.height * comp.v, 8 * frame.max_v)
        pad_w = mcu_cols * comp.h
        pad_h = mcu_rows * comp.v
        if pad_w < real_w or pad_h < real_h or real_w == 0 or real_h == 0:
            raise corrupt("precomp-jpeg: inconsistent component geometry")
        out.append(CompGeom(real_w, real_h, pad_w, pad_h))
    return out


def grids_for(frame: FrameInfo) -> list[BlockGrid]:
    return [cg.grid() for cg in comp_geoms(frame)]


def total_blocks(comps: list[CompGeom]) -> int:
    total = 0
    for cg in comps:
        total += cg.blocks()
        if total > (1 << 64) - 1:
            raise corrupt("precomp-jpeg: block total overflow")
    return total


class ProgHuffTable:
    """JPEG Huffman table preserving the DHT's HUFFVAL order."""

    __slots__ = ("lens_by_pos", "pos_of_sym", "sym_at_pos")

    def __init__(
        self,
        sym_at_pos: list[int],
        pos_of_sym: list[int],
        lens_by_pos: list[int],
    ) -> None:
        self.sym_at_pos = sym_at_pos
        self.pos_of_sym = pos_of_sym
        self.lens_by_pos = lens_by_pos

    def build_encoder(self) -> CanonicalEncoder:
        return CanonicalEncoder(self.lens_by_pos, 16, "jpeg huff")

    def pos_of(self, sym: int) -> int | None:
        if sym < 0 or sym >= 256:
            return None
        p = self.pos_of_sym[sym]
        if p == NO_POS:
            return None
        return p


class ProgEnc:
    __slots__ = ("enc", "table")

    def __init__(self, enc: CanonicalEncoder, table: ProgHuffTable) -> None:
        self.enc = enc
        self.table = table

    def write_msb(self, bw: MsbBitWriter, sym: int, what: str) -> None:
        pos = self.table.pos_of(sym)
        if pos is None:
            raise corrupt(f"precomp: {what} symbol {sym} not in tree")
        self.enc.write_msb(bw, pos, what)


def parse_dht_prog(
    seg: bytes | bytearray | memoryview,
    dc: list[ProgHuffTable | None],
    ac: list[ProgHuffTable | None],
) -> None:
    pos = 0
    while pos < len(seg):
        if pos >= len(seg):
            raise corrupt("precomp-jpeg: truncated DHT")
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
        pos_of_sym = [NO_POS] * 256
        sym_at_pos: list[int] = []
        lens_by_pos: list[int] = []
        si = 0
        for li, count in enumerate(counts):
            length = li + 1
            for _ in range(count):
                sym = symbols[si]
                si += 1
                if pos_of_sym[sym] != NO_POS:
                    raise corrupt("precomp-jpeg: duplicate DHT symbol")
                pos_of_sym[sym] = len(sym_at_pos)
                sym_at_pos.append(sym)
                lens_by_pos.append(length)
        validate_code_lengths(lens_by_pos, 16, "jpeg dht")
        table = ProgHuffTable(sym_at_pos, pos_of_sym, lens_by_pos)
        if table_class == 0:
            dc[table_id] = table
        else:
            ac[table_id] = table


@dataclass(frozen=True, slots=True)
class ProgScanCtx:
    scan_comps: tuple[ScanComp, ...]
    ss: int
    se: int
    ah: int
    al: int
    restart_interval: int
    dc_tables: tuple[ProgHuffTable | None, ...]
    ac_tables: tuple[ProgHuffTable | None, ...]
    entropy_start: int

    def is_dc(self) -> bool:
        return self.ss == 0


def parse_sos_progressive(
    seg: bytes | bytearray | memoryview, frame: FrameInfo
) -> tuple[list[ScanComp], int, int, int, int]:
    if len(seg) == 0:
        raise corrupt("precomp-jpeg: empty SOS")
    ns = seg[0]
    if ns == 0 or ns > len(frame.comps):
        raise corrupt("precomp-jpeg: bad scan component count")
    if len(seg) != 1 + ns * 2 + 3:
        raise corrupt("precomp-jpeg: SOS length mismatch")
    scan_comps: list[ScanComp] = []
    for i in range(ns):
        cs = seg[1 + i * 2]
        tdta = seg[2 + i * 2]
        frame_idx = None
        for idx, comp in enumerate(frame.comps):
            if comp.id == cs:
                frame_idx = idx
                break
        if frame_idx is None:
            raise corrupt("precomp-jpeg: scan component not in SOF")
        if any(sc.frame_idx == frame_idx for sc in scan_comps):
            raise corrupt("precomp-jpeg: duplicate scan component")
        dc_tab = tdta >> 4
        ac_tab = tdta & 0x0F
        if dc_tab > 3 or ac_tab > 3:
            raise corrupt("precomp-jpeg: scan table id out of range")
        scan_comps.append(ScanComp(frame_idx, dc_tab, ac_tab))
    ss = seg[1 + ns * 2]
    se = seg[2 + ns * 2]
    ahal = seg[3 + ns * 2]
    ah = ahal >> 4
    al = ahal & 0x0F
    if ss == 0:
        if se != 0:
            raise corrupt("precomp-jpeg: progressive DC scan with Se != 0")
    else:
        if ns != 1:
            raise corrupt(
                "precomp-jpeg: progressive AC scan must be single-component"
            )
        if ss > se or se > 63:
            raise corrupt("precomp-jpeg: progressive AC band out of range")
    if al > 13:
        raise corrupt("precomp-jpeg: progressive Al out of range")
    if ah != 0 and ah != al + 1:
        raise corrupt("precomp-jpeg: progressive refinement requires Ah = Al + 1")
    return scan_comps, ss, se, ah, al


def check_scan_tables(scan: ProgScanCtx) -> None:
    if scan.is_dc():
        if scan.ah == 0:
            for sc in scan.scan_comps:
                if scan.dc_tables[sc.dc_tab] is None:
                    raise corrupt("precomp-jpeg: missing DC Huffman table")
    else:
        sc = scan.scan_comps[0]
        if scan.ac_tables[sc.ac_tab] is None:
            raise corrupt("precomp-jpeg: missing AC Huffman table")


@dataclass(frozen=True, slots=True)
class InterleavedMap:
    grid: BlockGrid
    mcu_cols: int
    h_blocks: int
    v_blocks: int

    def to_grid(self, scan_block: int) -> int | None:
        per = self.h_blocks * self.v_blocks
        if self.mcu_cols == 0 or per == 0:
            return None
        mcu = scan_block // per
        rem = scan_block % per
        by = rem // self.h_blocks
        bx = rem % self.h_blocks
        r = mcu // self.mcu_cols
        c = mcu % self.mcu_cols
        idx = (
            (r * self.v_blocks + by) * self.grid.w
            + c * self.h_blocks
            + bx
        )
        blocks = self.grid.blocks()
        if blocks is None:
            return None
        if idx < blocks:
            return idx
        return None


@dataclass(frozen=True, slots=True)
class RasterMap:
    grid: BlockGrid
    real_w: int

    def to_grid(self, scan_block: int) -> int | None:
        if self.real_w == 0:
            return None
        row = scan_block // self.real_w
        col = scan_block % self.real_w
        if row >= self.grid.h or col >= self.grid.w:
            return None
        return row * self.grid.w + col


ScanMap = InterleavedMap | RasterMap


@dataclass(frozen=True, slots=True)
class ScanGeom:
    maps: tuple[ScanMap, ...]
    blocks_per_mcu: tuple[int, ...]
    total_mcus: int
    n_segments: int
    restart_interval: int

    def block_grid_index(self, si: int, mcu: int, block: int) -> int:
        per = self.blocks_per_mcu[si]
        scan_block = mcu * per + block
        if scan_block > (1 << 64) - 1:
            raise corrupt("precomp-jpeg: scan block index overflow")
        idx = self.maps[si].to_grid(scan_block)
        if idx is None:
            raise corrupt("precomp-jpeg: scan block out of grid")
        return idx


def build_scan_geom(
    frame: FrameInfo, comps: list[CompGeom], scan: ProgScanCtx
) -> ScanGeom:
    ns = len(scan.scan_comps)
    if ns == 0 or ns > len(comps) or len(comps) != len(frame.comps):
        raise corrupt("precomp-jpeg: bad scan component geometry")
    maps: list[ScanMap] = []
    blocks_per_mcu: list[int] = []
    if ns > 1:
        if not scan.is_dc():
            raise corrupt(
                "precomp-jpeg: progressive AC scan must be single-component"
            )
        mcu_cols = _div_ceil(frame.width, 8 * frame.max_h)
        mcu_rows = _div_ceil(frame.height, 8 * frame.max_v)
        total_mcus = mcu_cols * mcu_rows
        for sc in scan.scan_comps:
            comp = frame.comps[sc.frame_idx]
            cg = comps[sc.frame_idx]
            per = comp.h * comp.v
            if cg.pad_w != mcu_cols * comp.h or cg.pad_h != mcu_rows * comp.v:
                raise corrupt("precomp-jpeg: component grid mismatch")
            maps.append(
                InterleavedMap(cg.grid(), mcu_cols, comp.h, comp.v)
            )
            blocks_per_mcu.append(per)
    else:
        sc = scan.scan_comps[0]
        cg = comps[sc.frame_idx]
        total_mcus = cg.real_w * cg.real_h
        maps.append(RasterMap(cg.grid(), cg.real_w))
        blocks_per_mcu.append(1)
    restart_interval = scan.restart_interval
    if restart_interval > 0 and total_mcus > 0:
        n_segments = _div_ceil(total_mcus, restart_interval)
    else:
        n_segments = 1
    return ScanGeom(
        tuple(maps),
        tuple(blocks_per_mcu),
        total_mcus,
        n_segments,
        restart_interval,
    )


def parse_scan_at(
    buf: bytes | bytearray | memoryview,
    soi: int,
    slices: list[tuple[int, int]],
    target: int,
) -> tuple[FrameInfo, ProgScanCtx]:
    """Parse the progressive frame + scan context for the target scan."""
    if buf[soi : soi + 2] != b"\xff\xd8":
        raise corrupt("precomp-jpeg: missing SOI")
    if target >= len(slices):
        raise corrupt("precomp-jpeg: scan target out of range")
    pos = soi + 2
    frame: FrameInfo | None = None
    dc_tables: list[ProgHuffTable | None] = [None, None, None, None]
    ac_tables: list[ProgHuffTable | None] = [None, None, None, None]
    restart_interval = 0
    scan_idx = 0
    for _ in range(MAX_MARKERS):
        if pos == len(buf):
            raise corrupt("precomp-jpeg: truncated progressive header")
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
            raise corrupt("precomp-jpeg: EOI before target scan")
        if code == 0x01 or 0xD0 <= code <= 0xD7:
            continue
        if code == 0xDA:
            if frame is None:
                raise corrupt("precomp-jpeg: SOS before SOF")
            seg_len = read_u16_be(buf, pos, "SOS length")
            if seg_len < 6:
                raise corrupt("precomp-jpeg: SOS length too short")
            if pos + seg_len > len(buf):
                raise corrupt("precomp-jpeg: truncated SOS")
            seg = buf[pos + 2 : pos + seg_len]
            scan_comps, ss, se, ah, al = parse_sos_progressive(seg, frame)
            entropy_start = pos + seg_len
            if entropy_start > len(buf):
                raise corrupt("precomp-jpeg: SOS past buffer end")
            if scan_idx >= len(slices):
                raise corrupt("precomp-jpeg: scan target out of range")
            exp_off, exp_len = slices[scan_idx]
            if entropy_start != exp_off:
                raise corrupt("precomp-jpeg: scan header ends off slice")
            ctx = ProgScanCtx(
                tuple(scan_comps),
                ss,
                se,
                ah,
                al,
                restart_interval,
                tuple(dc_tables),
                tuple(ac_tables),
                entropy_start,
            )
            check_scan_tables(ctx)
            if scan_idx == target:
                return frame, ctx
            nxt = exp_off + exp_len
            if nxt > len(buf):
                raise corrupt("precomp-jpeg: slice past buffer end")
            pos = nxt
            scan_idx += 1
            continue
        if code == 0xC2:
            if frame is not None:
                raise corrupt("precomp-jpeg: duplicate SOF2")
            seg_len = read_u16_be(buf, pos, "SOF2 length")
            if seg_len < 8:
                raise corrupt("precomp-jpeg: SOF2 length too short")
            if pos + seg_len > len(buf):
                raise corrupt("precomp-jpeg: truncated SOF2")
            seg = buf[pos + 2 : pos + seg_len]
            frame = parse_sof2(seg)
            pos += seg_len
            continue
        if code == 0xC4:
            seg_len = read_u16_be(buf, pos, "DHT length")
            if seg_len < 2:
                raise corrupt("precomp-jpeg: DHT length too short")
            if pos + seg_len > len(buf):
                raise corrupt("precomp-jpeg: truncated DHT")
            seg = buf[pos + 2 : pos + seg_len]
            parse_dht_prog(seg, dc_tables, ac_tables)
            pos += seg_len
            continue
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
        raise corrupt(
            f"precomp-jpeg: unsupported progressive marker 0x{code:02X}"
        )
    raise corrupt("precomp-jpeg: marker limit exceeded")


def _emit_buffered_bits(bw: MsbBitWriter, bits: list[int]) -> None:
    for b in bits:
        bw.write_bits_msb(b, 1)
    bits.clear()


def encode_scan(
    frame: FrameInfo,
    scan: ProgScanCtx,
    coefs: list[list[int]],
    pads: list[tuple[int, int]],
) -> bytes:
    """Encode one progressive scan canonically from the coefficient grids."""
    check_scan_tables(scan)
    comps = comp_geoms(frame)
    if len(coefs) != len(comps):
        raise corrupt("precomp-jpeg: coefficient component count mismatch")
    for ci, cg in enumerate(comps):
        want = cg.blocks() * 64
        if len(coefs[ci]) != want:
            raise corrupt("precomp-jpeg: coefficient plane size mismatch")
    geom = build_scan_geom(frame, comps, scan)
    if len(pads) != geom.n_segments:
        raise corrupt("precomp-jpeg: pad record count mismatch")
    ns = len(scan.scan_comps)
    al = scan.al
    scan_is_dc = scan.is_dc()

    dc_enc: list[ProgEnc] = []
    ac_enc: ProgEnc | None = None
    if scan_is_dc:
        if scan.ah == 0:
            for sc in scan.scan_comps:
                tbl = scan.dc_tables[sc.dc_tab]
                if tbl is None:
                    raise corrupt("precomp-jpeg: missing DC Huffman table")
                dc_enc.append(ProgEnc(tbl.build_encoder(), tbl))
    else:
        sc = scan.scan_comps[0]
        tbl = scan.ac_tables[sc.ac_tab]
        if tbl is None:
            raise corrupt("precomp-jpeg: missing AC Huffman table")
        ac_enc = ProgEnc(tbl.build_encoder(), tbl)

    bw = MsbBitWriter()
    dc_pred = [0] * ns
    seg_idx = 0
    eobrun = 0
    pending_bits: list[int] = []
    br_bits: list[int] = []

    def emit_eobrun() -> None:
        nonlocal eobrun
        if eobrun > 0:
            nbits = eobrun.bit_length() - 1
            if nbits > 14:
                raise corrupt("precomp-jpeg: EOB run too long")
            if ac_enc is not None:
                sym = nbits << 4
                if sym > 255:
                    raise corrupt("precomp-jpeg: EOB run symbol overflow")
                ac_enc.write_msb(bw, sym, "jpeg ac eobrun")
            if nbits > 0:
                bw.write_bits_msb(eobrun & ((1 << nbits) - 1), nbits)
            eobrun = 0
            _emit_buffered_bits(bw, pending_bits)

    def do_restart() -> None:
        nonlocal seg_idx, eobrun
        if not scan_is_dc:
            emit_eobrun()
        if seg_idx >= len(pads):
            raise corrupt("precomp-jpeg: missing pad record")
        pb, pv = pads[seg_idx]
        bw.flush_with_pad(pb, pv)
        bw.push_marker(0xD0 + (seg_idx % 8))
        seg_idx += 1
        if scan_is_dc:
            for i in range(ns):
                dc_pred[i] = 0
        else:
            eobrun = 0
            pending_bits.clear()
            br_bits.clear()

    if scan_is_dc and scan.ah == 0:
        # DC first scan.
        for mcu in range(geom.total_mcus):
            if (
                geom.restart_interval > 0
                and mcu > 0
                and mcu % geom.restart_interval == 0
            ):
                do_restart()
            for si in range(ns):
                ci = scan.scan_comps[si].frame_idx
                per = geom.blocks_per_mcu[si]
                for b in range(per):
                    g = geom.block_grid_index(si, mcu, b)
                    dc = coefs[ci][g * 64]
                    dc_shifted = dc >> al
                    diff = dc_shifted - dc_pred[si]
                    dc_pred[si] = dc_shifted
                    size, bits = magnitude(diff)
                    if size > 15:
                        raise corrupt("precomp-jpeg: DC category too large")
                    dc_enc[si].write_msb(bw, size, "jpeg dc")
                    if size > 0:
                        bw.write_bits_msb(bits, size)
    elif scan_is_dc and scan.ah != 0:
        # DC refinement scan: emit the Al-th bit of each DC value.
        for mcu in range(geom.total_mcus):
            if (
                geom.restart_interval > 0
                and mcu > 0
                and mcu % geom.restart_interval == 0
            ):
                do_restart()
            for si in range(ns):
                ci = scan.scan_comps[si].frame_idx
                per = geom.blocks_per_mcu[si]
                for b in range(per):
                    g = geom.block_grid_index(si, mcu, b)
                    dc = coefs[ci][g * 64]
                    bit = (dc >> al) & 1
                    bw.write_bits_msb(bit, 1)
    elif not scan_is_dc and scan.ah == 0:
        # AC first scan.
        ci = scan.scan_comps[0].frame_idx
        enc = ac_enc
        if enc is None:
            raise corrupt("precomp-jpeg: missing AC Huffman table")
        sl = scan.se - scan.ss + 1
        for mcu in range(geom.total_mcus):
            if (
                geom.restart_interval > 0
                and mcu > 0
                and mcu % geom.restart_interval == 0
            ):
                do_restart()
            g = geom.block_grid_index(0, mcu, 0)
            block = coefs[ci][g * 64 : g * 64 + 64]
            sig: list[tuple[int, int]] = []
            for off, k in enumerate(range(scan.ss, scan.se + 1)):
                c = block[k]
                absval = abs(c) >> al
                if absval != 0:
                    val = -absval if c < 0 else absval
                    sig.append((off, val))
            if sig and eobrun > 0:
                emit_eobrun()
            r = 0
            prev = -1
            for off, val in sig:
                r += off - prev - 1
                prev = off
                while r > 15:
                    enc.write_msb(bw, 0xF0, "jpeg ac zrl")
                    r -= 16
                size, bits = magnitude(val)
                if size == 0 or size > 15:
                    raise corrupt("precomp-jpeg: AC category out of range")
                sym = (r << 4) | size
                if sym > 255:
                    raise corrupt("precomp-jpeg: AC symbol overflow")
                enc.write_msb(bw, sym, "jpeg ac")
                bw.write_bits_msb(bits, size)
                r = 0
            if sig:
                trailing = sl - (sig[-1][0] + 1)
            else:
                trailing = sl
            if trailing > 0:
                eobrun += 1
                if eobrun == 0x7FFF:
                    emit_eobrun()
    else:
        # AC refinement scan.
        ci = scan.scan_comps[0].frame_idx
        enc = ac_enc
        if enc is None:
            raise corrupt("precomp-jpeg: missing AC Huffman table")
        sl = scan.se - scan.ss + 1
        for mcu in range(geom.total_mcus):
            if (
                geom.restart_interval > 0
                and mcu > 0
                and mcu % geom.restart_interval == 0
            ):
                do_restart()
            g = geom.block_grid_index(0, mcu, 0)
            block = coefs[ci][g * 64 : g * 64 + 64]
            sig_ref: list[tuple[int, int, int]] = []
            eob = 0
            for off, k in enumerate(range(scan.ss, scan.se + 1)):
                c = block[k]
                absval = abs(c) >> al
                if absval > MAX_COEF:
                    raise corrupt("precomp-jpeg: coefficient too large")
                if absval != 0:
                    sig_ref.append((off, absval, 1 if c >= 0 else 0))
                    if absval == 1:
                        eob = off
            r = 0
            prev = -1
            for off, absval, sign_bit in sig_ref:
                r += off - prev - 1
                prev = off
                while r > 15 and off <= eob:
                    emit_eobrun()
                    enc.write_msb(bw, 0xF0, "jpeg ac zrl")
                    _emit_buffered_bits(bw, br_bits)
                    r -= 16
                if absval > 1:
                    br_bits.append(absval & 1)
                    continue
                emit_eobrun()
                sym = (r << 4) + 1
                if sym > 255:
                    raise corrupt("precomp-jpeg: AC refine symbol overflow")
                enc.write_msb(bw, sym, "jpeg ac refine")
                bw.write_bits_msb(sign_bit, 1)
                _emit_buffered_bits(bw, br_bits)
                r = 0
            if sig_ref:
                trailing = sl - (sig_ref[-1][0] + 1)
            else:
                trailing = sl
            r += trailing
            if r > 0 or br_bits:
                eobrun += 1
                pending_bits.extend(br_bits)
                br_bits.clear()
                if eobrun == 0x7FFF or len(pending_bits) > CORR_BITS_FLUSH:
                    emit_eobrun()
            if len(pending_bits) > MAX_CORR_BITS:
                raise corrupt("precomp-jpeg: correction bit buffer overflow")

    if not scan_is_dc:
        emit_eobrun()
    if seg_idx >= len(pads):
        raise corrupt("precomp-jpeg: missing pad record")
    pb, pv = pads[seg_idx]
    bw.flush_with_pad(pb, pv)
    if seg_idx + 1 != len(pads):
        raise corrupt("precomp-jpeg: restart segment count mismatch")
    return bw.into_bytes()


__all__ = [
    "CompGeom",
    "FrameInfo",
    "ProgEnc",
    "ProgHuffTable",
    "ProgScanCtx",
    "ScanGeom",
    "block_budget",
    "build_scan_geom",
    "check_scan_tables",
    "comp_geoms",
    "encode_scan",
    "grids_for",
    "parse_dht_prog",
    "parse_scan_at",
    "parse_sof2",
    "parse_sos_progressive",
    "total_blocks",
]
