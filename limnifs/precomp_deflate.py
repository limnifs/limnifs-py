"""``precomp-deflate`` decoder (codec ``0x36``, spec bit-level/61).

Decodes ``PCD1`` (legacy exact metadata) and ``PCD2`` containers
(``meta_mode`` 0 exact token metadata, ``meta_mode`` 1 zlib parse
predictor deviations) back to the exact original block: the transformed
payload is a stream table, skeleton, raw pool and meta pool; each DEFLATE
stream is rebuilt bit-exactly from its raw bytes and metadata and
re-inserted into the skeleton.

Pure standard library (the outer XZ stream goes through
:func:`limnifs.xz.xz_decompress_bounded`).
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.precomp_common import (
    U64_MAX,
    BitReader,
    BitWriter,
    ByteCursor,
    CanonicalDecoder,
    CanonicalEncoder,
    corrupt,
    decode_xz_container,
)

PRECOMP_DEFLATE_MAGIC_V1 = b"PCD1"
PRECOMP_DEFLATE_MAGIC = b"PCD2"
MODE_TRANSFORMED = 0
META_MODE_EXACT = 0
META_MODE_PREDICTOR = 1

MAX_HEADER_BITS = 16384

# RFC 1951 §3.2.5 length codes: 29 entries (symbols 257..=285).
LEN_BASE = (
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
    67, 83, 99, 115, 131, 163, 195, 227, 258,
)
LEN_EXTRA = (
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 5, 0,
)
# RFC 1951 §3.2.5 distance codes: 30 entries.
DIST_BASE = (
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
    769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
)
DIST_EXTRA = (
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10,
    11, 11, 12, 12, 13, 13,
)
CL_ORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)


def fixed_lit_lens() -> list[int]:
    lens = [8] * 144
    lens.extend([9] * 112)
    lens.extend([7] * 24)
    lens.extend([8] * 8)
    return lens


def fixed_dist_lens() -> list[int]:
    return [5] * 30


def parse_dynamic_header(br: BitReader) -> tuple[list[int], list[int]]:
    """Parse the dynamic-Huffman block header following BFINAL/BTYPE."""
    hlit = br.read_bits(5) + 257
    hdist = br.read_bits(5) + 1
    hclen = br.read_bits(4) + 4
    if hlit > 288 or hdist > 32:
        raise corrupt("deflate: dynamic header counts out of range")
    cl_lens = [0] * 19
    for i in range(hclen):
        cl_lens[CL_ORDER[i]] = br.read_bits(3)
    cl_dec = CanonicalDecoder(cl_lens, 15, "deflate code-length")
    total = hlit + hdist
    lens: list[int] = []
    while len(lens) < total:
        sym = cl_dec.decode_lsb(br, "deflate code-length")
        if sym <= 15:
            lens.append(sym)
        elif sym == 16:
            if not lens:
                raise corrupt("deflate: repeat code 16 with no predecessor")
            prev = lens[-1]
            repeat = 3 + br.read_bits(2)
            if len(lens) + repeat > total:
                raise corrupt("deflate: code-length repeat overshoot")
            lens.extend([prev] * repeat)
        elif sym == 17:
            repeat = 3 + br.read_bits(3)
            if len(lens) + repeat > total:
                raise corrupt("deflate: code-length zero repeat overshoot")
            lens.extend([0] * repeat)
        elif sym == 18:
            repeat = 11 + br.read_bits(7)
            if len(lens) + repeat > total:
                raise corrupt("deflate: code-length long zero repeat overshoot")
            lens.extend([0] * repeat)
        else:
            raise corrupt("deflate: invalid code-length symbol")
    return lens[:hlit], lens[hlit:]


def tables_from_header(
    btype: int, packed: bytes | bytearray | memoryview, nbits: int
) -> tuple[list[int], list[int]]:
    """Derive literal/length and distance code lengths from header bits."""
    if btype == 1:
        return fixed_lit_lens(), fixed_dist_lens()
    if btype != 2:
        raise corrupt("deflate: tables for non-Huffman block")
    if not packed or nbits < 3:
        raise corrupt("deflate: short header bits")
    br = BitReader(packed)
    _bfinal = br.read_bits(1)
    b = br.read_bits(2)
    if b != 2:
        raise corrupt("deflate: header BTYPE mismatch")
    return parse_dynamic_header(br)


def decode_len_code(code: int) -> tuple[int, int, int, int]:
    """Decode a length code byte (length - 3) back to its symbol parts."""
    length = code + 3
    if length == 258:
        return 28, 0, 0, 258
    for idx in range(28):
        base = LEN_BASE[idx]
        extra_bits = LEN_EXTRA[idx]
        span = 1 << extra_bits
        if base <= length < base + span:
            return idx, length - base, extra_bits, length
    raise corrupt(f"deflate: length code {code} has no symbol")


def distance_to_symbol(distance: int) -> tuple[int, int, int]:
    """Map a distance value to ``(distance_symbol, extra_value, extra_bits)``."""
    if distance == 0 or distance > 32768:
        raise corrupt("deflate: distance out of range")
    chosen = 0
    for idx, base in enumerate(DIST_BASE):
        if base <= distance:
            chosen = idx
        else:
            break
    base = DIST_BASE[chosen]
    extra = distance - base
    extra_bits = DIST_EXTRA[chosen]
    if extra >= (1 << extra_bits):
        raise corrupt("deflate: distance extra out of range")
    return chosen, extra, extra_bits


# ---------------------------------------------------------------------------
# zlib parse predictor (PCD2 meta_mode 1).
# ---------------------------------------------------------------------------

MIN_MATCH = 3
MAX_MATCH = 258
MAX_DIST = 32768 - 262
TOO_FAR = 4096
W_MASK = 0x7FFF
HASH_SIZE = 1 << 15
NIL = -1


@dataclass(frozen=True, slots=True)
class PredictorConfig:
    id: int
    good_len: int
    max_lazy: int
    nice_len: int
    max_chain: int
    parser: str  # "slow" | "fast"
    filtered: bool


PREDICTOR_CONFIGS = {
    1: PredictorConfig(1, 8, 16, 128, 128, "slow", False),
    2: PredictorConfig(2, 4, 4, 16, 16, "slow", False),
    3: PredictorConfig(3, 8, 16, 32, 32, "slow", False),
    4: PredictorConfig(4, 8, 32, 128, 256, "slow", False),
    5: PredictorConfig(5, 32, 128, 258, 1024, "slow", False),
    6: PredictorConfig(6, 32, 258, 258, 4096, "slow", False),
    7: PredictorConfig(7, 4, 4, 8, 4, "fast", False),
    8: PredictorConfig(8, 4, 5, 16, 8, "fast", False),
    9: PredictorConfig(9, 4, 6, 32, 32, "fast", False),
    10: PredictorConfig(10, 4, 4, 16, 16, "slow", True),
    11: PredictorConfig(11, 8, 16, 32, 32, "slow", True),
    12: PredictorConfig(12, 8, 16, 128, 128, "slow", True),
    13: PredictorConfig(13, 8, 32, 128, 256, "slow", True),
    14: PredictorConfig(14, 32, 128, 258, 1024, "slow", True),
    15: PredictorConfig(15, 32, 258, 258, 4096, "slow", True),
}


def config_by_id(predictor_id: int) -> PredictorConfig | None:
    return PREDICTOR_CONFIGS.get(predictor_id)


# Token representation: ("lit",) or ("match", length, distance)
Token = tuple


class ZlibPredictor:
    """Deterministic LZ77 parse predictor: a port of zlib's parser."""

    __slots__ = (
        "config",
        "data",
        "emitted_start",
        "head",
        "inserted_upto",
        "match_available",
        "match_length",
        "match_start",
        "n",
        "prev",
        "prev_length",
        "prev_match",
        "strstart",
        "undo",
    )

    def __init__(self, data: bytes, config: PredictorConfig) -> None:
        self.config = config
        self.data = data
        self.n = len(data)
        self.strstart = 0
        self.match_length = MIN_MATCH - 1
        self.prev_length = MIN_MATCH - 1
        self.match_start = NIL
        self.prev_match = NIL
        self.match_available = False
        self.head = [NIL] * HASH_SIZE
        self.prev = [NIL] * HASH_SIZE
        self.inserted_upto = 0
        self.undo: list[tuple[int, int, int, int, int]] = []
        self.emitted_start = 0

    def _hash_at(self, p: int) -> int:
        d = self.data
        return ((d[p] << 10) ^ (d[p + 1] << 5) ^ d[p + 2]) & W_MASK

    def _insert_one(self, q: int) -> int:
        h = self._hash_at(q)
        old_head = self.head[h]
        slot = q & W_MASK
        old_prev = self.prev[slot]
        self.prev[slot] = old_head
        self.head[h] = q
        self.undo.append((h, old_head, slot, old_prev, q))
        return old_head

    def _insert_upto(self, p: int) -> int:
        old_for_p = NIL
        n = self.n
        while self.inserted_upto <= p:
            q = self.inserted_upto
            self.inserted_upto += 1
            if q + MIN_MATCH <= n:
                old_head = self._insert_one(q)
                if q == p:
                    old_for_p = old_head
        return old_for_p

    def _rollback_to(self, new_pos: int) -> None:
        undo = self.undo
        while undo:
            u = undo[-1]
            if u[4] < new_pos:
                break
            undo.pop()
            self.head[u[0]] = u[1]
            self.prev[u[2]] = u[3]
            if u[4] < self.inserted_upto:
                self.inserted_upto = u[4]
        undo.clear()

    def _longest_match(
        self, p: int, cur_match: int, best_len_init: int
    ) -> tuple[int, int]:
        d = self.data
        n = self.n
        config = self.config
        best_len = best_len_init
        maxl = min(MAX_MATCH, n - p)
        match_start = self.match_start
        if best_len >= maxl:
            return min(best_len, n - p), match_start
        chain_length = config.max_chain
        if best_len_init >= config.good_len:
            chain_length >>= 2
        nice_match = min(config.nice_len, n - p)
        limit = p - MAX_DIST if p > MAX_DIST else 0
        prev = self.prev
        while True:
            cm = cur_match
            if (
                d[cm + best_len] == d[p + best_len]
                and d[cm + best_len - 1] == d[p + best_len - 1]
                and d[cm] == d[p]
                and d[cm + 1] == d[p + 1]
            ):
                length = 2
                while length < maxl and d[cm + length] == d[p + length]:
                    length += 1
                if length > best_len:
                    match_start = cur_match
                    best_len = length
                    if length >= nice_match:
                        break
            cur_match = prev[cm & W_MASK]
            if cur_match <= limit:
                break
            chain_length -= 1
            if chain_length == 0:
                break
        return min(best_len, n - p), match_start

    def next_token(self) -> tuple | None:
        self.undo.clear()
        if self.config.parser == "slow":
            return self._next_token_slow()
        return self._next_token_fast()

    def _next_token_slow(self) -> tuple | None:
        n = self.n
        config = self.config
        while True:
            p = self.strstart
            if p >= n:
                if self.match_available:
                    self.match_available = False
                    self.emitted_start = p - 1
                    return ("lit",)
                return None
            hash_head = NIL
            if n - p >= MIN_MATCH:
                hash_head = self._insert_upto(p)
            self.prev_length = self.match_length
            self.prev_match = self.match_start
            self.match_length = MIN_MATCH - 1
            if hash_head > 0 and self.prev_length < config.max_lazy:
                hh = hash_head
                if p - hh <= MAX_DIST:
                    length, start = self._longest_match(p, hash_head, self.prev_length)
                    self.match_length = length
                    self.match_start = start
                    if self.match_length <= 5 and (
                        config.filtered
                        or (
                            self.match_length == MIN_MATCH
                            and self.match_start >= 0
                            and p - self.match_start > TOO_FAR
                        )
                    ):
                        self.match_length = MIN_MATCH - 1
            if self.prev_length >= MIN_MATCH and self.match_length <= self.prev_length:
                length = self.prev_length
                start_pos = p - 1
                distance = start_pos - self.prev_match
                self.strstart = start_pos + length
                self.match_available = False
                self.match_length = MIN_MATCH - 1
                self.emitted_start = start_pos
                return ("match", length, distance)
            if self.match_available:
                self.strstart = p + 1
                self.emitted_start = p - 1
                return ("lit",)
            self.match_available = True
            self.strstart = p + 1

    def _next_token_fast(self) -> tuple | None:
        n = self.n
        p = self.strstart
        if p >= n:
            return None
        config = self.config
        hash_head = NIL
        if n - p >= MIN_MATCH:
            hash_head = self._insert_one(p)
        if hash_head > 0:
            hh = hash_head
            if p - hh <= MAX_DIST:
                length, start = self._longest_match(p, hash_head, MIN_MATCH - 1)
                self.match_length = length
                self.match_start = start
        if self.match_length >= MIN_MATCH:
            length = self.match_length
            distance = p - self.match_start
            lookahead_after = n - p - length
            if length <= config.max_lazy and lookahead_after >= MIN_MATCH:
                for q in range(p + 1, p + length):
                    self._insert_one(q)
            self.match_length = 0
            self.strstart = p + length
            self.emitted_start = p
            return ("match", length, distance)
        self.match_length = MIN_MATCH - 1
        self.strstart = p + 1
        self.emitted_start = p
        return ("lit",)

    def resync(self, new_pos: int) -> None:
        self._rollback_to(new_pos)
        self.skip_to(new_pos)

    def skip_to(self, new_pos: int) -> None:
        self._rollback_to(new_pos)
        self.strstart = new_pos
        self.match_available = False
        self.match_length = MIN_MATCH - 1
        self.prev_length = MIN_MATCH - 1
        self.match_start = NIL
        self.prev_match = NIL


def _token_len(tok: tuple) -> int:
    return 1 if tok[0] == "lit" else tok[1]


# ---------------------------------------------------------------------------
# Stream reconstruction.
# ---------------------------------------------------------------------------


def _reconstruct_exact(stream_len: int, payload: bytes, meta: bytes) -> bytes:
    @dataclass(slots=True)
    class BlockDesc:
        bfinal: bool
        btype: int
        packed: bytes
        nbits: int
        stored_len: int
        n_matches: int

    m = ByteCursor(meta)
    blocks: list[BlockDesc] = []
    total_matches = 0
    while True:
        nbits = m.read_varint_usize("deflate header bits")
        if nbits < 3 or nbits > MAX_HEADER_BITS:
            raise corrupt("deflate: header bits length out of range")
        packed = bytes(m.take((nbits + 7) // 8, "deflate header bits"))
        first = packed[0]
        bfinal = first & 1 == 1
        btype = (first >> 1) & 3
        stored_len = 0
        n_matches = 0
        if btype == 0:
            stored_len = m.read_varint_usize("deflate stored len")
            if stored_len > 0xFFFF:
                raise corrupt("deflate: stored len > 65535")
        elif btype in (1, 2):
            n_matches = m.read_varint_usize("deflate match count")
            total_matches += n_matches
            if total_matches > U64_MAX:
                raise corrupt("deflate: match count overflow")
        else:
            raise corrupt("deflate: reserved BTYPE 3")
        blocks.append(
            BlockDesc(bfinal, btype, packed, nbits, stored_len, n_matches)
        )
        if len(blocks) > len(meta) + 1:
            raise corrupt("deflate: block table runaway")
        if bfinal:
            break
    runs_len = m.read_varint_usize("deflate runs region length")
    rest = m.rest()
    if not rest:
        raise corrupt("deflate: missing tail pad")
    tail_pad = rest[-1]
    body = rest[:-1]
    if runs_len > len(body) or runs_len + total_matches > len(body):
        raise corrupt("deflate: token regions exceed metadata")
    runs_slice = body[:runs_len]
    lens_slice = body[runs_len : runs_len + total_matches]
    dists_slice = body[runs_len + total_matches :]
    runs = ByteCursor(runs_slice)
    dists = ByteCursor(dists_slice)
    lens_at = 0

    bw = BitWriter()
    p = 0
    for blk in blocks:
        bw.write_packed_bits(blk.packed, blk.nbits)
        if blk.btype == 0:
            if not bw.is_byte_aligned():
                raise corrupt("deflate: stored header not byte aligned")
            len16 = blk.stored_len & 0xFFFF
            bw.write_bytes_aligned(len16.to_bytes(2, "little"))
            bw.write_bytes_aligned((~len16 & 0xFFFF).to_bytes(2, "little"))
            if p + blk.stored_len > len(payload):
                raise corrupt("deflate: stored block data truncated")
            bw.write_bytes_aligned(payload[p : p + blk.stored_len])
            p += blk.stored_len
        elif blk.btype in (1, 2):
            lit_lens, dist_lens = tables_from_header(
                blk.btype, blk.packed, blk.nbits
            )
            lit_enc = CanonicalEncoder(lit_lens, 15, "deflate lit")
            dist_enc = CanonicalEncoder(dist_lens, 15, "deflate dist")
            n = blk.n_matches
            for i in range(n + 1):
                run = runs.read_varint_usize("deflate literal run")
                if p + run > len(payload):
                    raise corrupt("deflate: literal run past payload")
                for _ in range(run):
                    sym = payload[p]
                    p += 1
                    lit_enc.write_lsb(bw, sym, "deflate literal")
                if i == n:
                    break
                if lens_at >= len(lens_slice):
                    raise corrupt("deflate: length codes exhausted")
                code = lens_slice[lens_at]
                lens_at += 1
                lsym_idx, len_extra, len_extra_bits, length = decode_len_code(code)
                lit_enc.write_lsb(bw, 257 + lsym_idx, "deflate len")
                bw.write_bits(len_extra, len_extra_bits)
                d = dists.read_varint("deflate distance")
                if d > 0xFFFFFFFF:
                    raise corrupt("deflate: distance out of range")
                dsym, dist_extra, dist_extra_bits = distance_to_symbol(d)
                dist_enc.write_lsb(bw, dsym, "deflate dist")
                bw.write_bits(dist_extra, dist_extra_bits)
                if p + length > len(payload):
                    raise corrupt("deflate: match past payload")
                p += length
            lit_enc.write_lsb(bw, 256, "deflate eob")
        else:
            raise corrupt("deflate: reserved BTYPE 3")
    if lens_at != len(lens_slice) or runs.remaining() != 0 or dists.remaining() != 0:
        raise corrupt("deflate: token regions not fully consumed")
    if p != len(payload):
        raise corrupt("deflate: payload not fully consumed")
    out = bw.finish_with_tail_pad(tail_pad)
    if len(out) != stream_len:
        raise corrupt(
            f"deflate: reconstructed {len(out)} bytes, expected {stream_len}"
        )
    return out


def _reconstruct_v2(stream_len: int, payload: bytes, meta: bytes) -> bytes:
    @dataclass(slots=True)
    class BlockDesc:
        btype: int
        packed: bytes
        nbits: int
        stored_len: int
        n_tokens: int
        n_mismatches: int

    m = ByteCursor(meta)
    predictor_id = m.read_u8("deflate predictor id")
    config = config_by_id(predictor_id)
    if config is None:
        raise corrupt(f"deflate: unknown parse predictor {predictor_id}")
    blocks: list[BlockDesc] = []
    total_tokens = 0
    while True:
        nbits = m.read_varint_usize("deflate header bits")
        if nbits < 3 or nbits > MAX_HEADER_BITS:
            raise corrupt("deflate: header bits length out of range")
        packed = bytes(m.take((nbits + 7) // 8, "deflate header bits"))
        first = packed[0]
        bfinal = first & 1 == 1
        btype = (first >> 1) & 3
        stored_len = 0
        n_tokens = 0
        n_mismatches = 0
        if btype == 0:
            stored_len = m.read_varint_usize("deflate stored len")
            if stored_len > 0xFFFF:
                raise corrupt("deflate: stored len > 65535")
        elif btype in (1, 2):
            n_tokens = m.read_varint_usize("deflate token count")
            n_mismatches = m.read_varint_usize("deflate mismatch count")
            if n_mismatches > n_tokens:
                raise corrupt("deflate: mismatch count exceeds token count")
            total_tokens += n_tokens
            if total_tokens > U64_MAX:
                raise corrupt("deflate: token count overflow")
            if total_tokens > len(payload):
                raise corrupt("deflate: token count exceeds payload")
        else:
            raise corrupt("deflate: reserved BTYPE 3")
        blocks.append(
            BlockDesc(btype, packed, nbits, stored_len, n_tokens, n_mismatches)
        )
        if len(blocks) > len(meta) + 1:
            raise corrupt("deflate: block table runaway")
        if bfinal:
            break

    gaps_len = m.read_varint_usize("deflate gaps length")
    kinds_len = m.read_varint_usize("deflate kinds length")
    lens_len = m.read_varint_usize("deflate lens length")
    rest = m.rest()
    if not rest:
        raise corrupt("deflate: missing tail pad")
    tail_pad = rest[-1]
    body = rest[:-1]
    kinds_at = gaps_len + kinds_len
    lens_at_end = kinds_at + lens_len
    if lens_at_end > len(body):
        raise corrupt("deflate: deviation regions exceed metadata")
    gaps_slice = body[:gaps_len]
    kinds_slice = body[gaps_len:kinds_at]
    lens_slice = body[kinds_at:lens_at_end]
    dists_slice = body[lens_at_end:]
    gaps = ByteCursor(gaps_slice)
    dists = ByteCursor(dists_slice)
    kind_at = 0
    lens_at = 0

    pred = ZlibPredictor(payload, config)
    bw = BitWriter()
    p = 0
    for blk in blocks:
        bw.write_packed_bits(blk.packed, blk.nbits)
        if blk.btype == 0:
            if not bw.is_byte_aligned():
                raise corrupt("deflate: stored header not byte aligned")
            len16 = blk.stored_len & 0xFFFF
            bw.write_bytes_aligned(len16.to_bytes(2, "little"))
            bw.write_bytes_aligned((~len16 & 0xFFFF).to_bytes(2, "little"))
            if p + blk.stored_len > len(payload):
                raise corrupt("deflate: stored block data truncated")
            bw.write_bytes_aligned(payload[p : p + blk.stored_len])
            p += blk.stored_len
            pred.skip_to(p)
        elif blk.btype in (1, 2):
            lit_lens, dist_lens = tables_from_header(
                blk.btype, blk.packed, blk.nbits
            )
            lit_enc = CanonicalEncoder(lit_lens, 15, "deflate lit")
            dist_enc = CanonicalEncoder(dist_lens, 15, "deflate dist")
            mismatches: list[int] = []
            cursor = 0
            for _ in range(blk.n_mismatches):
                gap = gaps.read_varint_usize("deflate gap")
                pos = cursor + gap
                if pos > U64_MAX:
                    raise corrupt("deflate: gap overflow")
                if pos >= blk.n_tokens:
                    raise corrupt("deflate: mismatch past block end")
                mismatches.append(pos)
                cursor = pos + 1
            mi = 0
            for token_index in range(blk.n_tokens):
                predicted = pred.next_token()
                if predicted is None:
                    raise corrupt("deflate: predictor ran past payload")
                is_mismatch = mi < len(mismatches) and mismatches[mi] == token_index
                if is_mismatch:
                    mi += 1
                    if kind_at >= len(kinds_slice):
                        raise corrupt("deflate: mismatch kinds exhausted")
                    kind = kinds_slice[kind_at]
                    kind_at += 1
                    if kind == 0:
                        actual: tuple = ("lit",)
                    elif kind == 1:
                        if lens_at >= len(lens_slice):
                            raise corrupt("deflate: length codes exhausted")
                        code = lens_slice[lens_at]
                        lens_at += 1
                        _lsym, _le, _leb, length = decode_len_code(code)
                        d = dists.read_varint("deflate distance")
                        if d > 0xFFFFFFFF:
                            raise corrupt("deflate: distance out of range")
                        if d == 0 or d > 32768:
                            raise corrupt("deflate: distance out of range")
                        actual = ("match", length, d)
                    else:
                        raise corrupt("deflate: invalid mismatch kind")
                else:
                    actual = predicted
                if actual[0] == "lit":
                    if p >= len(payload):
                        raise corrupt("deflate: literal past payload")
                    sym = payload[p]
                    lit_enc.write_lsb(bw, sym, "deflate literal")
                    p += 1
                else:
                    length = actual[1]
                    distance = actual[2]
                    code = length - 3
                    if code < 0 or code > 255:
                        raise corrupt("deflate: match length out of range")
                    lsym_idx, len_extra, len_extra_bits, length_us = decode_len_code(
                        code
                    )
                    dsym, dist_extra, dist_extra_bits = distance_to_symbol(distance)
                    lit_enc.write_lsb(bw, 257 + lsym_idx, "deflate len")
                    bw.write_bits(len_extra, len_extra_bits)
                    dist_enc.write_lsb(bw, dsym, "deflate dist")
                    bw.write_bits(dist_extra, dist_extra_bits)
                    if p + length_us > len(payload):
                        raise corrupt("deflate: match past payload")
                    p += length_us
                if is_mismatch:
                    pred.resync(p)
            lit_enc.write_lsb(bw, 256, "deflate eob")
        else:
            raise corrupt("deflate: reserved BTYPE 3")
    if (
        kind_at != len(kinds_slice)
        or lens_at != len(lens_slice)
        or gaps.remaining() != 0
        or dists.remaining() != 0
    ):
        raise corrupt("deflate: deviation regions not fully consumed")
    if p != len(payload):
        raise corrupt("deflate: payload not fully consumed")
    out = bw.finish_with_tail_pad(tail_pad)
    if len(out) != stream_len:
        raise corrupt(
            f"deflate: reconstructed {len(out)} bytes, expected {stream_len}"
        )
    return out


def reconstruct_stream(
    stream_len: int, payload: bytes, meta: bytes, meta_mode: int
) -> bytes:
    if meta_mode == META_MODE_EXACT:
        return _reconstruct_exact(stream_len, payload, meta)
    if meta_mode == META_MODE_PREDICTOR:
        return _reconstruct_v2(stream_len, payload, meta)
    raise corrupt(f"deflate: unknown metadata mode {meta_mode}")


@dataclass(slots=True)
class _DecodedStream:
    slices: list[tuple[int, int]]
    raw_off: int
    raw_len: int
    meta_off: int
    meta_len: int
    meta_mode: int


def _slice_from_pool(pool: bytes, off: int, length: int, what: str) -> bytes:
    if off > len(pool) or off + length > len(pool):
        raise corrupt(f"precomp-deflate: {what} range out of bounds")
    return pool[off : off + length]


def decode_payload(
    payload: bytes, expected_len: int, with_modes: bool
) -> bytes:
    c = ByteCursor(payload)
    n_streams = c.read_varint_usize("stream count")
    if n_streams > len(payload) + 1:
        raise corrupt("precomp-deflate: stream count out of range")
    streams: list[_DecodedStream] = []
    slice_total = 0
    raw_total = 0
    meta_total = 0
    for _ in range(n_streams):
        n_slices = c.read_varint_usize("slice count")
        if n_slices == 0 or n_slices > len(payload):
            raise corrupt("precomp-deflate: slice count out of range")
        slices: list[tuple[int, int]] = []
        for _ in range(n_slices):
            off = c.read_varint_usize("slice offset")
            length = c.read_varint_usize("slice len")
            if length == 0:
                raise corrupt("precomp-deflate: zero-length slice")
            end = off + length
            if end > U64_MAX:
                raise corrupt("precomp-deflate: slice overflow")
            if end > expected_len:
                raise corrupt("precomp-deflate: slice past expected length")
            if slices:
                p_off, p_len = slices[-1]
                if off < p_off + p_len:
                    raise corrupt("precomp-deflate: slices out of order")
            slice_total += length
            if slice_total > U64_MAX:
                raise corrupt("precomp-deflate: slice total overflow")
            slices.append((off, length))
        raw_off = c.read_varint_usize("raw offset")
        raw_len = c.read_varint_usize("raw len")
        meta_off = c.read_varint_usize("meta offset")
        meta_len = c.read_varint_usize("meta len")
        if with_modes:
            meta_mode = c.read_u8("stream metadata mode")
            if meta_mode not in (META_MODE_EXACT, META_MODE_PREDICTOR):
                raise corrupt(
                    f"precomp-deflate: unknown stream metadata mode {meta_mode}"
                )
        else:
            meta_mode = META_MODE_EXACT
        raw_total += raw_len
        if raw_total > U64_MAX:
            raise corrupt("precomp-deflate: raw total overflow")
        meta_total += meta_len
        if meta_total > U64_MAX:
            raise corrupt("precomp-deflate: meta total overflow")
        streams.append(
            _DecodedStream(slices, raw_off, raw_len, meta_off, meta_len, meta_mode)
        )
    if slice_total > expected_len:
        raise corrupt("precomp-deflate: slices exceed expected length")
    skeleton_len = expected_len - slice_total
    body = bytes(c.rest())
    body_expected = skeleton_len + raw_total + meta_total
    if body_expected > U64_MAX:
        raise corrupt("precomp-deflate: payload body overflow")
    if len(body) != body_expected:
        raise corrupt(
            f"precomp-deflate: payload body {len(body)} bytes, expected {body_expected}"
        )
    skeleton = body[:skeleton_len]
    raw_pool = body[skeleton_len : skeleton_len + raw_total]
    meta_pool = body[skeleton_len + raw_total :]

    out = bytearray()
    skel_pos = 0
    prev_end = 0
    for stream in streams:
        raw = _slice_from_pool(raw_pool, stream.raw_off, stream.raw_len, "raw")
        meta = _slice_from_pool(meta_pool, stream.meta_off, stream.meta_len, "meta")
        stream_len = sum(length for _off, length in stream.slices)
        if stream_len > U64_MAX:
            raise corrupt("precomp-deflate: slice total overflow")
        stream_bytes = reconstruct_stream(
            stream_len, raw, meta, stream.meta_mode
        )
        bp = 0
        for off, length in stream.slices:
            if off < prev_end:
                raise corrupt("precomp-deflate: interleaved slices")
            if off < len(out):
                raise corrupt("precomp-deflate: slices out of order")
            gap = off - len(out)
            if skel_pos + gap > len(skeleton):
                raise corrupt("precomp-deflate: skeleton underrun")
            out += skeleton[skel_pos : skel_pos + gap]
            skel_pos += gap
            if bp + length > len(stream_bytes):
                raise corrupt("precomp-deflate: slice lengths != stream length")
            out += stream_bytes[bp : bp + length]
            bp += length
            prev_end = off + length
        if bp != len(stream_bytes):
            raise corrupt("precomp-deflate: slice lengths != stream length")
    if len(out) > expected_len:
        raise corrupt("precomp-deflate: decoded length mismatch")
    tail = expected_len - len(out)
    if skel_pos + tail != len(skeleton):
        raise corrupt("precomp-deflate: skeleton size mismatch")
    out += skeleton[skel_pos:]
    if len(out) != expected_len:
        raise corrupt("precomp-deflate: decoded length mismatch")
    return bytes(out)


def decode_precomp_deflate(compressed: bytes, expected_len: int) -> bytes:
    """Decode one ``PCD1``/``PCD2`` container to exactly ``expected_len`` bytes."""
    magic = compressed[:4]
    if magic == PRECOMP_DEFLATE_MAGIC_V1:
        with_modes = False
    elif magic == PRECOMP_DEFLATE_MAGIC:
        with_modes = True
    else:
        raise corrupt("precomp-deflate: bad magic or truncated header")
    mode, payload = decode_xz_container(
        compressed, expected_len, magic, "precomp-deflate"
    )
    if mode != MODE_TRANSFORMED:
        raise corrupt(f"precomp-deflate: unknown container mode {mode}")
    return decode_payload(payload, expected_len, with_modes)


__all__ = [
    "PRECOMP_DEFLATE_MAGIC",
    "PRECOMP_DEFLATE_MAGIC_V1",
    "ZlibPredictor",
    "config_by_id",
    "decode_len_code",
    "decode_payload",
    "decode_precomp_deflate",
    "distance_to_symbol",
    "reconstruct_stream",
    "tables_from_header",
]
