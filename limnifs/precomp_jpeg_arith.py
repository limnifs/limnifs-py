"""Context-modelled binary arithmetic decoder for ``PCJ2``/``PCJ3``.

Implements the arithmetic stream of spec bit-level/62: a 32-bit LZMA-family
carry-propagating range coder driven by per-component adaptive probability
models over quantized DCT coefficient grids (zigzag order). Mirrors
``precomp_jpeg_arith.rs``.
"""

from __future__ import annotations

from dataclasses import dataclass

from limnifs.error import CorruptError

PROB_BITS = 12
PROB_TOTAL = 1 << PROB_BITS
PROB_HALF = PROB_TOTAL // 2
MAX_MAGNITUDE = 1 << 20
MAX_COEF = 1 << 20

N_BANDS = 8
N_CLASS = 5
N_NCTX = N_CLASS * N_CLASS
N_REM = 8
EXP_LEVELS = 8
MANT_CTX = 64
COUNT_TREE = 64

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1


@dataclass(frozen=True, slots=True)
class BlockGrid:
    """Spatial geometry of one scan component's block grid."""

    w: int
    h: int

    def blocks(self) -> int | None:
        return self.w * self.h


class Prob:
    __slots__ = ("n", "p")

    def __init__(self) -> None:
        self.p = PROB_HALF
        self.n = 0

    def rate(self) -> int:
        if self.n <= 1:
            return 2
        if self.n <= 5:
            return 3
        if self.n <= 21:
            return 4
        return 5

    def update(self, bit: int) -> None:
        p = self.p
        if bit == 0:
            nxt = p + ((PROB_TOTAL - p) >> self.rate())
        else:
            nxt = p - (p >> self.rate())
        if nxt < 1:
            nxt = 1
        elif nxt > PROB_TOTAL - 1:
            nxt = PROB_TOTAL - 1
        self.p = nxt
        self.n = min(self.n + 1, 64)


class RangeDecoder:
    __slots__ = ("code", "data", "overread", "pos", "range")

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self.data = data
        self.pos = 0
        self.code = 0
        self.range = 0xFFFF_FFFF
        self.overread = 0
        for _ in range(5):
            self.code = ((self.code << 8) | self._next_byte()) & 0xFFFF_FFFF

    def _next_byte(self) -> int:
        pos = self.pos
        if pos < len(self.data):
            self.pos = pos + 1
            return self.data[pos]
        self.overread += 1
        return 0

    def decode_bit(self, prob0: int) -> int:
        bound = (self.range >> PROB_BITS) * prob0
        if self.code < bound:
            bit = 0
            self.range = bound
        else:
            bit = 1
            self.code -= bound
            self.range -= bound
        while self.range < (1 << 24):
            self.range <<= 8
            self.code = ((self.code << 8) | self._next_byte()) & 0xFFFF_FFFF
        return bit


class DecodeCoder:
    __slots__ = ("decisions", "fault", "max_decisions", "rc")

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self.max_decisions = len(data) * 8 * 64 + (1 << 20)
        self.rc = RangeDecoder(data)
        self.decisions = 0
        self.fault = False

    def bit(self, model: Prob, _bit_if_encode: int = 0) -> int:
        if self.fault:
            return 0
        if self.decisions >= self.max_decisions:
            self.fault = True
            return 0
        self.decisions += 1
        bit = self.rc.decode_bit(model.p)
        model.update(bit)
        if self.rc.overread > 0:
            self.fault = True
            return 0
        return bit

    def give(self, _value=None) -> int:
        return 0

    def flag_fault(self) -> None:
        self.fault = True

    def faulted(self) -> bool:
        return self.fault


class Models:
    __slots__ = (
        "dc_exp",
        "dc_mant",
        "dc_nz",
        "dc_sign",
        "exp",
        "mant",
        "n_tree",
        "nz",
        "sign",
    )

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


def band_of(k: int) -> int:
    return min(k // 8, N_BANDS - 1)


def class_of_mag(a: int) -> int:
    if a == 0:
        return 0
    if a == 1:
        return 1
    if a <= 3:
        return 2
    if a <= 7:
        return 3
    return 4


def class_of(v: int) -> int:
    return class_of_mag(abs(v))


def rem_bucket(rem: int) -> int:
    if rem == 1:
        return 0
    if rem == 2:
        return 1
    if rem == 3:
        return 2
    if rem == 4:
        return 3
    if rem <= 6:
        return 4
    if rem <= 8:
        return 5
    if rem <= 12:
        return 6
    return 7


def count_bucket(n: int) -> int:
    if n == 0:
        return 0
    if n <= 2:
        return 1
    if n <= 5:
        return 2
    if n <= 10:
        return 3
    return 4


def sign_code(v: int) -> int:
    if v > 0:
        return 1
    if v < 0:
        return 2
    return 0


def log_bucket(a: int) -> int:
    if a == 0:
        return 0
    return min(a.bit_length(), 7)


def dc_activity(left_res: int | None, above_res: int | None) -> int:
    left_log = log_bucket(abs(left_res)) if left_res is not None else 0
    above_log = log_bucket(abs(above_res)) if above_res is not None else 0
    return left_log * 8 + above_log


def predict_dc(
    left: int | None, above: int | None, above_left: int | None
) -> int | None:
    if left is not None and above is not None:
        if above_left is not None:
            lv, av, alv = left, above, above_left
            if alv >= max(lv, av):
                pred = min(lv, av)
            elif alv <= min(lv, av):
                pred = max(lv, av)
            else:
                pred = lv + av - alv
        else:
            s = left + above
            # Rust i64 division truncates toward zero.
            pred = s // 2 if s >= 0 else -((-s) // 2)
    elif left is not None:
        pred = left
    elif above is not None:
        pred = above
    else:
        pred = 0
    if pred < _I32_MIN or pred > _I32_MAX:
        return None
    return pred


def _code_magnitude(
    coder: DecodeCoder, exp: list[Prob], mant: list[Prob], exp_ctx: int
) -> int:
    e = 0
    while True:
        level = min(e, EXP_LEVELS - 1)
        more = coder.bit(exp[exp_ctx * EXP_LEVELS + level])
        if more == 0:
            break
        e += 1
        if e >= 31:
            coder.flag_fault()
            break
    exp_idx = min(e, 7)
    decoded = 0
    for pos in range(e):
        pidx = min(pos, 7)
        bit = coder.bit(mant[exp_idx * 8 + pidx])
        decoded = (decoded << 1) | bit
    mag = (1 << e) | decoded
    if mag > MAX_MAGNITUDE:
        coder.flag_fault()
    return mag


def _code_component(
    coder: DecodeCoder, grid: BlockGrid, coefs: list[int]
) -> None:
    models = Models()
    blocks = grid.w * grid.h
    residuals = [0] * blocks
    nz_counts = [0] * blocks
    w = grid.w
    for bi in range(blocks):
        row = bi // w
        col = bi % w
        base = bi * 64
        cur = [0] * 64
        left_base = base - 64 if col > 0 else None
        above_base = base - w * 64 if row > 0 else None
        above_left_base = (
            base - w * 64 - 64 if col > 0 and row > 0 else None
        )

        # --- DC ---
        left_dc = coefs[left_base] if left_base is not None else None
        above_dc = coefs[above_base] if above_base is not None else None
        above_left_dc = (
            coefs[above_left_base] if above_left_base is not None else None
        )
        pred = predict_dc(left_dc, above_dc, above_left_dc)
        if pred is None:
            coder.flag_fault()
            pred = 0
        left_res = residuals[bi - 1] if left_base is not None else None
        above_res = residuals[bi - w] if above_base is not None else None
        act = dc_activity(left_res, above_res)
        dc_nz = coder.bit(models.dc_nz[act])
        residual = 0
        if dc_nz == 1:
            sign_ctx = (
                sign_code(left_res if left_res is not None else 0) * 3
                + sign_code(above_res if above_res is not None else 0)
            )
            neg = coder.bit(models.dc_sign[sign_ctx])
            mag = _code_magnitude(coder, models.dc_exp, models.dc_mant, act)
            residual = -mag if neg == 1 else mag
        dc = pred + residual
        if dc < _I32_MIN or dc > _I32_MAX:
            coder.flag_fault()
            dc = 0
        cur[0] = dc
        residuals[bi] = (
            residual if _I32_MIN <= residual <= _I32_MAX else 0
        )

        # --- AC: count of nonzeros (0..=63), 6-bit tree ---
        count_ctx = count_bucket(
            nz_counts[bi - 1] if left_base is not None else 0
        ) * 5 + count_bucket(
            nz_counts[bi - w] if above_base is not None else 0
        )
        n = 0
        node = 1
        for _ in range(6):
            bit = coder.bit(models.n_tree[count_ctx * COUNT_TREE + node])
            node = node * 2 + bit
            n = (n << 1) | bit
        nz_counts[bi] = min(n, 63)

        # --- AC coefficients ---
        remaining = n
        prev_nonzero = False
        for k in range(1, 64):
            if remaining == 0:
                break
            slots_left = 64 - k
            if remaining > slots_left:
                coder.flag_fault()
                break
            band = band_of(k)
            left_val = coefs[left_base + k] if left_base is not None else 0
            above_val = coefs[above_base + k] if above_base is not None else 0
            lclass = class_of(left_val)
            aclass = class_of(above_val)
            nctx = lclass * N_CLASS + aclass
            if remaining == slots_left:
                nonzero = 1
            else:
                rem_b = rem_bucket(remaining)
                ctx = (
                    ((band * N_REM + rem_b) * N_NCTX + nctx) * 2
                    + (1 if prev_nonzero else 0)
                )
                nonzero = coder.bit(models.nz[ctx])
            if nonzero == 0:
                prev_nonzero = False
                continue
            sctx = sign_code(left_val) * 3 + sign_code(above_val)
            neg = coder.bit(models.sign[band * 9 + sctx])
            mag = _code_magnitude(
                coder, models.exp, models.mant, band * N_NCTX + nctx
            )
            if mag > _I32_MAX:
                v = 0
            else:
                v = -mag if neg == 1 else mag
            cur[k] = v
            prev_nonzero = True
            remaining -= 1

        if coder.faulted():
            return
        coefs[base : base + 64] = cur


def decode(
    data: bytes | bytearray | memoryview, grids: list[BlockGrid]
) -> list[list[int]]:
    """Decode an arithmetic-coded stream into per-component coefficient grids.

    Returns flat ``blocks * 64`` arrays in grid order.
    """
    out: list[list[int]] = []
    for grid in grids:
        blocks = grid.blocks()
        if blocks is None or blocks < 0:
            raise CorruptError("precomp-jpeg: arith grid overflow")
        out.append([0] * (blocks * 64))
    coder = DecodeCoder(data)
    for si, grid in enumerate(grids):
        _code_component(coder, grid, out[si])
        if coder.faulted():
            raise CorruptError("precomp-jpeg: arith stream rejected")
    return out


__all__ = [
    "MAX_COEF",
    "MAX_MAGNITUDE",
    "BlockGrid",
    "decode",
]
