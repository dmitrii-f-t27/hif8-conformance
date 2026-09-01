#!/usr/bin/env python3
"""
HiFloat8 (HiF8) reference model.

Format defined in: Luo et al., "Ascend HiFloat8 Format for Deep Learning",
arXiv:2409.16626v2 (HiSilicon / Huawei), September 2024.
https://arxiv.org/abs/2409.16626

This is an INDEPENDENT reference implementation written from the public paper.
It is not affiliated with, endorsed by, or produced in cooperation with Huawei.

Bit layout (MSB..LSB), 8 bits total:

    S | dot (2..4 bits, prefix code) | exponent Em (D bits) | mantissa (1..3 bits)

Dot prefix code (Table 2 of the paper):

    11   -> D = 4    (Em 4 bits, mantissa 1 bit)
    10   -> D = 3    (Em 3 bits, mantissa 2 bits)
    01   -> D = 2    (Em 2 bits, mantissa 3 bits)
    001  -> D = 1    (Em 1 bit,  mantissa 3 bits)
    0001 -> D = 0    (no Em,     mantissa 3 bits)
    0000 -> DML      (denormal,  mantissa 3 bits)

Exponent is sign-magnitude with a hidden leading magnitude bit fixed to 1
(Table 3): Ei = {Se, 1, Mag[2:end]}, so

    D = 0 -> E = 0
    D = 1 -> E = +-1
    D = 2 -> E = +-[2, 3]
    D = 3 -> E = +-[4, 7]
    D = 4 -> E = +-[8, 15]

Normal   (eq. 1): X = (-1)^S * 2^E * 1.M
Denormal (eq. 2): X = (-1)^S * 2^(M-23) * 1.0, with M in [1, 7] -> 2^-22 .. 2^-16

Special values (Table 4):
    Infinity : S 11 0111 1   (the two largest-magnitude normal patterns)
    NaN      : 1 0000 000
    Zero     : 0 0000 000    (single pattern; +0 and -0 are not distinguished)
"""

from __future__ import annotations

import math
import struct
from typing import Iterable

__all__ = [
    "decode",
    "encode",
    "all_values",
    "NAN_BITS",
    "ZERO_BITS",
    "POS_INF_BITS",
    "NEG_INF_BITS",
    "MAX_NORMAL",
    "MIN_NORMAL",
    "MAX_DENORMAL",
    "MIN_DENORMAL",
]

NAN_BITS = 0b1_0000_000
ZERO_BITS = 0b0_0000_000
POS_INF_BITS = 0b0_11_0111_1
NEG_INF_BITS = 0b1_11_0111_1

MAX_NORMAL = 2.0 ** 15          # 0 11 0111 0
MIN_NORMAL = 2.0 ** -15         # 0 11 1111 0
MAX_DENORMAL = 2.0 ** -16       # 0 0000 111
MIN_DENORMAL = 2.0 ** -22       # 0 0000 001


def _fields(bits: int):
    """Split a HiF8 byte into (sign, kind, D, E, M).

    kind is "normal" or "denormal".
    """
    if not 0 <= bits <= 0xFF:
        raise ValueError(f"HiF8 bit pattern out of range: {bits}")

    sign = (bits >> 7) & 1
    rest = bits & 0x7F  # 7 bits after the sign

    top2 = (rest >> 5) & 0b11
    if top2 == 0b11:
        d, em_w, m_w = 4, 4, 1
        payload = rest & 0b11111
    elif top2 == 0b10:
        d, em_w, m_w = 3, 3, 2
        payload = rest & 0b11111
    elif top2 == 0b01:
        d, em_w, m_w = 2, 2, 3
        payload = rest & 0b11111
    else:  # top2 == 0b00 -> 3- or 4-bit prefix
        top3 = (rest >> 4) & 0b111
        if top3 == 0b001:
            d, em_w, m_w = 1, 1, 3
            payload = rest & 0b1111
        else:  # top3 == 0b000 -> 4-bit prefix
            top4 = (rest >> 3) & 0b1111
            mant = rest & 0b111
            if top4 == 0b0001:
                return sign, "normal", 0, 0, mant
            if top4 == 0b0000:
                return sign, "denormal", None, None, mant
            raise AssertionError("unreachable dot prefix")

    mant = payload & ((1 << m_w) - 1)
    em = (payload >> m_w) & ((1 << em_w) - 1)

    # Sign-magnitude exponent with hidden leading 1.
    se = (em >> (em_w - 1)) & 1
    mag_low = em & ((1 << (em_w - 1)) - 1)
    magnitude = (1 << (em_w - 1)) | mag_low
    e = -magnitude if se else magnitude
    return sign, "normal", d, e, mant


def decode(bits: int) -> float:
    """Decode one HiF8 bit pattern to a Python float (binary64)."""
    if bits == NAN_BITS:
        return math.nan
    if bits == ZERO_BITS:
        return 0.0
    if bits == POS_INF_BITS:
        return math.inf
    if bits == NEG_INF_BITS:
        return -math.inf

    sign, kind, _d, e, m = _fields(bits)
    s = -1.0 if sign else 1.0

    if kind == "denormal":
        # M in [1, 7]; M == 0 is Zero/NaN, handled above.
        return s * (2.0 ** (m - 23))

    # Normal: 1.M scaled by 2^E. Mantissa width depends on the dot value.
    m_w = {0: 3, 1: 3, 2: 3, 3: 2, 4: 1}[_d]
    significand = 1.0 + m / (1 << m_w)
    return s * significand * (2.0 ** e)


def all_values() -> list[tuple[int, float]]:
    """All 256 (bit pattern, decoded value) pairs."""
    return [(b, decode(b)) for b in range(256)]


def _finite_table() -> list[tuple[float, int]]:
    """Sorted (value, bits) for every finite, non-negative pattern."""
    out = []
    for b in range(256):
        if b in (NAN_BITS, POS_INF_BITS, NEG_INF_BITS):
            continue
        v = decode(b)
        if v >= 0.0 and math.isfinite(v):
            out.append((v, b))
    out.sort(key=lambda t: t[0])
    return out


_FINITE = _finite_table()
_FINITE_VALUES = [v for v, _ in _FINITE]
_FINITE_BITS = [b for _, b in _FINITE]


def encode(x: float, *, saturate: bool = True, nan_to_zero: bool = False) -> int:
    """Encode a float to HiF8 using round-half-to-away (TA), the paper's
    forward-pass rounding rule.

    saturate=True  -> overflow saturates to the largest finite magnitude
    saturate=False -> overflow produces Infinity
    nan_to_zero    -> the paper's optional "NaN saturation to zero" mode
    """
    if math.isnan(x):
        return ZERO_BITS if nan_to_zero else NAN_BITS

    sign_bit = 0x80 if math.copysign(1.0, x) < 0 else 0x00

    if math.isinf(x):
        if saturate:
            return sign_bit | 0b0_11_0111_0  # +-2^15, max finite
        return sign_bit | 0b0_11_0111_1

    a = abs(x)
    if a == 0.0:
        return ZERO_BITS  # single zero pattern, sign not preserved

    # Overflow / underflow against the finite grid.
    if a > MAX_NORMAL:
        # Ties-away: exactly halfway between max finite and the next value
        # would still round up, so anything above max finite overflows.
        if saturate:
            return sign_bit | 0b0_11_0111_0
        return sign_bit | 0b0_11_0111_1
    if a < MIN_DENORMAL / 2.0:
        return ZERO_BITS
    if a == MIN_DENORMAL / 2.0:
        # Halfway between 0 and min denormal -> away from zero.
        return sign_bit | 0b0_0000_001

    # Nearest representable magnitude, ties away from zero (larger magnitude).
    lo, hi = 0, len(_FINITE_VALUES) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _FINITE_VALUES[mid] < a:
            lo = mid + 1
        else:
            hi = mid
    upper = lo
    if _FINITE_VALUES[upper] == a:
        return sign_bit | _FINITE_BITS[upper]
    lower = upper - 1
    d_lo = a - _FINITE_VALUES[lower]
    d_hi = _FINITE_VALUES[upper] - a
    chosen = upper if d_hi <= d_lo else lower  # ties -> away from zero
    return sign_bit | _FINITE_BITS[chosen]


def f64_hex(x: float) -> str:
    return "0x" + struct.pack(">d", x).hex()


def bits_bin(bits: int) -> str:
    """Human-readable field split, e.g. '0 11 0111 0'."""
    s = (bits >> 7) & 1
    rest = bits & 0x7F
    top2 = (rest >> 5) & 0b11
    if top2 == 0b11:
        return f"{s} 11 {(rest >> 1) & 0b1111:04b} {rest & 1:01b}"
    if top2 == 0b10:
        return f"{s} 10 {(rest >> 2) & 0b111:03b} {rest & 0b11:02b}"
    if top2 == 0b01:
        return f"{s} 01 {(rest >> 3) & 0b11:02b} {rest & 0b111:03b}"
    top3 = (rest >> 4) & 0b111
    if top3 == 0b001:
        return f"{s} 001 {(rest >> 3) & 1:01b} {rest & 0b111:03b}"
    top4 = (rest >> 3) & 0b1111
    return f"{s} {top4:04b} {rest & 0b111:03b}"
