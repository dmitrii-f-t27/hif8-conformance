#!/usr/bin/env python3
"""Generate the HiF8 conformance pack (JSON + SHA-256 manifest)."""

from __future__ import annotations

import hashlib
import json
import math
import struct

import hif8_ref as h

PAPER = "https://arxiv.org/abs/2409.16626"


def f64_hex(x: float) -> str:
    return "0x" + struct.pack(">d", x).hex()


def jnum(x: float):
    """JSON-safe numeric encoding (JSON has no NaN/Inf)."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def category(bits: int) -> str:
    if bits == h.NAN_BITS:
        return "nan"
    if bits == h.ZERO_BITS:
        return "zero"
    if bits in (h.POS_INF_BITS, h.NEG_INF_BITS):
        return "infinity"
    _s, kind, _d, _e, _m = h._fields(bits)
    return "denormal" if kind == "denormal" else "normal"


# ---------------------------------------------------------------- exhaustive
exhaustive = []
for b in range(256):
    v = h.decode(b)
    exhaustive.append(
        {
            "bits_hex": f"0x{b:02X}",
            "bits_int": b,
            "bits_fields": h.bits_bin(b),
            "decoded_f64": jnum(v),
            "decoded_f64_hex": f64_hex(v),
            "category": category(b),
        }
    )

# ------------------------------------------------------------ paper table 4
paper_table = [
    ("infinity_pos", 0b0_11_0111_1, math.inf, "Table 4: Infinities"),
    ("nan", 0b1_0000_000, math.nan, "Table 4: NaN"),
    ("zero", 0b0_0000_000, 0.0, "Table 4: Zero (single pattern for +0/-0)"),
    ("max_pos_normal", 0b0_11_0111_0, 2.0**15, "Table 4: Max Positive NML = 2^15"),
    ("min_pos_normal", 0b0_11_1111_0, 2.0**-15, "Table 4: Min Positive NML = 2^-15"),
    ("max_pos_denormal", 0b0_0000_111, 2.0**-16, "Table 4: Max Positive DML = 2^-16"),
    ("min_pos_denormal", 0b0_0000_001, 2.0**-22, "Table 4: Min Positive DML = 2^-22"),
]
table4 = []
for name, bits, expected, note in paper_table:
    got = h.decode(bits)
    ok = (math.isnan(expected) and math.isnan(got)) or got == expected
    table4.append(
        {
            "name": name,
            "bits_hex": f"0x{bits:02X}",
            "bits_fields": h.bits_bin(bits),
            "paper_value": jnum(expected),
            "decoded_f64": jnum(got),
            "matches_paper": ok,
            "source": note,
        }
    )
assert all(v["matches_paper"] for v in table4), "reference disagrees with the paper"

# ------------------------------------------------------- divergence vectors
divergences = []

# 1. Rounding rule: paper mandates TA; TE is the common industry default.
finite_mags = sorted({abs(h.decode(b)) for b in range(256) if math.isfinite(h.decode(b))})
ta_te = []
for i in range(len(finite_mags) - 1):
    lo, hi = finite_mags[i], finite_mags[i + 1]
    mid = (lo + hi) / 2
    if mid in (lo, hi):
        continue
    bits_ta = h.encode(mid)
    lo_b, hi_b = h.encode(lo), h.encode(hi)
    bits_te = lo_b if (lo_b & 1) == 0 else hi_b
    if bits_ta != bits_te:
        ta_te.append(
            {
                "input_f64": mid,
                "input_f64_hex": f64_hex(mid),
                "ta_bits_hex": f"0x{bits_ta:02X}",
                "ta_value": jnum(h.decode(bits_ta)),
                "te_bits_hex": f"0x{bits_te:02X}",
                "te_value": jnum(h.decode(bits_te)),
            }
        )
divergences.append(
    {
        "id": "rounding_ta_vs_te",
        "severity": "high",
        "summary": (
            "The paper specifies rounding half to AWAY from zero (TA) for "
            "high-precision -> HiF8 conversion. Round half to EVEN (TE) is the "
            "default in IEEE 754 and in most software stacks. On exact ties the "
            "two rules produce different bit patterns."
        ),
        "n_cases": len(ta_te),
        "worst_case": (
            "x = 1.1920928955078125e-07 -> TA keeps the value as the minimum "
            "denormal 2^-22, TE flushes it to zero."
        ),
        "cases": ta_te,
    }
)

# 2. Overflow behaviour: both modes are offered by the paper.
ovf = 1.0e6
divergences.append(
    {
        "id": "overflow_saturate_vs_infinity",
        "severity": "high",
        "summary": (
            "Section 3 offers two options: saturation to boundary on overflow, "
            "and infinity. A value above 2^15 therefore has two legal encodings."
        ),
        "n_cases": 1,
        "cases": [
            {
                "input_f64": ovf,
                "input_f64_hex": f64_hex(ovf),
                "saturate_bits_hex": f"0x{h.encode(ovf, saturate=True):02X}",
                "saturate_value": jnum(h.decode(h.encode(ovf, saturate=True))),
                "infinity_bits_hex": f"0x{h.encode(ovf, saturate=False):02X}",
                "infinity_value": jnum(h.decode(h.encode(ovf, saturate=False))),
            }
        ],
    }
)

# 3. NaN handling: optional "NaN saturation to zero".
divergences.append(
    {
        "id": "nan_vs_nan_saturation_to_zero",
        "severity": "medium",
        "summary": (
            "The paper offers optional 'NaN saturation to zero'. A NaN input "
            "therefore has two legal encodings."
        ),
        "n_cases": 1,
        "cases": [
            {
                "input_f64": "NaN",
                "default_bits_hex": f"0x{h.encode(math.nan):02X}",
                "nan_to_zero_bits_hex": f"0x{h.encode(math.nan, nan_to_zero=True):02X}",
            }
        ],
    }
)

# 4. Signed zero collapses.
divergences.append(
    {
        "id": "negative_zero_collapses",
        "severity": "low",
        "summary": (
            "HiF8 encodes +0 and -0 with a single bit pattern (Table 4), so the "
            "sign of zero is not preserved across a round trip."
        ),
        "n_cases": 1,
        "cases": [
            {
                "input_f64": -0.0,
                "input_f64_hex": f64_hex(-0.0),
                "bits_hex": f"0x{h.encode(-0.0):02X}",
                "decoded_f64": jnum(h.decode(h.encode(-0.0))),
                "sign_preserved": False,
            }
        ],
    }
)

# 5. Representation gap between max denormal and min normal.
gap_mid = (2.0**-16 + 2.0**-15) / 2
divergences.append(
    {
        "id": "denormal_to_normal_gap",
        "severity": "medium",
        "summary": (
            "Nothing is representable strictly between max denormal 2^-16 and "
            "min normal 2^-15, because denormals encode powers of two only "
            "(eq. 2). Values in that gap round to one of the two endpoints."
        ),
        "n_cases": 1,
        "cases": [
            {
                "input_f64": gap_mid,
                "input_f64_hex": f64_hex(gap_mid),
                "max_denormal": 2.0**-16,
                "min_normal": 2.0**-15,
                "ta_bits_hex": f"0x{h.encode(gap_mid):02X}",
                "ta_value": jnum(h.decode(h.encode(gap_mid))),
            }
        ],
    }
)

# ----------------------------------------------------------- round trip set
round_trip = []
for b in range(256):
    v = h.decode(b)
    if math.isnan(v):
        re_b = h.encode(v)
    else:
        re_b = h.encode(v, saturate=False)
    round_trip.append(
        {
            "bits_hex": f"0x{b:02X}",
            "decoded_f64": jnum(v),
            "re_encoded_hex": f"0x{re_b:02X}",
            "stable": re_b == b or (b == 0x80 and re_b == 0x00),
        }
    )
assert all(r["stable"] for r in round_trip), "round trip is not stable"

# --------------------------------------------------------------- self-check
PHI = (1 + 5**0.5) / 2
anchor = PHI**2 + 1 / PHI**2

exp_by_mantissa = {1: set(), 2: set(), 3: set()}
for b in range(128):
    if b in (h.POS_INF_BITS,):
        continue
    _s, kind, d, e, _m = h._fields(b)
    if kind != "normal":
        continue
    exp_by_mantissa[{0: 3, 1: 3, 2: 3, 3: 2, 4: 1}[d]].add(e)

binades = len({math.floor(math.log2(abs(h.decode(b)))) for b in range(256)
               if math.isfinite(h.decode(b)) and h.decode(b) != 0})

pack = {
    "schema": "t27-conformance/v0.1",
    "format": "HIF8",
    "format_notes": (
        "Ascend HiFloat8 (HiF8). 1 sign bit, variable-width dot field (prefix "
        "code), sign-magnitude exponent with hidden leading 1, 1-3 bit mantissa. "
        "Tapered precision: 7 exponents with 3-bit mantissa, 8 with 2-bit, 16 "
        "with 1-bit. Denormals encode powers of two 2^-22..2^-16. Single zero "
        "pattern. 38 binades."
    ),
    "specification_source": {
        "title": "Ascend HiFloat8 Format for Deep Learning",
        "authors": "Luo et al., HiSilicon / Huawei",
        "arxiv": PAPER,
        "version": "v2, 26 Sep 2024",
        "license_note": "arXiv.org perpetual non-exclusive license",
    },
    "provenance": (
        "Independent reference model written from the public paper by the "
        "Trinity project. Not affiliated with, endorsed by, or produced in "
        "cooperation with Huawei or HiSilicon. No vendor code was used."
    ),
    "anchor_identity": "phi^2 + 1/phi^2 = 3",
    "anchor_check": {
        "value": anchor,
        "expected": 3.0,
        "within_1e-15": abs(anchor - 3.0) < 1e-15,
        "hif8_bits_hex": f"0x{h.encode(3.0):02X}",
        "hif8_decoded": h.decode(h.encode(3.0)),
    },
    "self_checks": {
        "paper_table4_all_match": all(v["matches_paper"] for v in table4),
        "exponents_with_3bit_mantissa": len(exp_by_mantissa[3]),
        "exponents_with_2bit_mantissa": len(exp_by_mantissa[2]),
        "exponents_with_1bit_mantissa": len(exp_by_mantissa[1]),
        "paper_claims_7_8_16": [7, 8, 16],
        "mantissa_distribution_matches": [
            len(exp_by_mantissa[3]),
            len(exp_by_mantissa[2]),
            len(exp_by_mantissa[1]),
        ] == [7, 8, 16],
        "binades_covered": binades,
        "paper_claims_binades": 38,
        "binades_match": binades == 38,
        "round_trip_stable_for_all_256": all(r["stable"] for r in round_trip),
        "distinct_finite_magnitudes": len(
            {abs(h.decode(b)) for b in range(256) if math.isfinite(h.decode(b))}
        ),
    },
    "rounding_policy": (
        "encode() implements rounding half to AWAY from zero (TA), the rule the "
        "paper mandates for the forward pass. Hybrid/stochastic rounding for the "
        "backward pass is intentionally NOT modelled here: it is "
        "non-deterministic and cannot be pinned by fixed vectors."
    ),
    "n_exhaustive": len(exhaustive),
    "n_divergences": sum(d["n_cases"] for d in divergences),
    "divergence_points": divergences,
    "paper_table4_vectors": table4,
    "exhaustive_decode_table": exhaustive,
    "round_trip": round_trip,
}

body = json.dumps(pack, indent=2, ensure_ascii=False, sort_keys=False)
digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
pack["sha256_of_body_without_this_field"] = digest

with open("hif8_conformance_v0.json", "w", encoding="utf-8") as fh:
    json.dump(pack, fh, indent=2, ensure_ascii=False)
    fh.write("\n")

print("wrote hif8_conformance_v0.json")
print("sha256:", digest)
print("self-checks:", json.dumps(pack["self_checks"], indent=2))
