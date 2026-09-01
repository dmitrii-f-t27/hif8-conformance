#!/usr/bin/env python3
"""
Independent verifier for the HiF8 conformance pack.

Re-derives every vector from the reference model and checks it against the
published JSON, then re-computes the SHA-256 of the pack body. Exits non-zero
on any mismatch, so it can be used as a CI gate.

    python3 verify_pack.py [hif8_conformance_v0.json]
"""

from __future__ import annotations

import hashlib
import json
import math
import sys

import hif8_ref as h


def unjnum(x):
    if x == "NaN":
        return math.nan
    if x == "Infinity":
        return math.inf
    if x == "-Infinity":
        return -math.inf
    return x


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
    return a == b


def main(path: str) -> int:
    with open(path, encoding="utf-8") as fh:
        pack = json.load(fh)

    failures: list[str] = []

    # 1. Exhaustive decode table.
    for row in pack["exhaustive_decode_table"]:
        bits = row["bits_int"]
        want = unjnum(row["decoded_f64"])
        got = h.decode(bits)
        if not same(want, got):
            failures.append(f"decode 0x{bits:02X}: pack={want!r} ref={got!r}")

    # 2. Paper Table 4.
    for row in pack["paper_table4_vectors"]:
        bits = int(row["bits_hex"], 16)
        want = unjnum(row["paper_value"])
        got = h.decode(bits)
        if not same(want, got):
            failures.append(f"table4 {row['name']}: paper={want!r} ref={got!r}")

    # 3. Divergence vectors.
    for group in pack["divergence_points"]:
        gid = group["id"]
        for case in group["cases"]:
            if gid == "rounding_ta_vs_te":
                x = case["input_f64"]
                got = h.encode(x)
                want = int(case["ta_bits_hex"], 16)
                if got != want:
                    failures.append(f"{gid} x={x!r}: pack=0x{want:02X} ref=0x{got:02X}")
            elif gid == "overflow_saturate_vs_infinity":
                x = case["input_f64"]
                for mode, key in ((True, "saturate_bits_hex"), (False, "infinity_bits_hex")):
                    got = h.encode(x, saturate=mode)
                    want = int(case[key], 16)
                    if got != want:
                        failures.append(f"{gid} saturate={mode}: pack=0x{want:02X} ref=0x{got:02X}")
            elif gid == "nan_vs_nan_saturation_to_zero":
                for flag, key in ((False, "default_bits_hex"), (True, "nan_to_zero_bits_hex")):
                    got = h.encode(math.nan, nan_to_zero=flag)
                    want = int(case[key], 16)
                    if got != want:
                        failures.append(f"{gid} nan_to_zero={flag}: pack=0x{want:02X} ref=0x{got:02X}")
            elif gid == "negative_zero_collapses":
                got = h.encode(-0.0)
                want = int(case["bits_hex"], 16)
                if got != want:
                    failures.append(f"{gid}: pack=0x{want:02X} ref=0x{got:02X}")
            elif gid == "denormal_to_normal_gap":
                got = h.encode(case["input_f64"])
                want = int(case["ta_bits_hex"], 16)
                if got != want:
                    failures.append(f"{gid}: pack=0x{want:02X} ref=0x{got:02X}")

    # 4. Round-trip stability.
    for row in pack["round_trip"]:
        bits = int(row["bits_hex"], 16)
        v = h.decode(bits)
        re_b = h.encode(v) if math.isnan(v) else h.encode(v, saturate=False)
        if f"0x{re_b:02X}" != row["re_encoded_hex"]:
            failures.append(f"round-trip 0x{bits:02X}: pack={row['re_encoded_hex']} ref=0x{re_b:02X}")

    # 5. Self-check block still true.
    sc = pack["self_checks"]
    for key in (
        "paper_table4_all_match",
        "mantissa_distribution_matches",
        "binades_match",
        "round_trip_stable_for_all_256",
    ):
        if not sc.get(key):
            failures.append(f"self_check {key} is not true")

    # 6. SHA-256 of the body.
    stated = pack.get("sha256_of_body_without_this_field")
    body = {k: v for k, v in pack.items() if k != "sha256_of_body_without_this_field"}
    recomputed = hashlib.sha256(
        json.dumps(body, indent=2, ensure_ascii=False, sort_keys=False).encode("utf-8")
    ).hexdigest()
    if stated != recomputed:
        failures.append(f"sha256 mismatch: stated={stated} recomputed={recomputed}")

    n = (
        len(pack["exhaustive_decode_table"])
        + len(pack["paper_table4_vectors"])
        + sum(len(g["cases"]) for g in pack["divergence_points"])
        + len(pack["round_trip"])
    )
    if failures:
        print(f"FAIL: {len(failures)} mismatch(es) across {n} checks")
        for f in failures[:20]:
            print("  -", f)
        return 1

    print(f"PASS: {n} checks re-derived and matched")
    print(f"  sha256: {recomputed}")
    print(f"  binades: {sc['binades_covered']} (paper: {sc['paper_claims_binades']})")
    print(
        "  mantissa distribution: "
        f"{sc['exponents_with_3bit_mantissa']}/"
        f"{sc['exponents_with_2bit_mantissa']}/"
        f"{sc['exponents_with_1bit_mantissa']} (paper: 7/8/16)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "hif8_conformance_v0.json"))
