# HiF8 conformance pack

An open, executable reference for **HiFloat8 (HiF8)** — the 8-bit tapered-precision
float described in [*Ascend HiFloat8 Format for Deep Learning*](https://arxiv.org/abs/2409.16626)
(Luo et al., HiSilicon / Huawei, arXiv:2409.16626v2).

The paper defines the format precisely and in prose. This repository turns that
prose into something a machine can check: a reference decoder/encoder, an
exhaustive table of all 256 bit patterns, and vectors pinning the places where
two honest implementations will disagree.

**Not affiliated with, endorsed by, or produced in cooperation with Huawei or
HiSilicon.** Written independently from the public paper. No vendor code was
used. Corrections are welcome — open an issue.

## Verify it in ten seconds

No dependencies, standard library only:

```bash
python3 verify_pack.py
```

```
PASS: 586 checks re-derived and matched
  sha256: d6dfe8f7ccecc3a68192a0d7b75f3ed73a520668237fddb2b9476b65da1b5db8
  binades: 38 (paper: 38)
  mantissa distribution: 7/8/16 (paper: 7/8/16)
```

The verifier re-derives every vector from the reference model, compares it with
the published JSON, and re-computes the pack's SHA-256. It exits non-zero on any
mismatch, so you can drop it straight into CI.

## What is in the pack

`hif8_conformance_v0.json` (~100 KB):

| Section | Contents |
|---|---|
| `exhaustive_decode_table` | All **256** bit patterns → exact binary64 value, with the field split (`0 11 0111 0`) and category |
| `paper_table4_vectors` | The seven values published in Table 4 of the paper, checked against the reference |
| `divergence_points` | 67 vectors covering five places where implementations can legally differ |
| `round_trip` | decode → encode stability for every pattern |
| `self_checks` | Independent re-derivation of the paper's own claims |

### Independent confirmation of the paper's claims

The reference model reproduces, from the bit definitions alone:

- **38 binades** of dynamic range (paper: "from 31 to 38 binades")
- **7 / 8 / 16** exponent values carrying 3- / 2- / 1-bit mantissas (paper: same)
- 127 distinct finite magnitudes, single zero pattern, 2 infinity patterns, 1 NaN

## The divergence points

This is the part worth reading. All five are *legal* — the paper permits them, or
the surrounding ecosystem defaults elsewhere. That is exactly why they need
pinning: nothing errors out, results just quietly differ.

### 1. Rounding: half-to-away (paper) vs half-to-even (everyone else) — 63 cases

Section 3 mandates **rounding half to away from zero (TA)** for converting
high-precision values into HiF8. IEEE 754 and most software stacks default to
**round half to even (TE)**. On exact ties the two rules produce different bytes.

The sharpest case sits at the bottom of the range:

```
x = 1.1920928955078125e-07   (exactly half of the minimum denormal)
  TA (paper)  -> 0x01 = 2.384185791015625e-07   value survives
  TE (default)-> 0x00 = 0.0                     value is flushed to zero
```

A gradient that one implementation keeps, another zeroes.

### 2. Overflow: saturate or infinity

Section 3 offers "saturation to boundary upon overflow" *and* infinity encoding.
So `1e6` legally encodes as either `0x6E` (2^15, saturated) or `0x6F` (Inf).
Same input, same spec, two different bytes.

### 3. NaN: propagate or flush

The paper also offers "NaN saturation to zero". A NaN input therefore encodes as
either `0x80` (NaN) or `0x00` (zero).

### 4. Signed zero collapses

HiF8 spends a single bit pattern on zero (Table 4). `-0.0` round-trips to `+0.0`;
the sign is gone.

### 5. A gap between denormals and normals

Denormals encode powers of two only (eq. 2), so nothing is representable strictly
between max denormal `2^-16` and min normal `2^-15`. Everything in that gap
lands on one of the two endpoints.

## Format summary

8 bits: sign, a variable-width *dot* field (prefix code), a sign-magnitude
exponent with a hidden leading 1, and a 1–3 bit mantissa.

```
dot  11  -> D=4, exponent ±[8,15], 1-bit mantissa
dot  10  -> D=3, exponent ±[4,7],  2-bit mantissa
dot  01  -> D=2, exponent ±[2,3],  3-bit mantissa
dot 001  -> D=1, exponent ±1,      3-bit mantissa
dot 0001 -> D=0, exponent 0,       3-bit mantissa
dot 0000 -> denormal: X = ±2^(M-23), M ∈ [1,7]  → 2^-22 … 2^-16
```

Normal values: `X = (-1)^S × 2^E × 1.M`.

## Files

| File | |
|---|---|
| `hif8_ref.py` | Reference decoder/encoder, no dependencies |
| `hif8_conformance_v0.json` | The pack |
| `gen_pack.py` | Regenerates the pack from the reference |
| `verify_pack.py` | Independent verifier / CI gate |

## Why this exists

We build [Trinity](https://github.com/gHashTag/t27): one machine-readable spec
emits synthesizable Verilog, C, Rust and a bit-exact reference model, plus
conformance vectors for numeric formats — 109 catalogued, 89 bit-exact. Every new
low-precision format (FP8, OCP MX, NVFP4, ternary, and now HiF8) adds places where
software and silicon can silently disagree. Cataloguing them is the work.

A previous pass over Google's `ml_dtypes` surfaced an FP8 E4M3 overflow
divergence; the maintainer asked us to file it upstream
([jax-ml/ml_dtypes#400](https://github.com/jax-ml/ml_dtypes/issues/400)).
This pack is the same exercise applied to HiF8.

## License

Code and vectors: MIT. The format specification belongs to its authors; this
repository only implements what the public paper describes.
