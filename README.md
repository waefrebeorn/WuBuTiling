# WuBu Tiling

**WuBu Tiling** is the treatment of a GEMM's *tile-grid traversal order* as a first-class
tuning parameter alongside tile shape. A product `C[m×n] = A[m×k] · B[k×n]` is cut into a grid
of `mt × nt` tiles and `kt`-deep k-slices; the grid is then visited either row-major or in
**Z order** — the quadtree walk of the same grid, half-splitting both axes until single tiles.
Z order keeps consecutive tiles close in *both* axes instead of only one, which is the property
that keeps a tile's working set resident for its successor.

This repo exists to **measure that idea instead of asserting it** — every
`(mt, nt, kt, order)` combination is swept on the machine in front of you and printed with its
GFLOPS and its spread.

## Measured, on this laptop

Intel i7-14650HX (8 P + 8 E), single-threaded, `-O3 -march=native`, gcc 13.3, float32,
200 configurations per size:

| size | best GFLOPS | config | worst | spread |
|---|---|---|---|---|
| 512³ | **43.68** | 128×128×16, z | 9.23 | 4.7× |
| 1024³ | **32.74** | 32×128×16, row | 8.50 | 3.9× |

Two things follow, and the second is the interesting one.

**1. The configuration space is worth 4×.** Tile shape alone spans 9.2 → 43.7 GFLOPS at 512³.
Any single hardcoded tile shape is leaving a factor of up to 4.7 on the table for this kernel.

**2. The Z-order hypothesis did not survive its own test.** Z order was best by 0.1 % at 512³
(43.68 vs 43.64, inside run-to-run noise) and *lost* at 1024³, where the winner is plain
row-major (32.74). WuBu Tiling's distinguishing claim — that the quadtree traversal buys
locality a linear traversal does not — is **not supported on this kernel and CPU**. It is
recorded here as a negative result, not deleted, because the harness that refuted it is the
useful artifact.

A likely reason, stated as a hypothesis rather than a finding: the i-k-j nest streams one row of
`B` per row of `A`, so the tile shape already determines the reuse and the *order between tiles*
matters only when the working set exceeds a cache level; at 1024³ the whole of `B` (4 MB) is
close to L2, so the traversal has little left to optimise.

## Honest about the kernel

The kernel here is **plain C with a scalar i-k-j inner loop** — no SIMD, no threading, no
packing. 43 GFLOPS is a floor for a C kernel of this shape, and an optimised BLAS will beat it
by more than an order of magnitude. That is deliberate: this repo measures *tile geometry and
traversal*, and a hand-tuned microkernel would change the thing being measured. Do not read
these numbers as a claim about peak performance.

## Reproduce

```
make                # builds build/tile_sweep and build/test_tiling
make test           # 487 checks: every config vs an untiled reference, both orders
make sweep          # the 512³ table
./build/tile_sweep 1024        # ~5 min for all 200 configurations
./build/tile_sweep 1024 csv    # machine-readable
```

The test is the part that matters: it compares each configuration against an untiled `i-k-j`
product and asserts each traversal visits the tile grid exactly once and covers the same tile
set as the other order. A traversal that double-visits one tile and skips another still produces
plausible numbers on random data, which is why both a value check and a coverage check exist.

## What is not claimed

Prior art is deep and this repo does not pretend otherwise: blocked tiling (Dongarra-era, and
BLIS's parameterised blocking), cache-oblivious recursive blocking (Frigo, Leiserson, Prokop,
Ramachandran 1999), Morton/Z-order curve traversals (from image processing onward), and
autotuning of GEMM tile parameters (ATLAS, and every OpenTuner/XGBoost-based tuner since).
The term **WuBu Tiling** names the specific combination used here — quadtree-ordered tile-grid
traversal swept jointly with tile shape and measured against a row-major baseline — and makes
no claim of being first. See `THIRD_PARTY.md`.

## Provenance

The Z-order traversal came out of auditing a third-party quadtree art project for its
compatibility-gridding cost ([`art-project-1-shared`](https://github.com/mathMakesArt/art-project-1-shared));
the fork's `cpp/docs/COMPLEXITY-NOTE.md` records what that structure costs and which of
its proposed reductions were refuted by measurement. Using a quadtree as a *scheduling*
device for a GEMM rather than as a *picture* container is the translation this repo tests.

## Licence

WaefreBeorn Umbrella License v3.0 — see `LICENSE`. No third-party code is vendored.
