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

Intel i7-14650HX (8 P + 8 E), single-threaded, `-O3 -march=native`, gcc 13.3, float32.

**Flat tiling, 400 configurations per size** (tile shape × order × k-loop placement):

| size | best GFLOPS | config | worst | spread |
|---|---|---|---|---|
| 512³ | **43.18** | 16×128×16, row, k-outer | 8.75 | 4.9× |
| 1024³ | **32.74** | 32×128×16, row, k-outer | 8.50 | 3.9× |

Best of each (order, loop placement) pairing at 512³ — this is the table that killed my own
hypothesis:

| order | k-outer | tile-outer |
|---|---|---|
| row | **43.18** (16×128×16) | 32.11 (32×128×128) |
| z | 43.07 (8×128×16) | 32.09 (64×128×16) |

I predicted that putting the k-loop *inside* the tile walk — so a tile's C block stays resident
and the traversal has something to influence — would give Z order its fair chance. It does not:
tile-outer is **25 % slower** in both orders, and under it row and Z are identical to 0.06 %
(32.11 vs 32.09). The k-outer placement is simply the better loop nest, and moving it costs
performance without changing the answer. Z order never wins under either placement.

**The microkernel changes the premise, and the curve still does not win.** `WUBU_LOOP_MICRO`
runs an 8×8 AVX2/FMA register-blocked kernel over a `jc → kc → ic` nest (`src/wubu_kernel_avx2.c`,
no packing yet). Scalar baseline is the best flat configuration at each size:

| size | scalar (16×128×16, row, k) | microkernel | gain | micro in **Z order** | z/row |
|---|---|---|---|---|---|
| 512³ | 39.54 | **108.74** | 2.75× | 106.47 | 0.979 |
| 1024³ | 34.36 | **88.06** | 2.56× | 87.22 | 0.990 |
| 2048³ | 34.09 | **81.15** | 2.38× | 83.34 | 1.027 |

The third row of that table is the experiment the whole repo was built to run. With a kernel that
is no longer memory-bound, the traversal finally has a compute-bound block to schedule — and Z
order still returns **−2 %, −1 %, +2.7 %**, i.e. nothing that survives a repeat. That is now three
refutations under three different premises: scalar k-outer, scalar tile-outer, and AVX2
compute-bound.

**Packing is what finally pays.** `WUBU_LOOP_PACKED` runs a BLIS-shaped `jc → pc → ic` nest with
a packed B panel and a packed 8-row A strip:

| size | scalar | microkernel | **packed** | packed/scalar | packed/micro |
|---|---|---|---|---|---|
| 512³ | 38.24 | 108.28 | **120.06** | 3.14× | 1.11× |
| 1024³ | 33.47 | 88.32 | **116.53** | 3.48× | 1.32× |
| 2048³ | 33.72 | 80.58 | **109.22** | 3.24× | 1.36× |

Two attempts died on the way there and both are kept in the code's comments, because each was a
plausible shape that arithmetic rejected: `i`-outer/`j`-inner packing re-read **all of B once per
8-row A strip** (M/8 passes — 0.58× of the plain microkernel), and packing the **whole K** at once
lost at 512³ (0.87×) because the panel stopped fitting what the slice loop wants resident. Only
`jc → pc → ic`, with the panel sized by `kc`, wins at every size.

**Three ideas were tested and all three lost.** With the flat path allowed to pick its own
winner *at every size* (so nothing is compared against a straw man), and the recursive path
allowed its own leaf:

| size | flat winner | flat GFLOPS | recursive best | rec/flat |
|---|---|---|---|---|
| 256³ | 128×128×32 row | 45.84 | 29.24 | 0.64 |
| 512³ | 32×128×16 z | 43.66 | 27.66 | 0.63 |
| 1024³ | 64×128×32 row | 34.71 | 25.45 | 0.73 |
| 2048³ | 16×128×32 row | 34.39 | 23.99 | 0.70 |

**1. The configuration space is worth 4×.** Tile shape alone spans 9.2 → 43.7 GFLOPS at 512³.
Any single hardcoded shape leaves up to 4.7× on the table for this kernel. This is the
repo's most defensible result: not a new algorithm, a measured map.

**2. Quadtree (Z) traversal: refuted twice.** Best by 0.3 % at 512³ (43.07 vs 43.18, inside
run-to-run noise), loses at 1024³. The fair-play attempt above — tile-outer, the placement where
the traversal should matter — cost 25 % and left the two orders tied to 0.06 %. No placement
tested gives the curve anything to win.

**3. Cache-oblivious recursion: refuted on this kernel.** Halving the largest dimension
(Frigo-style, leaf size as the only knob) is uniformly 1.4–1.6× *slower* than a measured flat
tile. The literature explains why this is not a contradiction: recursion removes tuning, it does
not add speed, so it competes only against untuned baselines — and the flat side here is tuned.

None of the three is deleted from the code. They are selectable (`WUBU_ORDER_Z`,
`WUBU_LOOP_TILE_OUTER`, `WUBU_LOOP_RECURSIVE`) and the harness that refuted them ships with them.

**Threading: 8 threads, not 24.** `WUBU_LOOP_PACKED_MT` parallelises the A-strip loop (disjoint
C row bands, per-thread pack buffers), best of three runs per point:

| threads | 1 | 2 | 4 | 6 | **8** | 12 | 16 | 24 |
|---|---|---|---|---|---|---|---|---|
| 1024³ | 118.2 | 211.7 | 345.9 | 343.2 | **382.9** | 295.8 | 328.7 | 352.1 |
| 2048³ | 110.4 | 200.8 | 352.0 | 451.1 | **523.0** | 361.7 | 430.0 | 454.1 |

Peak is 8 threads — the 8 performance cores — for 3.2× (1024³) and 4.7× (2048³) over one thread.
Past 8 the machine is 8 E-cores plus hyperthreads, and throughput *falls*; the same cliff the
inference engine hit when it let OpenMP keep 24 threads. Single-run numbers here swing ±30 % on
this shared laptop, so every point is best-of-three and the peak is a trend, not a contract.

**Calibration against MKL.** Measured interleaved with the torch/MKL build on this box
(`/home/wubu/opt/h3d/bin/python`, `torch.set_num_threads(8)`), so both sides sit in the same
thermal window rather than minutes apart:

| size | WuBuTiling, 8 threads | MKL sgemm, 8 threads | ratio |
|---|---|---|---|
| 1024³ | 252–271 (up to 427 in a cool window) | 380–382 | **0.66–1.10** |
| 2048³ | 388–475 (up to 523) | 689–691 | **0.56–0.76** |

So the honest position is **about two thirds of MKL**, not "an order of magnitude off" — that
earlier claim was a guess and this table replaces it. The residual gap is the parts this repo does
not implement: a deeper microkernel (MKL uses 16×6 register tiles against our 8×8), software
prefetch, and better parallel work partitioning than one static split of the A strips.

The variance is real and belongs in the table: on this shared laptop the same configuration
measures 252–427 GFLOPS at 1024³ depending on when it runs. Any single number quoted from this repo
should be read as "best seen in that window", which is why the ranges are printed here.

## What the literature says, and what it implies for the next step

- **Frigo, Leiserson, Prokop, Ramachandran**, *Cache-Oblivious Algorithms* (FOCS 1999; J. ACM
  59(1), 2012) — recursive half-splitting gives asymptotically optimal cache behaviour with no
  tuned block size. It is a portability argument, not a peak-performance one. Matches result 3.
- **Reissmann, Jahre, Meyer**, *A Study of Energy and Locality Effects using Space-filling Curves*
  (arXiv:1606.06133, 2016) — dense matrix–matrix multiplication traversed in Morton and Hilbert
  order. Both curves improve locality; **the Hilbert curve's index arithmetic outweighs its
  locality gain**, while Morton's is roughly balanced against it. Independently predicts result 2.
- **Georganas, Heinecke, Dubey** (Intel), *Space Filling Curves is All You Need: Communication-Avoiding
  Matrix Multiplication Made Simple* (arXiv:2601.16294, 2026) — up to **5.5× over vendor libraries**
  per shape, 1.8× weighted harmonic mean, and **1.85× on LLM prefill**, platform- and shape-oblivious.
  The important difference: the curve drives **recursive partitioning with communication-avoiding
  replication and a vectorised microkernel**, not the visit order of a scalar tile loop.
- **AMD Composable Kernel** (`ck_tile` `SpaceFillingCurve`) ships SFC tensor traversal as
  production infrastructure, for the same reason.

The implication is uncomfortable and worth stating: the 4–5× spread above is the *scalar kernel's*
spread. The literature's wins come from the microkernel and the data movement, not from reordering
tiles. That was a prediction when the first version of this file was written; the AVX2 kernel now
tests it — and the prediction held for the kernel (2.4–2.75×) and failed for the curve (0% under
either kernel). The remaining lever is **packing** (B panels into contiguous micro-panels), which
is what turns 81–109 GFLOPS into BLAS-class throughput, and threading. Neither is claimed here.

## Honest about the kernel

Three kernels ship. The **scalar** i-k-j nest is the baseline every tiling claim is measured
against, and it is memory-bound: 34–44 GFLOPS, which is a floor for a C kernel of this shape. The
**packed AVX2 kernel** (`wubu_kernel_8x8_packed`, 8 rows × 8 columns in registers, packed A strip
and packed B panel) reaches **109–120 GFLOPS**, 3.1–3.5× the scalar path. It is still single
threaded and still an order of magnitude off an optimised BLAS on this CPU, which runs 16 threads
and a hand-tuned kernel; threading is the next lever and is not claimed here.

Both are reported separately on purpose: quoting only the microkernel would compare tilings under
a premise the repo never justified, and quoting only the scalar would hide that the kernel, not
the geometry, was the bottleneck all along.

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

## Concepts

`docs/CONCEPTS.md` separates the mechanism (what a traversal buys, measured) from the
metaphor (sphere packing, hyperbolic tessellation, aperiodic tilings — useful for thinking,
explicitly not evidence), and lists three unmeasured hypotheses about applying this to AI
memory coordination (KV-cache page order, MoE weight streaming, one artifact across a
laptop/server/accelerator hierarchy).

## Provenance

The Z-order traversal came out of auditing a third-party quadtree art project for its
compatibility-gridding cost ([`art-project-1-shared`](https://github.com/mathMakesArt/art-project-1-shared));
the fork's `cpp/docs/COMPLEXITY-NOTE.md` records what that structure costs and which of
its proposed reductions were refuted by measurement. Using a quadtree as a *scheduling*
device for a GEMM rather than as a *picture* container is the translation this repo tests.

## Licence

WaefreBeorn Umbrella License v3.0 — see `LICENSE`. No third-party code is vendored.
