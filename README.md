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

## Measurement protocol

The rules behind every number here — pinning, interleaving, gate-before-benchmark, and the seven
refuted ideas they caught — are written up in **[docs/METHOD.md](docs/METHOD.md)**. Short version:
all numbers are pinned to the eight physical P-cores and comparisons are always interleaved inside
the same measurement window.

Every number below is measured **pinned to the 8 performance cores** (`taskset -c 0,2,4,6,8,10,12,14`),
best of three, single run per point.

Pinning is not a detail. On this CPU `lscpu` reports CPU 0 and CPU 1 as **hyperthread siblings of
the same core**, so `taskset -c 0-7` is four physical cores, not eight, and no pinning at all lets
threads wander onto the E-cores mid-run. The same configuration measured 252–427 GFLOPS at 1024³
unpinned and 412–425 pinned: a **3 % spread instead of 63 %**. Earlier results in this repo's
history that were taken unpinned are superseded by the tables here — they were not wrong about the
ordering of configurations, but their absolute values were noise.

## Results

Intel i7-14650HX (8 P + 8 E), gcc 13.3, `-O3 -march=native`, float32, no AVX-512 on this part.

| mode | 1024³, 1 thread | 1024³, 8 threads | 2048³, 1 thread | 2048³, 8 threads |
|---|---|---|---|---|
| scalar i-k-j | 32.7 | 32.6 | 30.4 | 30.6 |
| AVX2 microkernel (8×8) | 89.1 | 83.3 | 75.2 | 74.2 |
| packed (jc→pc→ic), 8×8 tile | 119.4 | 118.9 | 112.0 | 110.7 |
| packed 8×8 + 8 threads | 121.2 | 417.9 | 108.1 | 490.5 |
| packed, **12×8 tile** | 123.3 | 124.1 | 117.7 | 119.1 |
| packed 12×8 + 8 threads | — | 477.6 | — | 518.6 |
| packed 12×8 + 8 threads, swept (nt=256, kt=512) | — | 668 | — | 630–700 |
| **packed 6×16 + 8 threads, dynamic, parallel pack** | **141.3** | **764** | **137.3** | **802** |
| **MKL sgemm, 8 threads** | — | **964.4** | — | **933.9** |

**Panel sizing was 34 % of the performance, on this repo's own kernel.** Holding the kernel fixed
and sweeping only `(nt, kt)` at 1024³ / 8 threads (12×8 kernel):

| nt \ kt | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| 64 | 343 | 468 | 536 | 569 |
| 128 | 454 | 566 | 601 | **632** |
| 256 | 553 | 616 | 683 | **708** |
| 512 | 611 | 672 | 680 | 640 |

`nt=128, kt=64` — the value every earlier table in this file was measured at — is 34 % off the
optimum. The optimum then **moved when the kernel changed**, which is why it is re-swept rather
than inherited (6×16 kernel, 8 threads):

| nt \ kt | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| 128 | 555 | 619 | 664 | 669 |
| 256 | 659 | 701 | 718 | 714 |
| 512 | 711 | 725 | **731** | 498 |

`nt=256, kt=512` is within noise of the best at 1024³ and clearly best at 2048³ (765), so that is
the documented default. Thread sweep at that config (1024³, pinned, two rounds each):

| threads | 2 | 4 | 6 | **8** | 10 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| round 1 | 266 | 470 | 633 | **714** | 490 | 509 | 454 |
| round 2 | 271 | 484 | 627 | **719** | 466 | 503 | 528 |

Eight threads is the peak and the cliff past it is sharp — 10 threads loses 30 %. Single thread
runs 141.3 (1024³) and 137.3 (2048³), so 8 threads is **5.1–5.5×**, i.e. ~70 % parallel efficiency.

**Static splitting was leaving 22 % on the table at 2048³.** At M=1024 there are 171 six-row strips
across 8 threads — 21.4 each — so the last thread runs a whole strip past the others. Measured in
the same window, pinned, 8 threads:

| schedule | 1024³ | 2048³ |
|---|---|---|
| `static` | 715 | 625 |
| `dynamic`, chunk 1 | 723 | **764** |
| `dynamic`, chunk 2 | **724** | 760 |
| `dynamic`, chunk 4 | 677 | 750 |
| `dynamic`, chunk 16 | 531 | — |

Dynamic is now the default (`WUBU_MT_SCHED=static` opts out, `WUBU_MT_CHUNK=n` sets the chunk).
Chunk size matters in both directions: 16 is 27 % slower than 1 because the per-unit overhead
outweighs the balance. Note the absolute numbers drift on this shared laptop — `static` measured
751–765 at 2048³ in an earlier, quieter window — so the schedule comparison is only trustworthy
because both sides were interleaved within the same run.

Read that table as the whole story of this repo:

**1. The kernel is worth 3.6×.** Scalar 32.7 → packed 119.4 at one thread. Every tiling claim in
the earlier sections was measured against a kernel that was leaving a factor of four on the floor.

**2. Packing is worth 1.34× over the plain microkernel** (89.1 → 119.4), and it took three
attempts: i-outer/j-inner re-read all of B per A strip (0.58–0.81× of micro), whole-K packing lost
at 512³, and only `jc → pc → ic` with `kc`-sized panels won everywhere. Both failures are in the
code's comments.

**3. Threading is worth 3.4–4.5×**, reaching 417.9 and 490.5 at 8 threads — and *eight is the
peak*, because 9–24 are E-cores and hyperthreads. The same cliff the inference engine hit.

**4. A wider register tile is worth another 9–15 % single-threaded and 14 % at 1024³ threaded.**
12 accumulators instead of 8 feed 12 multiply-adds from one B vector load — 123.3 vs 113.2 and
117.7 vs 102.2 single-threaded, 477.6 vs 417.9 at 8 threads.

**5. Panel sizing beats everything else tried here — including the curve.** Tuning `(nt, kt)` alone
moved 477.6 → 708.1 at 1024³ (+48 %) and 518.6 → 726.8 at 2048³ (+40 %), with the kernel untouched.

**6. The BLIS orientation is worth another 6 % (1024³) and 12–19 % (2048³).** A 6×16 tile issues
12 FMAs against 8 non-FMA ops instead of 12 against 13 — exactly what the profile predicted. The
first version of it looked 15 % faster and was **wrong**: its high-half stores wrote to the same
address as the low half, so columns 8–15 were never written. The gate caught it as 54 value
failures, and the numbers above are from after the fix. (A fast wrong kernel is a benchmark of
nothing.)

**7. We are 79 % and 86 % of MKL.** 764/964.4 and 802/933.9. The unpinned comparison suggested
two thirds; pinning both sides showed MKL was being hurt more by migration than we were. The
residual gap is kernel depth (MKL uses 16×6 register tiles, we use 8×8), and a work partition that
is better than one static split over A strips.

**8. Per core we are within 8–11 % of MKL; the rest of the gap is threading.** Measured
same-window, single-thread: MKL 154.0/153.8, WuBuTiling 141.3/137.4. At 8 threads MKL reaches
6.26×/6.06× and we reach 5.4×/5.8×. So the remaining ~15 % is **parallel efficiency**, not kernel
depth — which is the opposite of what this file claimed before it was measured. The serial B-panel
pack was one cause: it left seven threads waiting at every (jc, pc) stage, and parallelising it
alone was worth +6 % at 1024³ and +4 % at 2048³.

**9. The curve never won.** Z order measured 0.979–1.034 of row-major across four different
premises (scalar k-outer, scalar tile-outer, AVX2, packed). Cache-oblivious recursion measured
1.4–1.6× *slower* than a measured flat tile. Both are still selectable, and the harness that
refuted them ships with them.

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

Three kernels and one parallel path ship. The **scalar** i-k-j nest is the baseline every tiling
claim is measured against, and it is memory-bound: **30–33 GFLOPS** pinned, a floor for a C kernel
of this shape. The **AVX2 microkernel** (8×8, registers) reaches **74–89**. The **packed** path
(`jc → pc → ic`, packed A strip and B panel) reaches **108–124 single-threaded**, and with a 12×8
register tile plus 8 threads **478–519**.

Against MKL on the same pinned cores we are at **50 % (1024³) and 56 % (2048³)**. That is the
measured gap, and it is a kernel-depth gap — 16×6 register tiles, deeper prefetching, better
partitioning — not a tiling-geometry gap. Every experiment in this repo that tried to close it with
geometry (Z-order, Hilbert order in the literature, cache-oblivious recursion) was refuted by
measurement.

All four are reported separately on purpose: quoting only the packed-and-threaded number would
hide that the geometry work bought nothing, and quoting only the scalar would hide that the
kernel, not the layout, was the bottleneck all along.

## The sweep used to hide its own answer

The tuning sweep iterated `for (int l = 0; l < 5; l++)` over the loop modes, which stops at
`PACKED`. `PACKED_MT`, `PACKED12`, `PACKED12_MT` and `PACKED6_MT` -- the threaded packed modes, and
the ones this library actually ships -- were never measured. Its reported "best" at 512^3 was
**112.86 GFLOPS**, from a configuration space that could not contain the winner.

With the enumeration derived from `wubu_loop_order` (and the result array sized from the same count,
since the literal `5` also sized the allocation), the same sweep on the same box reports:

| size | best configuration | GFLOPS |
|---|---|---|
| 512^3 | `32x128x128` z `packed6_mt` | **418.4** |
| 1024^3 | `64x128x128` z `packed6_mt` | **533.4** |

The top rows are all `packed6_mt`/`packed12_mt` at `kt=128`; the best non-threaded mode is `packed`
at 111 GFLOPS, and the register-blocked microkernel tops out at 98.7. So the earlier sweep tables
were right about the *ordering within their own space* and wrong about everything outside it: the
threaded 6x16 path is 3.7-4.7x what the sweep had been calling best, and `kt=128` -- not the
`kt=16..32` the old top rows used -- is what the winner wants.

This also reconciles the tables below (measured through `thread_ab` on the 6x16 path, 407-425 GFLOPS
at 1024^3) with a sweep that claimed 113: the sweep was measuring a different, slower family.

## The scaling ceiling, and why it is not scheduling

Marginal throughput of each added thread, tuned 6×16 path at 1024³:

| threads added | GFLOPS per added thread |
|---|---|
| 2 → 4 | +102 |
| 4 → 6 | +82 |
| 6 → 8 | +40 |

Throughput per thread falls by half between the first pair and the last, which is what a shared
resource ceiling looks like, not what a load-imbalance problem looks like. Per core at 8 threads
we retain **68 %** (95.5 GFLOPS) where MKL retains **78 %** (120.5).

The most likely cause is visible in the orientation trade-off this repo already measured. Going
from 12×8 to 6×16 halved the broadcasts (fixing the issue-limited single-thread kernel) but it
also **doubled the B traffic per flop**: a 6×16 tile loads 16 B floats and 6 A floats per k for
192 flops, where 12×8 loads 8 B floats and 12 A floats for the same 192. Single-threaded that
trade is a win (141.3 vs 123.3); with eight threads all streaming the same B panel it costs
retained throughput. That is a hypothesis consistent with both measurements, and it is labelled
as one — the experiment that would settle it (per-thread replication of the B panel into L2, so
each core reads it once per stage instead of once per strip) is not implemented.

## Where the remaining gap is

`perf` on the tuned path (`perf_event_paranoid=4`, so this needs root), 1024³, 8 threads:

| counter | value |
|---|---|
| cycles (`cpu_core`) | 825.1 M |
| instructions | 3.36 G |
| IPC | **4.07** |
| LLC load misses | 31.6 k |
| cache misses | 367 k |
| branch misses | 249 k |

So the tuned kernel is **not memory-bound and not branch-bound** — LLC misses are effectively zero
and IPC is already high. Disassembling the 12×8 inner loop shows no register spills and a tight
body: 12 `vbroadcastss` + 12 `vfmadd` + 1 load per k. The kernel is issue-limited: half its
instructions are broadcasts feeding the other half's FMA.

That means the next gain must come from **raising FMA density**, not from locality: a 6×16 tile
(12 accumulators as six rows × two vectors, six broadcasts per k instead of twelve) puts 12 FMAs
against 8 non-FMA ops instead of 12 against 13. That is the orientation BLIS uses, and it is the
measured next step — not a currently claimed result.

Two beliefs were tested and killed on the way here, both recorded rather than quietly dropped:
software prefetch (370.5 vs 373.3 median, inside noise) and vectorising the B-panel pack
(670 vs 656 at 1024³, 585 vs 610 at 2048³ — no effect).

## Reproduce

```
make                # builds build/tile_sweep and build/test_tiling
make test           # 4342 checks: every config vs an untiled reference, both orders,
                    # at the tile sizes the sweep uses and on square AND rectangular shapes
make sweep          # the 512³ table
./build/tile_sweep 1024        # all 1800 configurations (5 dims x 5 dims x 4 kt x 2 orders x 9 loops)
./build/tile_sweep 1024 csv    # machine-readable
```

The test is the part that matters: it compares each configuration against an untiled `i-k-j`
product and asserts each traversal visits the tile grid exactly once and covers the same tile
set as the other order. A traversal that double-visits one tile and skips another still produces
plausible numbers on random data, which is why both a value check and a coverage check exist.

**Coverage is not correctness, and the difference cost this repo its MICRO+Z numbers.** The visit
check passed for a year while the Z variant of the MICRO nest computed the top half of every tile
and left the rest of C at exactly zero -- it derived its row origin and tile height from a 64-row
constant belonging to the other nest instead of `cfg.mt`. Every Z timing from that path was half
the product, so it read roughly twice the GFLOPS of a correct kernel (160.9 vs 81.2 at 1024^3).
Fixed, Z is not faster than row-major: 81.2 vs 81.0. The suite now gates the *numbers* of every loop
variant at real tile sizes, on square and rectangular shapes. See [docs/GPU-TANDEM.md](docs/GPU-TANDEM.md)
for the tables, and for what a GPU adds: 4036 GFLOPS at 2048^3, a tandem split that loses (the card
is 27x the CPU, so the best split is 100 % GPU), and an overlap of independent products that wins
1.5-1.75x because the CPU half hides behind GPU time.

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
