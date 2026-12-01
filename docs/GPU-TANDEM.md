# GPU, tandem, and a half-product bug that changed the conclusion

This documents three things that were measured rather than assumed: what the tiling sweep does on a
GPU, what a CPU+GPU tandem split actually returns, and the defect that the exercise uncovered in the
CPU path itself.

## 1. Z order was computing half the product

The MICRO path had two hand-written tile walks. The row-major one looped
`j panel -> k slice -> 64-row strip`; the Z one looped `tile -> k slice -> kernel`. The Z walk built
its tile grid from `cfg.mt` (128 in every sweep) but then took **both its row origin and its tile
height from the 64-row constant that belonged to the other nest**:

```c
const int i0 = rows[idx] * mstep;                  /* mstep = 64, tiles are mt = 128 tall */
const int i1 = (i0 + mstep <= M) ? i0 + mstep : M; /* so each tile covers its top half only */
```

For a 512x512 product with `mt=128` that computes rows 0..255 and leaves the other half of C at
exactly zero. Measured on the pre-fix build: `zero-cells = 131072/262144`, `rel = 9.92e-01` against
the reference product -- for every Z configuration at every shape, square or rectangular.

**Why the suite passed.** `tests/test_tiling.c` checked that Z visits every tile exactly once, and
compares the visited tile *set* with row-major's. It never compared a Z result against a reference
product. Tile coverage is a property of the walk; correctness is a property of the product, and the
walk can be perfect while the product is half missing. 4327 checks passed over a broken path.

**What it did to the numbers.** The old Z path finished in about half the time because it did about
half the work, so it measured about twice the GFLOPS of a correct kernel:

| config (1024^3, pinned to 8 P-cores) | old | new | note |
|---|---|---|---|
| mt=128 nt=128 kt=16 row micro | 74.5 | **81.0** | +8.7 % |
| mt=128 nt=128 kt=64 row micro | 89.5 | **90.8** | +1.5 % |
| mt=128 nt=128 kt=16 **z** micro | 160.9 | **81.2** | the old figure was half the product |
| mt=128 nt=128 kt=64 **z** micro | 179.4 | **91.3** | ditto |

Corrected, **Z order is not faster than row-major: 81.2 vs 81.0.** The apparent advantage in every
earlier Z row of this repo's tables was the half-product, not locality.

Scope of that statement, because it matters: those four rows are the MICRO loop, which is not the
fastest family in this library -- after the sweep fix (see METHOD rule 11) the space reaches 533
GFLOPS at 1024^3 on `packed6_mt`, and there the top two are z 533.37 and row 527.62, i.e. z ahead by
1.1 %, which is run-level noise. So the honest form is: **across every loop mode measured, the
traversal moves throughput by less than the noise between runs**. There is no Z win to build on and
no Z penalty to avoid; it is not a tuning parameter.

The fix removed the duplicate nest instead of patching a constant: both orders now run through one
loop, the traversal contributes only the tile sequence (row-major is the identity sequence), and the
strip is an *inner subdivision* of a tile that runs to `i1` by construction. The bug class is
unrepresentable rather than merely absent.

## 2. The GPU sweep

`tools/tile_gpu.cu`, 6 block shapes x 2 orders, gated against `wubu_tiling_reference` (29/29 shapes
matched, rel < 2e-4). RTX 5050 Laptop, 20 SMs.

| size | best config | GFLOPS |
|---|---|---|
| 512^3 | 128x128x32 8x8, row | 2814 |
| 1024^3 | 128x128x32 8x8, row | 3754 |
| 1536^3 | 128x128x16 8x8, row | 4201 |
| 2048^3 | 128x128x16 8x8, row | **4535** |
| 3072^3 | 128x128x32 8x8, row | 4102 |
| 4096^3 | 128x128x16 8x8, z | 4136 |

The curve peaks at 2048^3 (4535 GFLOPS) and flattens past it -- at 3072 and 4096 the block shape stops
mattering because every configuration saturates the card, which is also why a Z config wins there by
noise. On a laptop GPU the plateau is power and thermal, not tiling; a config search above 2048^3
buys nothing.

Order on the GPU: row 4036 vs Z 3901 at 2048^3 (-3.4 %), 3748 vs 3731 at 1024^3. The hardware
scheduler reorders blocks regardless of launch order, so the curve has little left to influence --
consistent with the corrected CPU result. The traversal is not a tuning parameter on either device.

## 3. Tandem: splitting one product loses, overlapping two products wins

**Splitting one GEMM by rows** (2048^3, CPU pinned to 8 P-cores, both halves verified against a
CPU-only product):

| cpu rows | cpu ms | gpu ms | wall ms | GFLOPS |
|---|---|---|---|---|
| 0 | 0.0 | 3.8 | **3.8** | **4477** |
| 256 | 14.2 | 3.4 | 14.5 | 1186 |
| 512 | 27.9 | 2.9 | 28.1 | 611 |
| 1024 | 55.7 | 2.1 | 55.9 | 307 |
| 2048 | 109.1 | 0.0 | 109.2 | 157 |

Wall time is the maximum of the two halves, so when one device is 27x faster the optimum split is
100 % of it. The theoretical ceiling for a split is `1/(1 + t_gpu/t_cpu)` = **~3.6 %**, and no split
measured better than zero. A tandem split is not a speedup; it is a way to use a second device when
the first cannot hold the work.

**Overlapping two independent products** is where the CPU is free:

| workload | sequential | concurrent | gain |
|---|---|---|---|
| GPU 2048^3 + CPU 512^3 | 7.591 ms | 4.327 ms | **1.75x** |
| GPU 2048^3 + CPU 576^3 | 7.446 ms | 4.322 ms | **1.72x** |
| GPU 1024^3 + CPU 384^3 | 1.758 ms | 1.152 ms | **1.53x** |

Both halves verified bit-identical to their solo products (CPU `rel=0.0`, GPU `rel=0.0`) -- concurrency
changed the clock, not the arithmetic. This is the regime that matters for a model spread across
devices: dense work host-side while experts run on the card, where the CPU's share hides entirely
behind GPU time. It is also why a first attempt read 2.30x: the sequential timer included CUDA module
load. Warm-up is not work; charging start-up to one arm of a comparison invents a win.

## Rules this added

1. **Test the numbers, not the visits.** A traversal can visit every tile once and still compute half
   the product. Every loop variant now gates against a reference product at real tile sizes.
2. **One nest per question.** Two hand-written nests are two places for a shape to drift. The order
   supplies a sequence; everything else is shared.
3. **Derive shapes from one published source.** Kernel row/column blocks live in `wubu_internal.h`,
   and each kernel binds its unroll to them with `_Static_assert`, so a mismatch fails the build
   instead of producing a plausible wrong answer.
4. **A split is bounded by the slower half; overlap is bounded by the faster one.**

## 4. Where the card wins, and the two ways tandem pays

`tile_gpu shapes` runs the products this engine actually issues, CPU tiles against the GPU kernel,
both verified against each other (rel <= 4.7e-07 on every row). Pinned to 8 P-cores.

| shape | CPU GF/s | GPU GF/s | CPU ms | GPU ms | winner |
|---|---|---|---|---|---|
| tiny 32^3 | 33.7 | 6.9 | 0.002 | 0.010 | CPU |
| tiny 64^3 | 111.6 | 34.7 | 0.005 | 0.015 | CPU |
| 128^3 | 130.6 | 123.9 | 0.032 | 0.034 | tie |
| 128 x d | 130.7 | 160.9 | 0.577 | 0.469 | GPU |
| decode matvec d x d | 6.5 | 25.6 | 1.626 | 0.414 | GPU 3.9x |
| decode down d x ff | 6.9 | 29.3 | 0.773 | 0.181 | GPU 4.3x |
| LM head voc x d (M=1) | 5.6 | 40.8 | 164.3 | 22.7 | GPU 7.2x |
| prefill 16, d x d | 119.0 | 511.0 | 1.427 | 0.332 | GPU 4.3x |
| prefill 64, d x d | 124.5 | 1827.8 | 5.459 | 0.372 | GPU 14.7x |
| prefill 256, d x d | 125.4 | 4153.9 | 21.669 | 0.654 | GPU 33x |
| LM head 64, voc x d | 108.6 | 2170.1 | 545.9 | 27.3 | GPU 20x |
| square 512 | 113.0 | 2589.9 | 2.375 | 0.104 | GPU 23x |
| square 2048 | 82.3-104.0 | 4431.8-4539.1 | 165-209 | 3.79-3.88 | GPU 43-54x |

The CPU's crossover is **128^3, about 2 MFLOP**: below it the ~10 us launch dominates and the CPU
wins; above it the card wins everything measured, including a single-token matvec (3.9x) and the LM
head (7.2x, which is pure bandwidth: 1.85 GB in 22.7 ms = 81 GB/s). Every product the model issues is
three or four orders of magnitude above the crossover, so **a shape-based dispatcher has nothing to
route on this machine**. The CPU is not a specialist here; it is a small throughput share.

Which sets the ceiling for every tandem scheme:

    gain over all-GPU  <=  1 / (1 - f_cpu),    f_cpu = CPU GFLOPS / GPU GFLOPS ~= 130/4400 = 3%

Measured with `tile_gpu queue`, which gives the card the large items while the CPU eats small ones
concurrently (8 x 2048^3 on the card against 64 x 128^3, 16 x 256^3 or 8 x 512^3 on the CPU):

| CPU share of the queue | card alone | card + CPU | gain |
|---|---|---|---|
| 64 x 128^3 | 32.36 ms | 30.60 ms | 1.06x |
| 16 x 256^3 | 32.01 ms | 31.10 ms | 1.03x |
| 8 x 512^3 | 31.16 ms | 30.52 ms | 1.02x |

So tandem pays in exactly two ways, and neither is "the CPU does a big share of the work":

1. **Against a serial schedule: 1.5-1.75x.** When each device has its own work, running the two
   streams concurrently makes the CPU's share free (section 3). This is the real win, and it is a
   scheduling win, not a compute win.
2. **Against all-GPU: 1.02-1.06x, capped by f_cpu.** Only reachable when the card is saturated and
   the CPU has work it can finish inside the card's shadow.

Both are worth having when the alternative is waiting; neither substitutes for making the GPU kernel
faster, because on this box the card is 36x the CPU at its best (4539 vs 125 GFLOPS).

## 5. At M=1 the right kernel is not a GEMM

Every matvec in decode is M=1 (a token at a time), and the tiled kernel computes 128-row tiles with
127 of them empty: it reads the whole weight matrix and then spends 128x the arithmetic on nothing.
That is why the tiled version tops out at 66-82 GB/s while the card can stream far more -- it is
instruction-bound, not bandwidth-bound, at exactly the shape the model spends its decode on.

`tile_gpu gemv rows cols` puts a dedicated kernel beside it: threads walk the COLUMNS (so the row
stream is coalesced), each owns four output columns through `float4`, and there is one pass over the
weights. All three results verified against the CPU product (rel <= 4.6e-07).

| product | CPU tiled | GPU tiled | GPU gemv4 | vs tiled | vs CPU | GB/s |
|---|---|---|---|---|---|---|
| 2304 x 2304 | 1.611 ms | 0.320 ms | **0.107 ms** | 2.98x | 15.0x | 197.8 |
| 1152 x 2304 | 0.774 ms | 0.161 ms | **0.056 ms** | 2.87x | 13.8x | 189.3 |
| 2304 x 201024 (LM head) | 163.558 ms | 22.584 ms | **6.524 ms** | 3.46x | 25.1x | 284.0 |

The tiled kernel and the GEMV read the same bytes; the 3x is arithmetic the tiled kernel does and
throws away. At the shape that dominates decode, tile size is not a tuning parameter to search --
it is the wrong decomposition.

**Two bugs I made here, both worth keeping.** The first version passed the weight matrix where the
kernel's `A` operand belongs (`C = A[m x k] * B[k x n]` at m=1 means the activation is `A`), which
segfaulted on one shape and silently ran a wrong kernel on another. The second version did not check
`cudaGetLastError()` and reported the resulting no-op launch as `GPU tiled 0.000 ms, inf GB/s` --
a timer that reads zero is an error, never a fast kernel. Both launches now check their error and
the operand order is written out where it bites.
