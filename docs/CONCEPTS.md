# Concepts: coordinate systems for machine memory

This file separates two things that are easy to blur: the **mechanism** (what a traversal actually
buys) and the **metaphor** (what it evokes, and where the metaphor stops being true). Every claim
about performance here has a measurement in the README or an experiment behind it; the metaphors
carry no measurement at all and are marked as such.

## Mechanism: memory is a line, computation is a grid

Any 2-D (or n-D) working set — a matrix, a feature map, a KV-cache page, a tile grid — must be laid
out in a **one-dimensional address space**. The mapping from grid to line is a choice, and it decides
which neighbours are cheap to touch. Row-major says "neighbours in the row are cheap, neighbours in
the column are a whole stride away". A space-filling curve says "stay close in *both* directions".

For a GEMM the practical consequence is a tile hierarchy: whatever is close in the address line gets
reused before it is evicted. This is the entire content of tiling, and it is why the sweep in this
repo finds a 4.7× spread in throughput from geometry alone.

## The curves, in order of increasing cleverness (and decreasing cheapness)

- **Row-major** — free to index (a multiply and an add). Locality: one-dimensional.
- **Morton / Z-order** — interleave the bits of the two coordinates. Index cost: bit tricks, cheap.
  The tile grid is traversed by recursively splitting into quadrants, so consecutive entries are
  close in both axes. This is the quadtree walk.
- **Hilbert** — same quadrant recursion, but reflected so consecutive entries are always adjacent.
  Strictly better locality than Z. Index cost: higher; on dense matmul the 2016 study found the
  arithmetic *cancels* the locality gain (arXiv:1606.06133).
- **Recursive blocking** — no coordinates at all: halve the largest dimension until a leaf fits.
  Cost: none beyond the recursion; locality: optimal in the cache-oblivious model (Frigo et al.).

Measured here: Z loses to row-major at 1024³, recursion loses 1.4–1.6× to a measured flat tile.
Both match what the literature predicts once the baseline is *tuned* rather than naive. The lesson
is not "curves are useless"; it is "a curve buys you portability and a tuner buys you speed, and you
must know which one you are short of".

## Metaphor: what these structures rhyme with, and where the rhyme breaks

Useful for thinking, not for proving:

- **Kissing numbers / sphere packing** — how many neighbours can touch one cell. The hexagonal
  lattice is the optimal packing in 2-D (Thue, 1890; Fejes Tóth, 1940), which is why hex tilings are
  the densest 2-D cover. *Breaks*: cache lines are 1-D segments, not spheres; a denser 2-D cover
  does not reduce cache misses by itself.
- **Hyperbolic tessellation** — infinitely many cells meeting at a point, exponential growth with
  radius. The right intuition for a hierarchy whose fan-out keeps growing (embedding trees with low
  distortion — Sarkar's construction, hyperbolic embeddings for knowledge graphs). *Breaks*: a real
  memory hierarchy has 3–4 levels, so exponential capacity is available for about 4 doublings, then
  it is DRAM and physics.
- **Aperiodic tilings (Penrose)** — local rules that force global structure without a repeat. The
  honest analogue is a recursive partition whose block sizes are not powers of two; the dishonest one
  is imagining that aperiodicity buys cache locality, which nobody has shown.
- **Fractals / Hausdorff dimension** — a traversal curve has dimension 2 in the plane while being a
  line; that is *why* it can be locality-preserving. This one is not metaphor: it is the actual
  reason the construction works.
- **Entropy / information** — a traversal that keeps a working set resident minimizes the bits moved
  per FLOP. Locality is, literally, a compression of the address stream. This framing is the one
  with operational teeth: it says to measure bytes moved per unit of work, not cycles.

## What this implies for coordinating AI memory

Stated as hypotheses, since they are not measured here:

1. **A KV cache is a matrix, and its pages should be ordered like one.** Attention reads a row per
   query against the whole key history; ordering pages along a curve that keeps a query's recent
   window contiguous is the same problem as tile traversal, with the same 4× spread available.
2. **Weight streaming in a MoE is a tiling problem.** Expert weights are read once per token in
   blocks; the block order determines whether the next expert's fetch hits a prefetched line.
3. **The hierarchy is the algorithm.** Cache-oblivious recursion is the honest way to say "I do not
   know your cache sizes" — which is exactly the case for a model that must run on a laptop, a
   server, and an accelerator from one artifact.

Each of these is a testable claim with a harness like `tools/rec_ab.c` behind it. None is claimed
here as a result.
