# Third-party code

**None is vendored in this repository.** Every source file under `src/`, `tools/` and `tests/`
was written for this repo.

## Prior art this work builds on (cited, not copied)

- **Blocked GEMM tiling and parameterised blocking.** The `(mt, nt, kt)` loop structure is the
  standard three-level blocked product; BLIS documents the same idea as a "blocking
  parameterisation" with cache-level reasoning behind each of the three sizes.
- **Cache-oblivious recursive blocking.** Frigo, Leiserson, Prokop, Ramachandran, *Cache-Oblivious
  Algorithms* (FOCS 1999; J. ACM 2012) — recursive half-splitting of both matrix axes, which is
  the same subdivision this repo applies to the *tile grid* rather than to the matrix.
- **Morton / Z-order traversal.** The space-filling curve that visits a 2-D grid by recursively
  splitting quadrants. Long used in image and tile processing; applied here to the order in which
  GEMM tiles are visited.
- **Autotuning of GEMM parameters.** ATLAS and successors search tile parameters empirically;
  OpenTuner-style search reframes it as a general optimisation. This repo runs a bounded,
  exhaustive sweep rather than a search, and prints the worst configuration next to the best.

## What "WuBu Tiling" names

The combination: a GEMM's tile-grid traversal taken as a tuning axis *jointly* with tile shape,
using the quadtree (Z) walk of that grid as the alternative to row-major, measured exhaustively
against an untiled reference on the host CPU with the spread reported. No claim of priority is
made — see the README's "What is not claimed".

## Upstream projects with their own terms

None are included. The audit that motivated the Z-order hypothesis was performed on
[`mathMakesArt/art-project-1-shared`](https://github.com/mathMakesArt/art-project-1-shared), a
fork of which carries a measurement note; **that repository keeps its own licence, and none of
its code was copied into this one.** The measurement harness here (`tools/tile_sweep.c`,
`tests/test_tiling.c`) is original.
