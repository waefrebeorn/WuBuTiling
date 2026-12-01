/*
 * wubu_tiling.h -- WuBu Tiling: partition a GEMM into a tile grid, then traverse it.
 *
 * WuBu Tiling is the framing used in this repo: a GEMM of shape (m,n,k) is cut into a
 * grid of (mt x nt) tiles, the k dimension is cut into kt-slices, and the *order* in
 * which the tile grid is visited is treated as a first-class tuning parameter rather
 * than an implementation detail. Two orders ship here:
 *
 *   WUBU_ORDER_ROW   row-major over the tile grid (the conventional choice)
 *   WUBU_ORDER_Z     Z-order / Morton order -- the tile grid is recursively split into
 *                    quadrants, which is the quadtree traversal, applied to a GEMM
 *                    instead of to an image. Adjacent tiles visited together in Z order
 *                    stay adjacent in both dimensions, so a working set that fits the
 *                    cache for one tile tends to fit it for the next.
 *
 * The repo's purpose is the sweep: every (mt, nt, kt, order) combination is measured on
 * this machine and printed with its GFLOPS, so a tile choice can be justified instead of
 * guessed. See README.md for prior art and for what is NOT claimed.
 *
 * C11, opaque struct, no third-party code.
 */
#ifndef WUBU_TILING_H
#define WUBU_TILING_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WUBU_ORDER_ROW = 0,
    WUBU_ORDER_Z   = 1
} wubu_tile_order;

/* Where the k-slice loop sits relative to the tile walk. This is not cosmetic: with the
 * k loop OUTSIDE (the obvious reading of "for each slice, visit every tile"), each tile's A
 * and B panels are re-fetched on every slice, the C block is never resident, and the order
 * in which tiles are visited has almost nothing left to influence. With the tile walk
 * OUTSIDE, one tile's C block stays hot across all k slices and the traversal decides which
 * panels are hot when the next tile starts -- which is the only structure in which a
 * quadtree order has anything to prove. Both are offered so the sweep can settle it. */
typedef enum {
    WUBU_LOOP_K_OUTER    = 0,   /* for each k-slice: visit every tile */
    WUBU_LOOP_TILE_OUTER = 1,   /* for each tile: consume every k-slice */
    WUBU_LOOP_RECURSIVE  = 2,   /* cache-oblivious: halve the largest dimension, recurse */
    WUBU_LOOP_MICRO      = 3,   /* register-blocked AVX2 microkernel over a jc/kc/ic nest */
    WUBU_LOOP_PACKED     = 4,   /* same kernel reading an A strip packed as [p][8] */
    WUBU_LOOP_PACKED_MT  = 5,   /* packed, with A strips spread across OpenMP threads */
    WUBU_LOOP_PACKED12   = 6,   /* packed with a 12x8 register tile instead of 8x8 */
    WUBU_LOOP_PACKED12_MT = 7,  /* 12x8 tile, A strips spread across OpenMP threads */
    WUBU_LOOP_PACKED6_MT  = 8   /* 6x16 tile (BLIS orientation), threaded */
} wubu_loop_order;

typedef struct {
    int             mt;      /* tile rows */
    int             nt;      /* tile columns */
    int             kt;      /* depth of each k-slice */
    wubu_tile_order order;   /* how the tile grid is traversed */
    wubu_loop_order loop;    /* where the k-slice loop sits */
} wubu_tile_cfg;

/* Opaque: the caller never sees the block layout. */
typedef struct wubu_tiling wubu_tiling;

/* Creates a tiling for C[m*n] = A[m*k] * B[k*n], all row-major, float32.
 * Returns NULL on invalid shape or config (all dims > 0, mt/nt/kt > 0). */
wubu_tiling *wubu_tiling_new(int m, int n, int k, const wubu_tile_cfg *cfg);

void wubu_tiling_free(wubu_tiling *t);

/* Runs one full product. a, b and c must hold m*k, k*n and m*n floats.
 * c is overwritten (not accumulated). Returns 0 on success. */
int wubu_tiling_run(wubu_tiling *t, const float *a, const float *b, float *c);

/* Introspection, for the sweep's table. */
int  wubu_tiling_tile_count(const wubu_tiling *t);   /* mt-tiles x nt-tiles */
int  wubu_tiling_k_slices(const wubu_tiling *t);     /* ceil(k / kt) */
const wubu_tile_cfg *wubu_tiling_cfg(const wubu_tiling *t);

/* The tile visit order, materialised as (tile_row, tile_col) pairs. Exposed so a test
 * can assert that Z order visits every tile exactly once and that the two orders cover
 * the grid identically -- an ordering bug is otherwise a silent 2x. */
int wubu_tiling_order_of(const wubu_tiling *t, int *rows, int *cols);

/* Reference product (i-k-j, no tiling) for correctness checks in tests. */
void wubu_tiling_reference(int m, int n, int k, const float *a, const float *b, float *c);

#ifdef __cplusplus
}
#endif
#endif /* WUBU_TILING_H */
