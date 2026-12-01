/* wubu_internal.h -- private interface between the tiling layer and the microkernel.
 * Not installed, not included by tools or tests: they call wubu_tiling_run and nothing else. */
#ifndef WUBU_TILING_INTERNAL_H
#define WUBU_TILING_INTERNAL_H

/* ---------------------------------------------------------------------------------------------
 * The kernel SHAPES, published once.
 *
 * These used to be restated as literals in wubu_tiling.c (`strip = six ? 6 : (wide ? 12 : 8)`,
 * `width` handled against a bare 16). Two files spelling the same shape independently is how the
 * Z path ended up deriving its tile height from a 64 that belonged to a different nest: nothing in
 * the build noticed that the two disagreed. Every consumer now derives from these, and each kernel
 * binds its own unroll to them with a compile-time assert, so a mismatch is a build failure instead
 * of a silent half-product.
 * ------------------------------------------------------------------------------------------- */

#if defined(__AVX2__)
#define WUBU_VEC_FLOATS 8            /* one ymm register: 256 bits / 32 */
#else
#define WUBU_VEC_FLOATS 1            /* scalar fallback: one element per "register" */
#endif

#define WUBU_MR_8x8   8
#define WUBU_NR_8x8   WUBU_VEC_FLOATS
#define WUBU_MR_12x8  12
#define WUBU_NR_12x8  WUBU_VEC_FLOATS
#define WUBU_MR_6x16  6
#define WUBU_NR_6x16  (2 * WUBU_VEC_FLOATS)

/* Packed kernel entry points all share this signature; a table of {shape, entry} lets the tiling
 * layer select a variant without a hand-written if/else chain that has to repeat the shape. */
typedef void (*wubu_pack_fn)(int N, int kc, int ldb, const float *ap, const float *bp,
                             float *c, int i0, int i1, int jc0, int width);

/* Accumulates C[i0:i1, j0:j1] += A[i0:i1, k0:k1] * B[k0:k1, j0:j1].
 * AVX2 register-blocked when built with -mavx2/-mfma, scalar otherwise. */
void wubu_kernel_8x8(int M, int N, int K, const float *a, const float *b, float *c,
                     int i0, int i1, int j0, int j1, int k0, int k1);

/* Packed variant: ap holds the A strip as [p][8] over the full K, so each p serves eight
 * broadcasts from one line and the C accumulators live in registers for the whole product. */
void wubu_kernel_8x8_packed(int N, int kc, int ldb, const float *ap, const float *bp,
                            float *c, int i0, int i1, int jc0, int width);

/* 12-row variant: same contract, A strip laid out [p][12]. */
void wubu_kernel_12x8_packed(int N, int kc, int ldb, const float *ap, const float *bp,
                             float *c, int i0, int i1, int jc0, int width);

/* 6x16 variant (BLIS orientation): six rows x sixteen columns, six broadcasts per k. */
void wubu_kernel_6x16_packed(int N, int kc, int ldb, const float *ap, const float *bp,
                             float *c, int i0, int i1, int jc0, int width);

#endif
