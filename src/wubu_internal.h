/* wubu_internal.h -- private interface between the tiling layer and the microkernel.
 * Not installed, not included by tools or tests: they call wubu_tiling_run and nothing else. */
#ifndef WUBU_TILING_INTERNAL_H
#define WUBU_TILING_INTERNAL_H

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
