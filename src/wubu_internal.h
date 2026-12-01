/* wubu_internal.h -- private interface between the tiling layer and the microkernel.
 * Not installed, not included by tools or tests: they call wubu_tiling_run and nothing else. */
#ifndef WUBU_TILING_INTERNAL_H
#define WUBU_TILING_INTERNAL_H

/* Accumulates C[i0:i1, j0:j1] += A[i0:i1, k0:k1] * B[k0:k1, j0:j1].
 * AVX2 register-blocked when built with -mavx2/-mfma, scalar otherwise. */
void wubu_kernel_8x8(int M, int N, int K, const float *a, const float *b, float *c,
                     int i0, int i1, int j0, int j1, int k0, int k1);

#endif
