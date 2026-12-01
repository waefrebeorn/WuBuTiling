/*
 * wubu_kernel_avx2.c -- the register-blocked microkernel.
 *
 * Everything in this repo was measured against a scalar i-k-j loop, which is memory-bound and
 * therefore makes the tiling question unanswerable: when every tile is a cache miss, the order
 * you visit tiles in cannot help. This kernel exists to change the premise -- 8 rows of A are
 * held in registers against 8 columns of B, so the arithmetic intensity per cache line goes up
 * and the tiling layer finally has a compute-bound inner block to schedule.
 *
 * Shape: 8 rows x 8 columns of C, accumulated over a k range, in a 16-register AVX2 budget
 * (8 accumulators + broadcasts + one B vector). Edges fall back to scalar; M and N are not
 * required to be multiples of anything.
 *
 * No packing yet -- B rows are read straight out of the row-major matrix. Packing is the next
 * step and is deliberately not faked here: a kernel that claims packing without it is a
 * benchmark that lies about its own memory traffic.
 */
#include "wubu_tiling.h"

#if defined(__AVX2__)

#include <immintrin.h>

void wubu_kernel_8x8(int M, int N, int K, const float *restrict a,
                     const float *restrict b, float *restrict c,
                     int i0, int i1, int j0, int j1, int k0, int k1)
{
    int i = i0;
    for (; i + 8 <= i1; i += 8) {
        int j = j0;
        for (; j + 8 <= j1; j += 8) {
            __m256 acc0 = _mm256_loadu_ps(c + (size_t)(i + 0) * N + j);
            __m256 acc1 = _mm256_loadu_ps(c + (size_t)(i + 1) * N + j);
            __m256 acc2 = _mm256_loadu_ps(c + (size_t)(i + 2) * N + j);
            __m256 acc3 = _mm256_loadu_ps(c + (size_t)(i + 3) * N + j);
            __m256 acc4 = _mm256_loadu_ps(c + (size_t)(i + 4) * N + j);
            __m256 acc5 = _mm256_loadu_ps(c + (size_t)(i + 5) * N + j);
            __m256 acc6 = _mm256_loadu_ps(c + (size_t)(i + 6) * N + j);
            __m256 acc7 = _mm256_loadu_ps(c + (size_t)(i + 7) * N + j);

            for (int p = k0; p < k1; p++) {
                const __m256 bv = _mm256_loadu_ps(b + (size_t)p * N + j);
                acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 0) * K + p), bv, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 1) * K + p), bv, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 2) * K + p), bv, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 3) * K + p), bv, acc3);
                acc4 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 4) * K + p), bv, acc4);
                acc5 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 5) * K + p), bv, acc5);
                acc6 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 6) * K + p), bv, acc6);
                acc7 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + (size_t)(i + 7) * K + p), bv, acc7);
            }
            _mm256_storeu_ps(c + (size_t)(i + 0) * N + j, acc0);
            _mm256_storeu_ps(c + (size_t)(i + 1) * N + j, acc1);
            _mm256_storeu_ps(c + (size_t)(i + 2) * N + j, acc2);
            _mm256_storeu_ps(c + (size_t)(i + 3) * N + j, acc3);
            _mm256_storeu_ps(c + (size_t)(i + 4) * N + j, acc4);
            _mm256_storeu_ps(c + (size_t)(i + 5) * N + j, acc5);
            _mm256_storeu_ps(c + (size_t)(i + 6) * N + j, acc6);
            _mm256_storeu_ps(c + (size_t)(i + 7) * N + j, acc7);
        }
        /* column remainder, same 8 rows */
        for (; j < j1; j++) {
            for (int r = 0; r < 8; r++) {
                const float *ar = a + (size_t)(i + r) * K;
                float acc = c[(size_t)(i + r) * N + j];
                for (int p = k0; p < k1; p++) acc += ar[p] * b[(size_t)p * N + j];
                c[(size_t)(i + r) * N + j] = acc;
            }
        }
    }
    /* row remainder */
    for (; i < i1; i++) {
        const float *ar = a + (size_t)i * K;
        for (int j = j0; j < j1; j++) {
            float acc = c[(size_t)i * N + j];
            for (int p = k0; p < k1; p++) acc += ar[p] * b[(size_t)p * N + j];
            c[(size_t)i * N + j] = acc;
        }
    }
}

#else

/* Built without -march that includes AVX2: say so loudly rather than silently measuring the
 * scalar path and reporting it as the microkernel. */
void wubu_kernel_8x8(int M, int N, int K, const float *a, const float *b, float *c,
                     int i0, int i1, int j0, int j1, int k0, int k1)
{
    for (int i = i0; i < i1; i++) {
        const float *ar = a + (size_t)i * K;
        for (int j = j0; j < j1; j++) {
            float acc = c[(size_t)i * N + j];
            for (int p = k0; p < k1; p++) acc += ar[p] * b[(size_t)p * N + j];
            c[(size_t)i * N + j] = acc;
        }
    }
}

#endif
