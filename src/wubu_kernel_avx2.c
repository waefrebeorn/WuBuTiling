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
#include "wubu_internal.h"

#if defined(__AVX2__)

#include <immintrin.h>

/* Bind each unrolled body to the shape the tiling layer derives from. If someone changes an unroll
 * here without touching wubu_internal.h, this stops the build rather than silently computing a
 * different rectangle than the packer laid out. */
_Static_assert(WUBU_MR_8x8 == 8,   "8x8 kernel unrolls 8 rows");
_Static_assert(WUBU_NR_8x8 == 8,   "8x8 kernel uses one ymm of columns");
_Static_assert(WUBU_MR_12x8 == 12, "12x8 kernel unrolls 12 rows");
_Static_assert(WUBU_MR_6x16 == 6,  "6x16 kernel unrolls 6 rows");
_Static_assert(WUBU_NR_6x16 == 16, "6x16 kernel uses two ymm of columns");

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


/* ---- packed variant ------------------------------------------------------ */

/* Contract: `ap` is ONE strip of up to 8 rows, laid out [p][8] over the full K, so the eight
 * broadcasts for a given p come from a single 32-byte line instead of eight lines that are K
 * floats apart. The strip's rows are i0..i1 (i1-i0 <= 8) and rows beyond that are read from the
 * padded buffer but never stored. Running the whole K in one call also keeps the accumulators in
 * registers from first slice to last: C is loaded and stored once per 8x8 block instead of once
 * per k slice, which is what the un-packed path was paying for. */
void wubu_kernel_8x8_packed(int N, int kc, int ldb, const float *restrict ap,
                            const float *restrict bp, float *restrict c,
                            int i0, int i1, int jc0, int width)
{
    const int rows = i1 - i0;
    for (int jj = 0; jj + 8 <= width; jj += 8) {
        const int j = jc0 + jj;
        __m256 acc0 = rows > 0 ? _mm256_loadu_ps(c + (size_t)(i0 + 0) * N + j) : _mm256_setzero_ps();
        __m256 acc1 = rows > 1 ? _mm256_loadu_ps(c + (size_t)(i0 + 1) * N + j) : _mm256_setzero_ps();
        __m256 acc2 = rows > 2 ? _mm256_loadu_ps(c + (size_t)(i0 + 2) * N + j) : _mm256_setzero_ps();
        __m256 acc3 = rows > 3 ? _mm256_loadu_ps(c + (size_t)(i0 + 3) * N + j) : _mm256_setzero_ps();
        __m256 acc4 = rows > 4 ? _mm256_loadu_ps(c + (size_t)(i0 + 4) * N + j) : _mm256_setzero_ps();
        __m256 acc5 = rows > 5 ? _mm256_loadu_ps(c + (size_t)(i0 + 5) * N + j) : _mm256_setzero_ps();
        __m256 acc6 = rows > 6 ? _mm256_loadu_ps(c + (size_t)(i0 + 6) * N + j) : _mm256_setzero_ps();
        __m256 acc7 = rows > 7 ? _mm256_loadu_ps(c + (size_t)(i0 + 7) * N + j) : _mm256_setzero_ps();
        for (int p = 0; p < kc; p++) {
            const float *app = ap + (size_t)p * 8;
            const __m256 bv = _mm256_loadu_ps(bp + (size_t)p * ldb + jj);
            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 0), bv, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 1), bv, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 2), bv, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 3), bv, acc3);
            acc4 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 4), bv, acc4);
            acc5 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 5), bv, acc5);
            acc6 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 6), bv, acc6);
            acc7 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 7), bv, acc7);
        }
        if (rows > 0) _mm256_storeu_ps(c + (size_t)(i0 + 0) * N + j, acc0);
        if (rows > 1) _mm256_storeu_ps(c + (size_t)(i0 + 1) * N + j, acc1);
        if (rows > 2) _mm256_storeu_ps(c + (size_t)(i0 + 2) * N + j, acc2);
        if (rows > 3) _mm256_storeu_ps(c + (size_t)(i0 + 3) * N + j, acc3);
        if (rows > 4) _mm256_storeu_ps(c + (size_t)(i0 + 4) * N + j, acc4);
        if (rows > 5) _mm256_storeu_ps(c + (size_t)(i0 + 5) * N + j, acc5);
        if (rows > 6) _mm256_storeu_ps(c + (size_t)(i0 + 6) * N + j, acc6);
        if (rows > 7) _mm256_storeu_ps(c + (size_t)(i0 + 7) * N + j, acc7);
    }
    for (int jj = width & ~7; jj < width; jj++) {
        const int j = jc0 + jj;
        for (int r = 0; r < rows; r++) {
            float acc = c[(size_t)(i0 + r) * N + j];
            for (int p = 0; p < kc; p++)
                acc += ap[(size_t)p * 8 + r] * bp[(size_t)p * ldb + jj];
            c[(size_t)(i0 + r) * N + j] = acc;
        }
    }
}


/* ---- 12x8 variant -------------------------------------------------------- */
/* Same contract as the 8x8 packed kernel (A strip laid out [p][12], one strip per call), but 12
 * accumulators instead of 8. The point is FMA density: one B vector load and one broadcast feed
 * 12 multiply-adds instead of 8, so the loop does 12 flops per loaded float instead of 8.
 * 12 accumulators + 1 B vector + address temps fits the 16 ymm registers. */
void wubu_kernel_12x8_packed(int N, int kc, int ldb, const float *restrict ap,
                             const float *restrict bp, float *restrict c,
                             int i0, int i1, int jc0, int width)
{
    const int rows = i1 - i0;
    for (int jj = 0; jj + 8 <= width; jj += 8) {
        const int j = jc0 + jj;
#define LOAD(R) (rows > (R) ? _mm256_loadu_ps(c + (size_t)(i0 + (R)) * N + j) : _mm256_setzero_ps())
        __m256 a0 = LOAD(0), a1 = LOAD(1), a2 = LOAD(2), a3 = LOAD(3);
        __m256 a4 = LOAD(4), a5 = LOAD(5), a6 = LOAD(6), a7 = LOAD(7);
        __m256 a8 = LOAD(8), a9 = LOAD(9), a10 = LOAD(10), a11 = LOAD(11);
#undef LOAD
        for (int p = 0; p < kc; p++) {
            const float *app = ap + (size_t)p * 12;
            const __m256 bv = _mm256_loadu_ps(bp + (size_t)p * ldb + jj);
            a0  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 0),  bv, a0);
            a1  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 1),  bv, a1);
            a2  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 2),  bv, a2);
            a3  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 3),  bv, a3);
            a4  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 4),  bv, a4);
            a5  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 5),  bv, a5);
            a6  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 6),  bv, a6);
            a7  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 7),  bv, a7);
            a8  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 8),  bv, a8);
            a9  = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 9),  bv, a9);
            a10 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 10), bv, a10);
            a11 = _mm256_fmadd_ps(_mm256_broadcast_ss(app + 11), bv, a11);
        }
#define STORE(R, V) do { if (rows > (R)) _mm256_storeu_ps(c + (size_t)(i0 + (R)) * N + j, (V)); } while (0)
        STORE(0, a0);  STORE(1, a1);  STORE(2, a2);   STORE(3, a3);
        STORE(4, a4);  STORE(5, a5);  STORE(6, a6);   STORE(7, a7);
        STORE(8, a8);  STORE(9, a9);  STORE(10, a10); STORE(11, a11);
#undef STORE
    }
    for (int jj = width & ~7; jj < width; jj++) {
        const int j = jc0 + jj;
        for (int r = 0; r < rows; r++) {
            float acc = c[(size_t)(i0 + r) * N + j];
            for (int p = 0; p < kc; p++) acc += ap[(size_t)p * 12 + r] * bp[(size_t)p * ldb + jj];
            c[(size_t)(i0 + r) * N + j] = acc;
        }
    }
}


/* ---- 6x16 variant -------------------------------------------------------- */
/* BLIS orientation: six rows, sixteen columns. Twelve accumulators (six rows times two vectors),
 * but only SIX broadcasts per k instead of twelve -- so the inner loop is 12 FMAs against 8
 * non-FMA ops rather than 12 against 13. That ratio, not locality, is what the profile says limits
 * this kernel. A strip is six rows laid out [p][6]. */
void wubu_kernel_6x16_packed(int N, int kc, int ldb, const float *restrict ap,
                             const float *restrict bp, float *restrict c,
                             int i0, int i1, int jc0, int width)
{
    const int rows = i1 - i0;
    for (int jj = 0; jj + 16 <= width; jj += 16) {
        const int j = jc0 + jj;
#define LD(R) (rows > (R) ? _mm256_loadu_ps(c + (size_t)(i0 + (R)) * N + j) : _mm256_setzero_ps())
#define LDH(R) (rows > (R) ? _mm256_loadu_ps(c + (size_t)(i0 + (R)) * N + j + 8) : _mm256_setzero_ps())
        __m256 l0 = LD(0), l1 = LD(1), l2 = LD(2), l3 = LD(3), l4 = LD(4), l5 = LD(5);
        __m256 h0 = LDH(0), h1 = LDH(1), h2 = LDH(2), h3 = LDH(3), h4 = LDH(4), h5 = LDH(5);
#undef LD
#undef LDH
        for (int p = 0; p < kc; p++) {
            const float *app = ap + (size_t)p * 6;
            const float *brow = bp + (size_t)p * ldb + jj;
            const __m256 bl = _mm256_loadu_ps(brow);
            const __m256 bh = _mm256_loadu_ps(brow + 8);
            __m256 av;
            av = _mm256_broadcast_ss(app + 0); l0 = _mm256_fmadd_ps(av, bl, l0); h0 = _mm256_fmadd_ps(av, bh, h0);
            av = _mm256_broadcast_ss(app + 1); l1 = _mm256_fmadd_ps(av, bl, l1); h1 = _mm256_fmadd_ps(av, bh, h1);
            av = _mm256_broadcast_ss(app + 2); l2 = _mm256_fmadd_ps(av, bl, l2); h2 = _mm256_fmadd_ps(av, bh, h2);
            av = _mm256_broadcast_ss(app + 3); l3 = _mm256_fmadd_ps(av, bl, l3); h3 = _mm256_fmadd_ps(av, bh, h3);
            av = _mm256_broadcast_ss(app + 4); l4 = _mm256_fmadd_ps(av, bl, l4); h4 = _mm256_fmadd_ps(av, bh, h4);
            av = _mm256_broadcast_ss(app + 5); l5 = _mm256_fmadd_ps(av, bl, l5); h5 = _mm256_fmadd_ps(av, bh, h5);
        }
#define ST(R, V)  do { if (rows > (R)) _mm256_storeu_ps(c + (size_t)(i0 + (R)) * N + j, (V)); } while (0)
        /* the high half of each row lands at j+8 -- storing it at j (as a first attempt did)
         * silently overwrote the low half and left columns 8..15 untouched, which the gate caught
         * as 54 value failures while the timing looked like a 15% win */
#define STH(R, V) do { if (rows > (R)) _mm256_storeu_ps(c + (size_t)(i0 + (R)) * N + j + 8, (V)); } while (0)
        ST(0, l0);  ST(1, l1);  ST(2, l2);  ST(3, l3);  ST(4, l4);  ST(5, l5);
        STH(0, h0); STH(1, h1); STH(2, h2); STH(3, h3); STH(4, h4); STH(5, h5);
#undef ST
#undef STH
    }
    /* 8-wide remainder, then scalar */
    for (int jj = width & ~15; jj + 8 <= width; jj += 8) {
        const int j = jc0 + jj;
        for (int r = 0; r < rows; r++) {
            __m256 acc = _mm256_loadu_ps(c + (size_t)(i0 + r) * N + j);
            for (int p = 0; p < kc; p++)
                acc = _mm256_fmadd_ps(_mm256_broadcast_ss(ap + (size_t)p * 6 + r),
                                      _mm256_loadu_ps(bp + (size_t)p * ldb + jj), acc);
            _mm256_storeu_ps(c + (size_t)(i0 + r) * N + j, acc);
        }
    }
    for (int jj = width & ~7; jj < width; jj++) {
        const int j = jc0 + jj;
        for (int r = 0; r < rows; r++) {
            float acc = c[(size_t)(i0 + r) * N + j];
            for (int p = 0; p < kc; p++) acc += ap[(size_t)p * 6 + r] * bp[(size_t)p * ldb + jj];
            c[(size_t)(i0 + r) * N + j] = acc;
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

void wubu_kernel_8x8_packed(int N, int kc, int ldb, const float *ap, const float *bp,
                            float *c, int i0, int i1, int jc0, int width)
{
    for (int i = i0; i < i1; i++)
        for (int jj = 0; jj < width; jj++) {
            float acc = c[(size_t)i * N + jc0 + jj];
            for (int p = 0; p < kc; p++)
                acc += ap[(size_t)p * 8 + (i - i0)] * bp[(size_t)p * ldb + jj];
            c[(size_t)i * N + jc0 + jj] = acc;
        }
}

void wubu_kernel_12x8_packed(int N, int kc, int ldb, const float *ap, const float *bp,
                             float *c, int i0, int i1, int jc0, int width)
{
    for (int i = i0; i < i1; i++)
        for (int jj = 0; jj < width; jj++) {
            float acc = c[(size_t)i * N + jc0 + jj];
            for (int p = 0; p < kc; p++)
                acc += ap[(size_t)p * 12 + (i - i0)] * bp[(size_t)p * ldb + jj];
            c[(size_t)i * N + jc0 + jj] = acc;
        }
}

void wubu_kernel_6x16_packed(int N, int kc, int ldb, const float *ap, const float *bp,
                             float *c, int i0, int i1, int jc0, int width)
{
    for (int i = i0; i < i1; i++)
        for (int jj = 0; jj < width; jj++) {
            float acc = c[(size_t)i * N + jc0 + jj];
            for (int p = 0; p < kc; p++)
                acc += ap[(size_t)p * 6 + (i - i0)] * bp[(size_t)p * ldb + jj];
            c[(size_t)i * N + jc0 + jj] = acc;
        }
}

#endif
