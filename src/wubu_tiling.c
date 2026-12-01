/*
 * wubu_tiling.c -- the tile grid, its two traversal orders, and one blocked product.
 *
 * The interesting part is not the arithmetic: it is that the traversal order is a knob.
 * A GEMM visit can be described as a walk over a (tm x tn) grid of tiles, and there is no
 * reason for that walk to be lexicographic. Z order is the quadtree walk of the same grid:
 * split into quadrants, recurse. Tiles that are close in Z order are close in both axes,
 * which is the property that makes a tile's working set stay resident for its successor.
 */
#include "wubu_tiling.h"
#include "wubu_internal.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <stdlib.h>
#include <string.h>

struct wubu_tiling {
    int           m, n, k;
    wubu_tile_cfg cfg;
    int           tm, tn;      /* tiles across rows, columns */
    int           kslices;     /* ceil(k / kt) */
};

static int ceil_div(int a, int b) { return b > 0 ? (a + b - 1) / b : 0; }

wubu_tiling *wubu_tiling_new(int m, int n, int k, const wubu_tile_cfg *cfg)
{
    if (!cfg) return NULL;
    if (m <= 0 || n <= 0 || k <= 0) return NULL;
    if (cfg->mt <= 0 || cfg->nt <= 0 || cfg->kt <= 0) return NULL;

    wubu_tiling *t = (wubu_tiling *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->m = m; t->n = n; t->k = k;
    t->cfg = *cfg;
    t->tm = ceil_div(m, cfg->mt);
    t->tn = ceil_div(n, cfg->nt);
    t->kslices = ceil_div(k, cfg->kt);
    return t;
}

/* Rows of a tile handed to the microkernel in one call. This is a cache decision (one tile's C
 * block should stay resident across the k slices), not a structural one: it only subdivides a tile,
 * so no value of it can change which elements are computed. */
enum { WUBU_MICRO_STRIP_ROWS = 64 };

/* Cache-oblivious recursion stops at a leaf this wide, in elements. It is a base-case convenience,
 * not a tuned block: the hierarchy above it does the blocking. Named so it stops being a bare 16 in
 * the middle of a recursion. */
enum { WUBU_RECURSIVE_LEAF = 16 };

/* One row per packed loop variant: shape and entry point together, derived from wubu_internal.h.
 * Selecting a variant is a table lookup, so no branch can drift from the shape it claims. */
typedef struct {
    int          mr;   /* rows of C this kernel accumulates per pass */
    int          nr;   /* columns of C, one or two vector registers wide */
    int          mt;   /* does this variant spread its row strips over threads? */
    wubu_pack_fn fn;
} wubu_packed_desc;

static const wubu_packed_desc PACKED_BY_LOOP[] = {
    [WUBU_LOOP_PACKED]      = { WUBU_MR_8x8,  WUBU_NR_8x8,  0, wubu_kernel_8x8_packed  },
    [WUBU_LOOP_PACKED_MT]   = { WUBU_MR_8x8,  WUBU_NR_8x8,  1, wubu_kernel_8x8_packed  },
    [WUBU_LOOP_PACKED12]    = { WUBU_MR_12x8, WUBU_NR_12x8, 0, wubu_kernel_12x8_packed },
    [WUBU_LOOP_PACKED12_MT] = { WUBU_MR_12x8, WUBU_NR_12x8, 1, wubu_kernel_12x8_packed },
    [WUBU_LOOP_PACKED6_MT]  = { WUBU_MR_6x16, WUBU_NR_6x16, 1, wubu_kernel_6x16_packed },
};

static int loop_is_packed(wubu_loop_order l)
{
    return l == WUBU_LOOP_PACKED || l == WUBU_LOOP_PACKED_MT || l == WUBU_LOOP_PACKED12 ||
           l == WUBU_LOOP_PACKED12_MT || l == WUBU_LOOP_PACKED6_MT;
}

void wubu_tiling_free(wubu_tiling *t) { free(t); }

int wubu_tiling_tile_count(const wubu_tiling *t) { return t ? t->tm * t->tn : 0; }
int wubu_tiling_k_slices(const wubu_tiling *t) { return t ? t->kslices : 0; }
const wubu_tile_cfg *wubu_tiling_cfg(const wubu_tiling *t) { return t ? &t->cfg : NULL; }

/* ---- traversal orders ---------------------------------------------------- */

static void z_walk(int r0, int c0, int r1, int c1, int *rows, int *cols, int *at)
{
    /* [r0,r1) x [c0,c1) as a half-open tile range. Split both axes until single tiles. */
    if (r1 - r0 <= 1 && c1 - c0 <= 1) {
        rows[*at] = r0;
        cols[*at] = c0;
        (*at)++;
        return;
    }
    int rm = r0 + (r1 - r0) / 2;
    int cm = c0 + (c1 - c0) / 2;
    if (rm == r0) rm = r0 + 1;
    if (cm == c0) cm = c0 + 1;
    /* NW, NE, SW, SE -- the quadtree order that gives Z its locality */
    z_walk(r0, c0, rm, cm, rows, cols, at);
    if (c1 > cm) z_walk(r0, cm, rm, c1, rows, cols, at);
    if (r1 > rm) z_walk(rm, c0, r1, cm, rows, cols, at);
    if (r1 > rm && c1 > cm) z_walk(rm, cm, r1, c1, rows, cols, at);
}

int wubu_tiling_order_of(const wubu_tiling *t, int *rows, int *cols)
{
    if (!t || !rows || !cols) return -1;
    const int total = t->tm * t->tn;
    if (t->cfg.order == WUBU_ORDER_ROW) {
        int at = 0;
        for (int r = 0; r < t->tm; r++)
            for (int c = 0; c < t->tn; c++) { rows[at] = r; cols[at] = c; at++; }
        return total;
    }
    int at = 0;
    z_walk(0, 0, t->tm, t->tn, rows, cols, &at);
    return at;
}

/* ---- the product --------------------------------------------------------- */


/* ---- cache-oblivious recursion ------------------------------------------- */

/* Frigo/Leiserson/Prokop/Ramachandran style: there is no tile size to choose. The block
 * structure *emerges* from halving whichever of the three dimensions is currently largest,
 * until a leaf is small enough to compute in place. The leaf is the only parameter, and it
 * is a base-case convenience, not a tuned block size -- that is the distinction the 2016
 * space-filling-curve study found to matter, and the reason a flat tile walk leaves so
 * little on the table: the hierarchy does the blocking, not a table of sizes. */
static void rec_gemm(const float *a, const float *b, float *c,
                     int M, int N, int K,
                     int i0, int i1, int j0, int j1, int k0, int k1, int leaf)
{
    const int di = i1 - i0, dj = j1 - j0, dk = k1 - k0;
    if (di <= leaf && dj <= leaf) {
        for (int i = i0; i < i1; i++) {
            const float *ai = a + (size_t)i * K;
            float *ci = c + (size_t)i * N;
            for (int p = k0; p < k1; p++) {
                const float aip = ai[p];
                const float *bp = b + (size_t)p * N;
                for (int j = j0; j < j1; j++) ci[j] += aip * bp[j];
            }
        }
        return;
    }
    if (dk >= di && dk >= dj) {
        const int km = k0 + dk / 2;
        rec_gemm(a, b, c, M, N, K, i0, i1, j0, j1, k0, km, leaf);
        rec_gemm(a, b, c, M, N, K, i0, i1, j0, j1, km, k1, leaf);
    } else if (di >= dj) {
        const int im = i0 + di / 2;
        rec_gemm(a, b, c, M, N, K, i0, im, j0, j1, k0, k1, leaf);
        rec_gemm(a, b, c, M, N, K, im, i1, j0, j1, k0, k1, leaf);
    } else {
        const int jm = j0 + dj / 2;
        rec_gemm(a, b, c, M, N, K, i0, i1, j0, jm, k0, k1, leaf);
        rec_gemm(a, b, c, M, N, K, i0, i1, jm, j1, k0, k1, leaf);
    }
}

int wubu_tiling_run(wubu_tiling *t, const float *a, const float *b, float *c)
{
    if (!t || !a || !b || !c) return -1;

    const int M = t->m, N = t->n, K = t->k;
    const int mt = t->cfg.mt, nt = t->cfg.nt, kt = t->cfg.kt;
    const int total = t->tm * t->tn;

    int *rows = (int *)malloc((size_t)total * sizeof(int));
    int *cols = (int *)malloc((size_t)total * sizeof(int));
    if (!rows || !cols) { free(rows); free(cols); return -1; }
    wubu_tiling_order_of(t, rows, cols);

    memset(c, 0, (size_t)M * N * sizeof(float));

    if (loop_is_packed(t->cfg.loop)) {
        /* BLIS-shaped nest: jc -> pc -> ic. A column panel of B is packed for one k slice and
         * stays resident while every 8-row strip of A streams through it. Two earlier shapes
         * were measured and both lost: i-outer/j-inner re-read all of B per A strip (0.58-0.81x
         * of the plain microkernel), and packing the whole K at once lost at 512^3 because the
         * panel then exceeded what the slice loop wants to keep resident.
         *
         * In the MT variant the ic loop is the parallel one: every thread writes a disjoint
         * band of C rows, so no reduction and no false sharing beyond a row boundary. Each
         * thread gets its OWN A strip buffer -- sharing one would be a data race that still
         * produces plausible numbers most of the time, which is the worst kind of bug. */
        const wubu_packed_desc *kd = &PACKED_BY_LOOP[t->cfg.loop];
        const int ldb = nt, kc = kt;
        const int strip = kd->mr;      /* from the kernel's published shape, never restated here */
        const int mt_on = kd->mt;
        int nthreads = 1;
#if defined(_OPENMP)
        if (mt_on) {
            /* Static splits are fine when the strip count divides evenly across threads; at
             * M=1024 there are 171 strips over 8 threads, so the last thread runs a whole strip
             * past the others. WUBU_MT_SCHED=dynamic lets that be measured instead of assumed. */
            static int sched_set = 0;
            if (!sched_set) {
                const char *e = getenv("WUBU_MT_SCHED");
                const char *ch = getenv("WUBU_MT_CHUNK");
                const int chunk = ch ? atoi(ch) : 0;
                omp_set_schedule((e && strcmp(e, "static") == 0) ? omp_sched_static
                                                                 : omp_sched_dynamic, chunk);
                sched_set = 1;
            }
            nthreads = omp_get_max_threads();
        }
#else
        (void)mt_on;
#endif
        float *bp = (float *)malloc((size_t)ldb * kc * sizeof(float));
        float **aps = (float **)malloc((size_t)nthreads * sizeof(float *));
        if (!bp || !aps) { free(bp); free(aps); free(rows); free(cols); return -1; }
        for (int q = 0; q < nthreads; q++) {
            aps[q] = (float *)malloc((size_t)strip * kc * sizeof(float));
            if (!aps[q]) {
                for (int r = 0; r < q; r++) free(aps[r]);
                free(aps); free(bp); free(rows); free(cols);
                return -1;
            }
        }
        for (int j0 = 0; j0 < N; j0 += nt) {
            const int width = (j0 + nt <= N) ? nt : (N - j0);
            for (int k0 = 0; k0 < K; k0 += kc) {
                const int this_kc = (k0 + kc <= K) ? kc : (K - k0);
                /* Packing the B panel is the one serial phase left inside the (jc, pc) stages, so
                 * every thread waits on it while seven idle. Spread it too: rows are independent. */
#if defined(_OPENMP) && !defined(WUBU_SERIAL_PACK)
#pragma omp parallel for schedule(static) if(mt_on)
#endif
                for (int p = 0; p < this_kc; p++) {
                    const float *src = b + (size_t)(k0 + p) * N + j0;
                    float *dst = bp + (size_t)p * ldb;
                    /* A row of the panel is contiguous in the source, so this is a memcpy.
                     * Measured against the element-wise loop interleaved on the same cores: no
                     * difference (670 vs 656 at 1024^3, 585 vs 610 at 2048^3) -- packing is not
                     * a meaningful share of the instruction stream once the kernel is this wide.
                     * memcpy is kept because it is shorter, not because it is faster. */
                    memcpy(dst, src, (size_t)width * sizeof(float));
                    if (width < ldb) memset(dst + width, 0, (size_t)(ldb - width) * sizeof(float));
                }
                const int strips = (M + strip - 1) / strip;
#if defined(_OPENMP)
#pragma omp parallel for schedule(runtime) num_threads(nthreads) if(mt_on)
#endif
                for (int st = 0; st < strips; st++) {
                    const int i0 = st * strip;
                    const int i1 = (i0 + strip <= M) ? i0 + strip : M;
                    const int nrows = i1 - i0;
#if defined(_OPENMP)
                    float *ap = aps[mt_on ? omp_get_thread_num() : 0];
#else
                    float *ap = aps[0];
#endif
                    for (int p = 0; p < this_kc; p++)
                        for (int r = 0; r < strip; r++)
                            ap[(size_t)p * strip + r] =
                                (r < nrows) ? a[(size_t)(i0 + r) * K + k0 + p] : 0.0f;
                    kd->fn(N, this_kc, ldb, ap, bp, c, i0, i1, j0, width);
                }
            }
        }
        for (int q = 0; q < nthreads; q++) free(aps[q]);
        free(aps); free(bp); free(rows); free(cols);
        return 0;
    }

    if (t->cfg.loop == WUBU_LOOP_MICRO) {
        /* ONE nest, both orders.
         *
         * The traversal supplies only the tile sequence; row-major is the identity sequence, Z is the
         * quadtree one. Everything else -- tile extent, k slicing, the inner strip -- is shared, so a
         * difference between the two measures the traversal and nothing else. The previous shape had
         * two hand-written nests that disagreed: the Z nest took its row origin AND its tile height
         * from a stray 64-row constant instead of cfg.mt, computed the top half of every tile and
         * left the rest of C at zero, while still passing a test that only checked tile visits.
         *
         * The strip is an inner decomposition of a tile whose only job is keeping one tile's C block
         * resident. It is derived, and the loop runs to i1 by construction, so it cannot lose rows:
         * the class of bug above is unrepresentable here rather than merely absent. */
        const int strip = (WUBU_MICRO_STRIP_ROWS < mt) ? WUBU_MICRO_STRIP_ROWS : mt;
        for (int idx = 0; idx < total; idx++) {
            const int i0 = rows[idx] * mt;
            const int j0 = cols[idx] * nt;
            const int i1 = (i0 + mt <= M) ? i0 + mt : M;
            const int j1 = (j0 + nt <= N) ? j0 + nt : N;
            for (int k0 = 0; k0 < K; k0 += kt) {
                const int k1 = (k0 + kt <= K) ? k0 + kt : K;
                for (int ii = i0; ii < i1; ii += strip) {
                    const int ie = (ii + strip <= i1) ? ii + strip : i1;
                    wubu_kernel_8x8(M, N, K, a, b, c, ii, ie, j0, j1, k0, k1);
                }
            }
        }
        free(rows); free(cols);
        return 0;
    }

    if (t->cfg.loop == WUBU_LOOP_RECURSIVE) {
        const int leaf = (mt > 0) ? mt : WUBU_RECURSIVE_LEAF;
        rec_gemm(a, b, c, M, N, K, 0, M, 0, N, 0, K, leaf);
        free(rows); free(cols);
        return 0;
    }

    if (t->cfg.loop == WUBU_LOOP_K_OUTER) {
        /* Slices outer: every tile is visited once per slice. Cheap on A/B panels, but each
         * tile pays for them again on the next slice, so traversal order has little to say. */
        for (int k0 = 0; k0 < K; k0 += kt) {
            const int k1 = (k0 + kt <= K) ? k0 + kt : K;
            for (int idx = 0; idx < total; idx++) {
                const int i0 = rows[idx] * mt, j0 = cols[idx] * nt;
                const int i1 = (i0 + mt <= M) ? i0 + mt : M;
                const int j1 = (j0 + nt <= N) ? j0 + nt : N;
                for (int i = i0; i < i1; i++) {
                    const float *ai = a + (size_t)i * K;
                    float *ci = c + (size_t)i * N;
                    for (int p = k0; p < k1; p++) {
                        const float aip = ai[p];
                        const float *bp = b + (size_t)p * N;
                        for (int j = j0; j < j1; j++) ci[j] += aip * bp[j];
                    }
                }
            }
        }
    } else {
        /* Tiles outer: finish a tile's whole k range before moving on, so its C block stays
         * resident and the next tile's panels are the ones the traversal just brought in.
         * This is the configuration in which the visit order is a real knob. */
        for (int idx = 0; idx < total; idx++) {
            const int i0 = rows[idx] * mt, j0 = cols[idx] * nt;
            const int i1 = (i0 + mt <= M) ? i0 + mt : M;
            const int j1 = (j0 + nt <= N) ? j0 + nt : N;
            for (int i = i0; i < i1; i++) {
                const float *ai = a + (size_t)i * K;
                float *ci = c + (size_t)i * N;
                for (int p = 0; p < K; p++) {
                    const float aip = ai[p];
                    const float *bp = b + (size_t)p * N;
                    for (int j = j0; j < j1; j++) ci[j] += aip * bp[j];
                }
            }
        }
    }
    free(rows); free(cols);
    return 0;
}

void wubu_tiling_reference(int m, int n, int k, const float *a, const float *b, float *c)
{
    memset(c, 0, (size_t)m * n * sizeof(float));
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++) {
            const float aip = a[(size_t)i * k + p];
            const float *bp = b + (size_t)p * n;
            float *ci = c + (size_t)i * n;
            for (int j = 0; j < n; j++) ci[j] += aip * bp[j];
        }
}
