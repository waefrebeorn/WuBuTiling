/*
 * test_tiling.c -- the gate: every configuration must compute the same product, and both
 * traversal orders must cover the tile grid exactly once.
 *
 * The order test is the one that matters. A traversal bug that visits a tile twice and
 * skips another still produces *plausible* numbers on random data unless you compare
 * against a reference, so both checks are here: coverage (a permutation of the grid) and
 * value (max |diff| against an untiled i-k-j product).
 */
#include "wubu_tiling.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int checks = 0, failed = 0;

#define CHECK(cond, msg) do { \
    checks++; \
    if (!(cond)) { failed++; printf("  FAIL: %s\n", msg); } \
} while (0)

/* awkward shapes on purpose: tile sizes that do not divide the matrix */
static const int shapes[][3] = {
    { 64, 64, 64 },
    { 67, 53, 71 },
    { 1, 1, 1 },
    { 128, 33, 17 },
};

int main(void)
{
    const int mtv[] = { 7, 16, 32, 64 };
    const int ktv[] = { 8, 16, 64 };

    for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++) {
        const int m = shapes[s][0], n = shapes[s][1], k = shapes[s][2];
        float *a = (float *)malloc((size_t)m * k * sizeof(float));
        float *b = (float *)malloc((size_t)k * n * sizeof(float));
        float *ref = (float *)malloc((size_t)m * n * sizeof(float));
        float *got = (float *)malloc((size_t)m * n * sizeof(float));
        if (!a || !b || !ref || !got) return 1;

        unsigned seed = 12345u + (unsigned)s;
        for (size_t i = 0; i < (size_t)m * k; i++) { seed = seed * 1103515245u + 12345u; a[i] = (float)((seed >> 16) % 2001) / 1000.0f - 1.0f; }
        for (size_t i = 0; i < (size_t)k * n; i++) { seed = seed * 1103515245u + 12345u; b[i] = (float)((seed >> 16) % 2001) / 1000.0f - 1.0f; }
        wubu_tiling_reference(m, n, k, a, b, ref);

        for (size_t t = 0; t < sizeof mtv / sizeof *mtv; t++)
            for (size_t q = 0; q < sizeof ktv / sizeof *ktv; q++)
                for (int order = 0; order < 2; order++)
                for (int loop = 0; loop < 9; loop++) {
                    wubu_tile_cfg cfg = { mtv[t], mtv[t], ktv[q], (wubu_tile_order)order,
                                          (wubu_loop_order)loop };
                    wubu_tiling *til = wubu_tiling_new(m, n, k, &cfg);
                    CHECK(til != NULL, "tiling_new accepts a valid configuration");
                    if (!til) continue;
                    CHECK(wubu_tiling_run(til, a, b, got) == 0, "run succeeds");

                    double maxdiff = 0.0, maxref = 0.0;
                    for (size_t i = 0; i < (size_t)m * n; i++) {
                        double d = fabs((double)got[i] - (double)ref[i]);
                        if (d > maxdiff) maxdiff = d;
                        if (fabs((double)ref[i]) > maxref) maxref = fabs((double)ref[i]);
                    }
                    /* float accumulation order differs by tiling, so exact equality is the
                     * wrong gate; relative tolerance scaled by the matrix depth. */
                    const double tol = 1e-5 * (double)k * (maxref > 1.0 ? maxref : 1.0);
                    CHECK(maxdiff <= tol, "product matches the untiled reference");

                    /* coverage: the order is a permutation of the tile grid */
                    const int tiles = wubu_tiling_tile_count(til);
                    int *rows = (int *)malloc((size_t)tiles * sizeof(int));
                    int *cols = (int *)malloc((size_t)tiles * sizeof(int));
                    int *seen = (int *)calloc((size_t)tiles, sizeof(int));
                    if (rows && cols && seen) {
                        const int got_tiles = wubu_tiling_order_of(til, rows, cols);
                        CHECK(got_tiles == tiles, "order materialises every tile");
                        int ok = 1;
                        /* no (row,col) may repeat: the walk must be a permutation */
                        for (int i = 0; i < got_tiles && ok; i++)
                            for (int j = i + 1; j < got_tiles; j++)
                                if (rows[i] == rows[j] && cols[i] == cols[j]) { ok = 0; break; }
                        CHECK(ok, "no tile is visited twice");
                    }
                    free(rows); free(cols); free(seen);
                    wubu_tiling_free(til);
                }

        free(a); free(b); free(ref); free(got);
    }

    /* both orders must cover the same tile set */
    {
        wubu_tile_cfg cr = { 16, 16, 16, WUBU_ORDER_ROW, WUBU_LOOP_K_OUTER };
        wubu_tile_cfg cz = { 16, 16, 16, WUBU_ORDER_Z, WUBU_LOOP_K_OUTER };
        wubu_tiling *tr = wubu_tiling_new(100, 100, 100, &cr);
        wubu_tiling *tz = wubu_tiling_new(100, 100, 100, &cz);
        CHECK(tr && tz, "both order tilings construct");
        if (tr && tz) {
            const int tiles = wubu_tiling_tile_count(tr);
            CHECK(tiles == wubu_tiling_tile_count(tz), "the two orders see the same grid size");
            CHECK(wubu_tiling_k_slices(tr) == 7, "k slices = ceil(100/16)");
            int *r1 = (int *)malloc((size_t)tiles * sizeof(int));
            int *c1 = (int *)malloc((size_t)tiles * sizeof(int));
            int *r2 = (int *)malloc((size_t)tiles * sizeof(int));
            int *c2 = (int *)malloc((size_t)tiles * sizeof(int));
            if (r1 && c1 && r2 && c2) {
                const int n1 = wubu_tiling_order_of(tr, r1, c1);
                const int n2 = wubu_tiling_order_of(tz, r2, c2);
                CHECK(n1 == tiles && n2 == tiles, "both orders materialise the full grid");
                /* every (row,col) of the Z walk exists in the row-major walk */
                int all_found = 1;
                for (int i = 0; i < n2 && all_found; i++) {
                    int found = 0;
                    for (int j = 0; j < n1; j++)
                        if (r1[j] == r2[i] && c1[j] == c2[i]) { found = 1; break; }
                    if (!found) all_found = 0;
                }
                CHECK(all_found, "Z order visits the same tile set as row-major");
            }
            free(r1); free(c1); free(r2); free(c2);
        }
        wubu_tiling_free(tr); wubu_tiling_free(tz);
    }

    /* Z order must compute the SAME PRODUCT as row-major, at the tile sizes the sweep actually
     * uses. The coverage check above only proves each tile is visited once; it says nothing about
     * whether the visited tile covers the rows it claims. The MICRO+Z path once took its row origin
     * and its tile height from the kernel's 64-row inner strip instead of the grid's mt, so with
     * mt=128 it silently computed the top half of every tile and left the rest of C zero -- and the
     * coverage check still passed. Numbers, not visits. */
    {
        const int shapes[][3] = { {512,512,512}, {128,512,512}, {512,128,512}, {256,384,512}, {1024,256,512} };
        const wubu_loop_order loops[] = { WUBU_LOOP_MICRO, WUBU_LOOP_PACKED_MT, WUBU_LOOP_PACKED6_MT };
        for (size_t si = 0; si < sizeof(shapes)/sizeof(shapes[0]); si++) {
            const int m = shapes[si][0], n = shapes[si][1], k = shapes[si][2];
            float *a = (float *)malloc((size_t)m * k * sizeof(float));
            float *b = (float *)malloc((size_t)k * n * sizeof(float));
            float *ref = (float *)malloc((size_t)m * n * sizeof(float));
            float *got = (float *)malloc((size_t)m * n * sizeof(float));
            unsigned st = 12345u;
            for (long i = 0; i < (long)m * k; i++) { st = st * 1664525u + 1013904223u; a[i] = (float)((int)((st >> 8) % 2001) - 1000) / 1000.0f; }
            for (long i = 0; i < (long)k * n; i++) { st = st * 1664525u + 1013904223u; b[i] = (float)((int)((st >> 8) % 2001) - 1000) / 1000.0f; }
            wubu_tiling_reference(m, n, k, a, b, ref);
            for (size_t li = 0; li < sizeof(loops)/sizeof(loops[0]); li++) {
                wubu_tile_cfg cfg = { 128, 128, 16, WUBU_ORDER_Z, loops[li] };
                wubu_tiling *t = wubu_tiling_new(m, n, k, &cfg);
                if (!t) continue;
                memset(got, 0, (size_t)m * n * sizeof(float));
                wubu_tiling_run(t, a, b, got);
                wubu_tiling_free(t);
                double worst = 0.0, scale = 1e-30;
                long zeros = 0;
                for (long i = 0; i < (long)m * n; i++) {
                    worst = fmax(worst, fabs((double)ref[i] - (double)got[i]));
                    scale = fmax(scale, fabs((double)ref[i]));
                    if (got[i] == 0.0f) zeros++;
                }
                char msg[192];
                snprintf(msg, sizeof msg, "Z order computes the whole product: %dx%dx%d loop=%d (rel %.1e, %ld zero cells)",
                         m, n, k, (int)loops[li], worst / scale, zeros);
                CHECK(worst / scale < 2e-4 && zeros == 0, msg);
            }
            free(a); free(b); free(ref); free(got);
        }
    }

    /* invalid configurations are refused, not silently accepted */
    {
        wubu_tile_cfg bad = { 0, 16, 16, WUBU_ORDER_ROW, WUBU_LOOP_K_OUTER };
        CHECK(wubu_tiling_new(64, 64, 64, &bad) == NULL, "zero tile row is refused");
        wubu_tile_cfg good = { 16, 16, 16, WUBU_ORDER_ROW, WUBU_LOOP_K_OUTER };
        CHECK(wubu_tiling_new(0, 64, 64, &good) == NULL, "zero m is refused");
    }

    printf("%d checks, %d failed\n", checks, failed);
    return failed != 0;
}
