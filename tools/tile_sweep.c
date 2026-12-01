/*
 * tile_sweep.c -- measure the WuBu Tiling configuration space on this machine.
 *
 * Sweeps every (mt, nt, kt, order) in a bounded set over one matrix size, prints the best
 * configurations with their GFLOPS, and re-runs the survivors at the next size. The point
 * is that a tile choice is a measurement with a spread, not a constant to copy from a blog:
 * the same code prints the worst configuration too, so the reader can see how much the
 * choice is actually worth on this CPU.
 *
 *   ./tile_sweep [size]      default 512
 *   ./tile_sweep 512 csv     machine-readable
 */
#include "wubu_tiling.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float frand(void) { return (float)((rand() % 2001) - 1000) / 1000.0f; }

typedef struct { double gflops; wubu_tile_cfg cfg; } result;

static int cmp_desc(const void *a, const void *b)
{
    const result *x = (const result *)a, *y = (const result *)b;
    return (x->gflops < y->gflops) - (x->gflops > y->gflops);
}

static int run_once(int m, int n, int k, const wubu_tile_cfg *cfg,
                    const float *a, const float *b, float *c, int reps, double *gflops)
{
    wubu_tiling *t = wubu_tiling_new(m, n, k, cfg);
    if (!t) return -1;
    if (wubu_tiling_run(t, a, b, c) != 0) { wubu_tiling_free(t); return -1; }  /* warm */
    double t0 = now_s();
    for (int r = 0; r < reps; r++) wubu_tiling_run(t, a, b, c);
    double dt = now_s() - t0;
    wubu_tiling_free(t);
    if (dt <= 0) return -1;
    *gflops = 2.0 * (double)m * (double)n * (double)k * (double)reps / dt / 1e9;
    return 0;
}

int main(int argc, char **argv)
{
    const int size = argc > 1 ? atoi(argv[1]) : 512;
    const int csv = (argc > 2 && strcmp(argv[2], "csv") == 0);
    const int m = size, n = size, k = size;

    const float *a = (const float *)malloc((size_t)m * k * sizeof(float));
    const float *b = (const float *)malloc((size_t)k * n * sizeof(float));
    float *c = (float *)malloc((size_t)m * n * sizeof(float));
    if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); return 1; }
    srand(7);
    for (size_t i = 0; i < (size_t)m * k; i++) ((float *)a)[i] = frand();
    for (size_t i = 0; i < (size_t)k * n; i++) ((float *)b)[i] = frand();

    static const int dims[] = { 8, 16, 32, 64, 128 };
    static const int kts[] = { 16, 32, 64, 128 };
    const int nd = (int)(sizeof dims / sizeof *dims), nk = (int)(sizeof kts / sizeof *kts);
    const int total = nd * nd * nk * 2 * 5;

    result *rs = (result *)malloc((size_t)total * sizeof(result));
    if (!rs) return 1;

    /* reps chosen so each configuration runs long enough to trust, but the sweep stays
     * under a minute: ~0.27 GFLOP per 512^3 pass. */
    const double target_s = 0.12;
    int at = 0;
    for (int a1 = 0; a1 < nd; a1++)
        for (int b1 = 0; b1 < nd; b1++)
            for (int c1 = 0; c1 < nk; c1++)
                for (int o = 0; o < 2; o++)
                for (int l = 0; l < 5; l++) {
                    wubu_tile_cfg cfg = { dims[a1], dims[b1], kts[c1], (wubu_tile_order)o,
                                          (wubu_loop_order)l };
                    double g = 0.0;
                    int reps = 1;
                    if (run_once(m, n, k, &cfg, a, b, c, reps, &g) != 0) { rs[at].gflops = 0; rs[at].cfg = cfg; at++; continue; }
                    /* scale the repeat count to the target duration, and re-measure */
                    reps = (int)(target_s * g / (2.0 * m * n * k / 1e9));
                    if (reps < 1) reps = 1;
                    if (reps > 8) reps = 8;
                    run_once(m, n, k, &cfg, a, b, c, reps, &g);
                    rs[at].gflops = g;
                    rs[at].cfg = cfg;
                    at++;
                }

    qsort(rs, (size_t)total, sizeof(result), cmp_desc);

    if (csv) {
        printf("mt,nt,kt,order,loop,gflops,size\n");
        for (int i = 0; i < total; i++)
            printf("%d,%d,%d,%s,%s,%.3f,%d\n", rs[i].cfg.mt, rs[i].cfg.nt, rs[i].cfg.kt,
                   rs[i].cfg.order == WUBU_ORDER_Z ? "z" : "row",
                   rs[i].cfg.loop == WUBU_LOOP_TILE_OUTER ? "tile" :
                   rs[i].cfg.loop == WUBU_LOOP_RECURSIVE ? "rec" :
                   rs[i].cfg.loop == WUBU_LOOP_MICRO ? "micro" :
                   rs[i].cfg.loop == WUBU_LOOP_PACKED ? "packed" : "k", rs[i].gflops, size);
        free((void *)a); free((void *)b); free(c); free(rs);
        return 0;
    }

    printf("WuBu Tiling sweep -- %dx%dx%d, float32, %d configurations\n", m, n, k, total);
    printf("%-6s %-6s %-5s %-5s %-5s %10s\n", "mt", "nt", "kt", "order", "loop", "GFLOPS");
    for (int i = 0; i < 10; i++)
        printf("%-6d %-6d %-5d %-5s %-5s %10.2f\n", rs[i].cfg.mt, rs[i].cfg.nt, rs[i].cfg.kt,
               rs[i].cfg.order == WUBU_ORDER_Z ? "z" : "row",
               rs[i].cfg.loop == WUBU_LOOP_TILE_OUTER ? "tile" :
               rs[i].cfg.loop == WUBU_LOOP_RECURSIVE ? "rec" :
               rs[i].cfg.loop == WUBU_LOOP_MICRO ? "micro" :
               rs[i].cfg.loop == WUBU_LOOP_PACKED ? "packed" : "k", rs[i].gflops);
    printf("...\n");
    const result *worst = &rs[total - 1];
    printf("%-6d %-6d %-5d %-5s %-5s %10.2f   <- worst\n", worst->cfg.mt, worst->cfg.nt,
           worst->cfg.kt, worst->cfg.order == WUBU_ORDER_Z ? "z" : "row",
           worst->cfg.loop == WUBU_LOOP_TILE_OUTER ? "tile" :
           worst->cfg.loop == WUBU_LOOP_RECURSIVE ? "rec" :
           worst->cfg.loop == WUBU_LOOP_MICRO ? "micro" :
           worst->cfg.loop == WUBU_LOOP_PACKED ? "packed" : "k", worst->gflops);

    /* best of each (order, loop) pairing, over all shapes: does traversal matter at all? */
    {
        const char *on[2] = { "row", "z" }, *ln[5] = { "k-outer", "tile-outer", "recursive", "microkernel", "packed" };
        printf("\nbest per (order, loop placement):\n");
        for (int o = 0; o < 2; o++)
            for (int l = 0; l < 5; l++) {
                double best = 0.0; int bm = 0, bn = 0, bk = 0;
                for (int i = 0; i < total; i++)
                    if ((int)rs[i].cfg.order == o && (int)rs[i].cfg.loop == l && rs[i].gflops > best) {
                        best = rs[i].gflops; bm = rs[i].cfg.mt; bn = rs[i].cfg.nt; bk = rs[i].cfg.kt;
                    }
                printf("  %-4s %-11s %8.2f GFLOPS  (%dx%dx%d)\n", on[o], ln[l], best, bm, bn, bk);
            }
    }
    /* how much the order alone is worth, holding the tile shape at the winner */
    double best_row = 0.0;
    for (int i = 0; i < total; i++)
        if (rs[i].cfg.order == WUBU_ORDER_ROW &&
            rs[i].cfg.mt == rs[0].cfg.mt && rs[i].cfg.nt == rs[0].cfg.nt && rs[i].cfg.kt == rs[0].cfg.kt) {
            best_row = rs[i].gflops;
            break;
        }
    if (best_row > 0)
        printf("\nsame tile shape (%dx%dx%d): best row-major %.2f GFLOPS vs best overall %.2f GFLOPS (%.2fx)\n",
               rs[0].cfg.mt, rs[0].cfg.nt, rs[0].cfg.kt, best_row, rs[0].gflops, rs[0].gflops / best_row);
    printf("spread across the space: %.2f GFLOPS (best) to %.2f (worst), %.1fx\n",
           rs[0].gflops, worst->gflops, worst->gflops > 0 ? rs[0].gflops / worst->gflops : 0.0);

    free((void *)a); free((void *)b); free(c); free(rs);
    return 0;
}
