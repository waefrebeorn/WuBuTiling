/* tile_gpu -- the WuBuTiling question asked of a second device.
 *
 * The repo's thesis is that a GEMM's tile-grid TRAVERSAL ORDER is a first-class parameter next to
 * tile shape, and that Z order (the quadtree walk) keeps a tile's working set hot for its successor
 * where row-major keeps only one axis close. On a CPU that was measured to matter; on a GPU the
 * blocks do not run in program order either, but the order they are LAUNCHED in still decides which
 * blocks are resident together and therefore what shares L2. So the same sweep is meaningful here,
 * and this tool runs it instead of assuming the answer transfers.
 *
 * Three modes:
 *   gate   -- compare every kernel configuration against the CPU reference product
 *   sweep  -- (mt, nt, kt, order) grid on the device, GFLOPS per point
 *   tandem -- split the row range between the CPU tiling kernel and the GPU kernel, run BOTH at the
 *             same time, and report what the pair does that neither alone can
 *
 * Build: see the tile_gpu rule in the Makefile (the C sources are compiled by $(CC) because they use
 * AVX2 intrinsics, then linked against the CUDA objects).
 */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>
#include <string>

#include "wubu_tiling.h"

/* ------------------------------------------------------------------ device kernels */

__device__ __forceinline__ int morton_decode(int code, int *x, int *y)
{
    /* inverse of the bit-interleave, for power-of-two grids only */
    int xx = 0, yy = 0, bit = 0;
    for (int b = 0; b < 16; b++) {
        xx |= ((code >> (2 * b)) & 1) << b;
        yy |= ((code >> (2 * b + 1)) & 1) << b;
    }
    *x = xx; *y = yy;
    return 0;
}

/* Shared-memory tiled SGEMM. Every thread owns a TM x TN register sub-tile.
 * The grid is launched 1-D and the linear block id is mapped to (tile_row, tile_col) either
 * row-major or by Z order -- that mapping is the parameter under test. */
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
sgemm_tile(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C,
           int m, int n, int k, int tiles_n, int order)
{
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];

    const int tid = threadIdx.y * (BN / TN) + threadIdx.x;
    const int nthreads = (BM / TM) * (BN / TN);
    int ti, tj;
    if (order == 0) {
        ti = blockIdx.x / tiles_n;
        tj = blockIdx.x % tiles_n;
    } else {
        morton_decode(blockIdx.x, &ti, &tj);
    }
    const int row0 = ti * BM, col0 = tj * BN;

    float acc[TM][TN];
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += BK) {
        /* load A tile: BM x BK, each thread takes nthreads-th of it, transposed into As[k][m] */
        for (int idx = tid; idx < BM * BK; idx += nthreads) {
            const int r = idx % BM, c = idx / BM;         /* r = row in tile, c = k offset */
            const int gr = row0 + r, gc = k0 + c;
            As[c][r] = (gr < m && gc < k) ? A[(size_t)gr * k + gc] : 0.0f;
        }
        /* load B tile: BK x BN, row-major into Bs[k][n] */
        for (int idx = tid; idx < BK * BN; idx += nthreads) {
            const int r = idx / BN, c = idx % BN;         /* r = k offset, c = col in tile */
            const int gr = k0 + r, gc = col0 + c;
            Bs[r][c] = (gr < k && gc < n) ? B[(size_t)gr * n + gc] : 0.0f;
        }
        __syncthreads();

        for (int c = 0; c < BK; c++) {
            float a_reg[TM], b_reg[TN];
            for (int i = 0; i < TM; i++) a_reg[i] = As[c][threadIdx.y * TM + i];
            for (int j = 0; j < TN; j++) b_reg[j] = Bs[c][threadIdx.x * TN + j];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }

    for (int i = 0; i < TM; i++) {
        const int gr = row0 + threadIdx.y * TM + i;
        if (gr >= m) continue;
        for (int j = 0; j < TN; j++) {
            const int gc = col0 + threadIdx.x * TN + j;
            if (gc < n) C[(size_t)gr * n + gc] = acc[i][j];
        }
    }
}

/* ------------------------------------------------------------------ host helpers */

static void fill(std::vector<float> &v, size_t nn, unsigned seed)
{
    v.resize(nn);
    unsigned st = seed;
    for (size_t i = 0; i < nn; i++) {
        st = st * 1664525u + 1013904223u;
        v[i] = (float)((int)((st >> 8) % 2001) - 1000) / 1000.0f;
    }
}

struct cfg_t { int bm, bn, bk, tm, tn; const char *name; };

static const cfg_t CFGS[] = {
    {128, 128, 16, 8, 8, "128x128x16 8x8"},
    {128,  64, 16, 8, 4, "128x64x16  8x4"},
    { 64, 128, 16, 4, 8, "64x128x16  4x8"},
    { 64,  64, 16, 4, 4, "64x64x16   4x4"},
    {128, 128, 32, 8, 8, "128x128x32 8x8"},
    { 64,  64, 32, 4, 4, "64x64x32   4x4"},
};
static const int NCFG = (int)(sizeof(CFGS) / sizeof(CFGS[0]));

static cudaError_t launch(const cfg_t &c, int order, dim3 grid, dim3 block,
                          const float *A, const float *B, float *C, int m, int n, int k, int tiles_n)
{
#define CASE(BM, BN, BK, TM, TN) \
    if (c.bm == BM && c.bn == BN && c.bk == BK && c.tm == TM && c.tn == TN) { \
        sgemm_tile<BM, BN, BK, TM, TN><<<grid, block>>>(A, B, C, m, n, k, tiles_n, order); \
        return cudaGetLastError(); }
    CASE(128, 128, 16, 8, 8) CASE(128, 64, 16, 8, 4) CASE(64, 128, 16, 4, 8)
    CASE(64, 64, 16, 4, 4) CASE(128, 128, 32, 8, 8) CASE(64, 64, 32, 4, 4)
#undef CASE
    return cudaErrorInvalidConfiguration;
}

static double rel_range(const std::vector<float> &ref, const std::vector<float> &got, int from, int to, int n)
{
    double worst = 0, sc = 1e-30;
    for (int r = from; r < to; r++)
        for (int c = 0; c < n; c++) {
            const size_t i = (size_t)r * n + c;
            worst = std::max(worst, fabs((double)ref[i] - (double)got[i]));
            sc = std::max(sc, fabs((double)ref[i]));
        }
    return worst / sc;
}

static double rel_err(const std::vector<float> &a, const std::vector<float> &b)
{
    double worst = 0, sc = 1e-30;
    for (size_t i = 0; i < a.size(); i++) {
        worst = std::max(worst, fabs((double)a[i] - (double)b[i]));
        sc = std::max(sc, fabs((double)a[i]));
    }
    return worst / sc;
}

/* ------------------------------------------------------------------ modes */

static int mode_gate(void)
{
    const int sizes[][3] = { {256, 256, 256}, {128, 384, 192}, {192, 128, 320}, {300, 260, 340} };
    int bad = 0, cases = 0;
    for (auto &s : sizes) {
        const int m = s[0], n = s[1], k = s[2];
        std::vector<float> A, B, Cref((size_t)m * n), Cg((size_t)m * n);
        fill(A, (size_t)m * k, 11u + m); fill(B, (size_t)k * n, 22u + n);
        wubu_tiling_reference(m, n, k, A.data(), B.data(), Cref.data());

        float *dA, *dB, *dC;
        cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4); cudaMalloc(&dC, Cg.size() * 4);
        cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);

        for (int ci = 0; ci < NCFG; ci++) {
            const cfg_t &c = CFGS[ci];
            const int tiles_n = (n + c.bn - 1) / c.bn;
            const int tiles_m = (m + c.bm - 1) / c.bm;
            const int total = tiles_m * tiles_n;
            for (int order = 0; order < 2; order++) {
                if (order == 1) {   /* Z order needs a power-of-two square grid */
                    int p = 1; while (p < tiles_m || p < tiles_n) p <<= 1;
                    if (p * p != total) continue;
                }
                dim3 block(c.bn / c.tn, c.bm / c.tm);
                cudaError_t e = launch(c, order, dim3(total), block, dA, dB, dC, m, n, k, tiles_n);
                if (e != cudaSuccess) { printf("  launch failed %s: %s\n", c.name, cudaGetErrorString(e)); bad++; continue; }
                e = cudaDeviceSynchronize();
                if (e != cudaSuccess) { printf("  run failed %s: %s\n", c.name, cudaGetErrorString(e)); bad++; continue; }
                cudaMemcpy(Cg.data(), dC, Cg.size() * 4, cudaMemcpyDeviceToHost);
                const double r = rel_err(Cref, Cg);
                cases++;
                if (!(r < 2e-4)) { bad++; printf("  MISMATCH %dx%dx%d %s order=%s rel=%.2e\n", m, n, k, c.name, order ? "Z" : "row", r); }
            }
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        printf("  %dx%dx%d gated against wubu_tiling_reference\n", m, n, k);
    }
    printf("GATE: %d/%d configurations matched\n", cases - bad, cases);
    return bad ? 1 : 0;
}

static int mode_sweep(int size)
{
    const int m = size, n = size, k = size;
    std::vector<float> A, B, C((size_t)m * n);
    fill(A, (size_t)m * k, 3u); fill(B, (size_t)k * n, 5u);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4); cudaMalloc(&dC, C.size() * 4);
    cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);

    const double flops = 2.0 * m * n * k;
    printf("GPU sweep %dx%dx%d float32 (best of 5)\n", m, n, k);
    printf("%-18s %-5s %10s %10s\n", "config", "order", "GFLOPS", "ms");

    double best = 0; std::string bestname;
    for (int ci = 0; ci < NCFG; ci++) {
        const cfg_t &c = CFGS[ci];
        const int tiles_n = (n + c.bn - 1) / c.bn;
        const int tiles_m = (m + c.bm - 1) / c.bm;
        const int total = tiles_m * tiles_n;
        dim3 block(c.bn / c.tn, c.bm / c.tm);
        const char *onm[2] = {"row", "z"};
        for (int order = 0; order < 2; order++) {
            if (order == 1) {
                int p = 1; while (p < tiles_m || p < tiles_n) p <<= 1;
                if (p * p != total) continue;      /* Z needs an exact power-of-two square grid */
            }
            /* warm-up + timing */
            if (launch(c, order, dim3(total), block, dA, dB, dC, m, n, k, tiles_n) != cudaSuccess) continue;
            cudaDeviceSynchronize();
            double bestms = 1e30;
            for (int rep = 0; rep < 5; rep++) {
                cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
                cudaEventRecord(a0);
                launch(c, order, dim3(total), block, dA, dB, dC, m, n, k, tiles_n);
                cudaEventRecord(a1); cudaEventSynchronize(a1);
                float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
                bestms = std::min(bestms, (double)ms);
                cudaEventDestroy(a0); cudaEventDestroy(a1);
            }
            const double gf = flops / (bestms * 1e6);
            printf("%-18s %-5s %10.1f %10.3f\n", c.name, onm[order], gf, bestms);
            if (gf > best) { best = gf; bestname = std::string(c.name) + " " + onm[order]; }
        }
    }
    printf("\nbest: %s at %.1f GFLOPS\n", bestname.c_str(), best);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}

/* ---- tandem: CPU tiling kernel and GPU kernel on disjoint row ranges, at the same time ---- */

/* The CPU side of the tandem run: the configuration the repo's own sweep selects. Named here so the
 * split factor below and the reference product can never be computed with different settings. */
static const wubu_tile_cfg CPU_CFG = { 128, 128, 16, WUBU_ORDER_Z, WUBU_LOOP_MICRO };

static double cpu_product(const float *A, const float *B, float *C, int m, int n, int k, int reps)
{
    const wubu_tile_cfg cfg = CPU_CFG;
    wubu_tiling *t = wubu_tiling_new(m, n, k, &cfg);
    if (!t) { printf("  [cpu] tiling_new REJECTED %dx%dx%d\n", m, n, k); return 0.0; }
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::steady_clock::now();
        const int rrun = wubu_tiling_run(t, A, B, C);
        if (rrun != 0) { printf("  [cpu] tiling_run failed rc=%d\n", rrun); }
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    wubu_tiling_free(t);
    return best;
}

static int mode_tandem(int size)
{
    const int m = size, n = size, k = size;
    std::vector<float> A, B, Ccpu((size_t)m * n), Ct((size_t)m * n);
    fill(A, (size_t)m * k, 17u); fill(B, (size_t)k * n, 19u);

    /* GPU config: the sweep winner among block shapes, whichever it is */
    const cfg_t gc = CFGS[0];
    const int bm = gc.bm;
    const int tiles_n = (n + gc.bn - 1) / gc.bn;
    float *dA, *dB, *dC;
    cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4); cudaMalloc(&dC, Ccpu.size() * 4);
    cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);

    const double flops = 2.0 * m * n * k;

    /* CPU alone, over the whole matrix */
    const double cpu_s = cpu_product(A.data(), B.data(), Ccpu.data(), m, n, k, 2);
    /* GPU alone, over the whole matrix */
    double gpu_s = 1e30;
    {
        const int t_m = (m + bm - 1) / bm, t_n = (n + gc.bn - 1) / gc.bn;
        dim3 block(gc.bn / gc.tn, gc.bm / gc.tm);
        launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, m, n, k, t_n);
        cudaDeviceSynchronize();
        for (int r = 0; r < 3; r++) {
            cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
            cudaEventRecord(a0);
            launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, m, n, k, t_n);
            cudaEventRecord(a1); cudaEventSynchronize(a1);
            float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
            gpu_s = std::min(gpu_s, (double)ms / 1000.0);
            cudaEventDestroy(a0); cudaEventDestroy(a1);
        }
    }

    printf("tandem %dx%dx%d  (CPU tiling vs GPU tiled kernel)\n", m, n, k);
    printf("  CPU alone %8.1f GFLOPS (%.3f s)\n", flops / cpu_s / 1e9, cpu_s);
    printf("  GPU alone %8.1f GFLOPS (%.3f s)\n", flops / gpu_s / 1e9, gpu_s);
    printf("\n%8s %10s %10s %10s %8s\n", "cpu rows", "cpu ms", "gpu ms", "wall ms", "GFLOPS");

    const int bm_g = gc.bm;
    double best_gf = 0; int best_cpu_rows = 0; double worst_rel = 0.0;
    for (int frac = 0; frac <= 8; frac++) {
        int cpu_rows = (m * frac) / 8;
        cpu_rows -= cpu_rows % gc.bm;                /* align the split to the GPU tile height */
        if (cpu_rows > m) cpu_rows = m;
        const int gpu_rows = m - cpu_rows;

        double cm = 0, gm = 0;
        auto wall0 = std::chrono::steady_clock::now();
        std::thread ct;
        if (cpu_rows > 0) {
            ct = std::thread([&]() {
                auto a = std::chrono::steady_clock::now();
                cpu_product(A.data(), B.data(), Ct.data(), cpu_rows, n, k, 1);
                auto b = std::chrono::steady_clock::now();
                cm = std::chrono::duration<double>(b - a).count();
            });
        }
        if (gpu_rows > 0) {
            const int t_m = (gpu_rows + bm_g - 1) / bm_g, t_n = (n + gc.bn - 1) / gc.bn;
            dim3 block(gc.bn / gc.tn, gc.bm / gc.tm);
            cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
            cudaEventRecord(a0);
            {
                /* unchecked launch errors were the reason a half-written C reached the verifier */
                cudaError_t le = launch(gc, 0, dim3(t_m * t_n), block,
                       dA + (size_t)cpu_rows * k, dB, dC + (size_t)cpu_rows * n,
                       gpu_rows, n, k, t_n);
                if (le != cudaSuccess) printf("  [gpu] launch failed: %s\n", cudaGetErrorString(le));
            }
            cudaEventRecord(a1); cudaEventSynchronize(a1);
            float ms = 0; cudaEventElapsedTime(&ms, a0, a1); gm = ms / 1000.0;
            cudaEventDestroy(a0); cudaEventDestroy(a1);
            /* The GPU half lives in dC; without this copy the combined buffer is half stale and the
             * verification below reports rel=1.0. That is exactly what it did on the first run. */
            cudaMemcpy(Ct.data() + (size_t)cpu_rows * n, dC + (size_t)cpu_rows * n,
                       (size_t)gpu_rows * n * sizeof(float), cudaMemcpyDeviceToHost);
        }
        if (ct.joinable()) ct.join();
        auto wall1 = std::chrono::steady_clock::now();
        const double wall = std::chrono::duration<double>(wall1 - wall0).count();
        const double gf = flops / wall / 1e9;
        printf("%8d %10.1f %10.1f %10.1f %8.1f\n", cpu_rows, cm * 1e3, gm * 1e3, wall * 1e3, gf);
        /* Every split rewrites all of C (cpu_rows + gpu_rows == m), so the combined result can be
         * checked against the CPU-only product right here -- a tandem split that is fast and wrong
         * must not survive to the table. */
        if (cpu_rows > 0 && gpu_rows > 0) {
            const double rc = rel_range(Ccpu, Ct, 0, cpu_rows, n);
            const double rg = rel_range(Ccpu, Ct, cpu_rows, m, n);
            printf("           cpu-half rel=%.1e  gpu-half rel=%.1e\n", rc, rg);
            worst_rel = std::max(worst_rel, std::max(rc, rg));
        }
        if (gf > best_gf) { best_gf = gf; best_cpu_rows = cpu_rows; }
    }

    /* correctness of the tandem result at the winning split */
    printf("\nbest split: cpu_rows=%d at %.1f GFLOPS (%.2fx CPU alone, %.2fx GPU alone)\n",
           best_cpu_rows, best_gf, best_gf / (flops / cpu_s / 1e9), best_gf / (flops / gpu_s / 1e9));
    printf("combined result vs CPU-only product: worst rel=%.2e %s\n",
           worst_rel, worst_rel < 2e-4 ? "OK" : "MISMATCH");
    if (!(worst_rel < 2e-4)) return 1;

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}

/* ---- overlap: two INDEPENDENT products, one per device, sequential vs concurrent ----
 *
 * Splitting a single product cannot beat the faster device -- wall time is the max of the two
 * halves, and when one device is 27x faster the optimum split is 100% of it. What does pay is
 * giving the two devices DIFFERENT work at the same time: a workload of independent products
 * costs t_cpu + t_gpu if run in sequence and max(t_cpu, t_gpu) if overlapped, so a balanced pair
 * halves the wall clock and the CPU's share becomes free. This is the regime that matters for a
 * model split across devices (dense layers host-side, experts on the card). */
static int mode_overlap(int gpu_size, int cpu_size)
{
    const cfg_t gc = CFGS[0];
    std::vector<float> Ag, Bg, Cg((size_t)gpu_size * gpu_size);
    std::vector<float> Ac, Bc, Cc((size_t)cpu_size * cpu_size);
    fill(Ag, (size_t)gpu_size * gpu_size, 31u); fill(Bg, (size_t)gpu_size * gpu_size, 37u);
    fill(Ac, (size_t)cpu_size * cpu_size, 41u); fill(Bc, (size_t)cpu_size * cpu_size, 43u);

    float *dA, *dB, *dC;
    cudaMalloc(&dA, Ag.size() * 4); cudaMalloc(&dB, Bg.size() * 4); cudaMalloc(&dC, Cg.size() * 4);
    cudaMemcpy(dA, Ag.data(), Ag.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, Bg.data(), Bg.size() * 4, cudaMemcpyHostToDevice);

    const int g = gpu_size, c = cpu_size;
    const int t_m = (g + gc.bm - 1) / gc.bm, t_n = (g + gc.bn - 1) / gc.bn;
    dim3 block(gc.bn / gc.tn, gc.bm / gc.tm);

    const double fg = 2.0 * g * g * g, fc = 2.0 * c * c * c;

    /* Warm-up: the first launch pays module load and context setup (~0.5 ms here). Charging that to
     * the sequential run invented a 2.30x "win" on a first attempt; a timing that includes start-up
     * is not a timing of the work. */
    launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, g, g, g, t_n);
    cudaDeviceSynchronize();
    cpu_product(Ac.data(), Bc.data(), Cc.data(), c, c, c, 1);

    /* sequential: GPU product, then CPU product */
    auto s0 = std::chrono::steady_clock::now();
    launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, g, g, g, t_n);
    cudaDeviceSynchronize();
    const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
    const double tc = cpu_product(Ac.data(), Bc.data(), Cc.data(), c, c, c, 1);
    const double seq = tg + tc;

    /* concurrent: both at once */
    std::vector<float> Cc2((size_t)c * c);
    auto p0 = std::chrono::steady_clock::now();
    std::thread ct([&]() { cpu_product(Ac.data(), Bc.data(), Cc2.data(), c, c, c, 1); });
    launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, g, g, g, t_n);
    cudaDeviceSynchronize();
    if (ct.joinable()) ct.join();
    const double par = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();

    /* the CPU product must be identical whether or not the GPU is busy beside it */
    const double rel = rel_err(Cc, Cc2);
    /* and the GPU product must still be the right product when it shares the machine */
    std::vector<float> Cg_ref(Cg.size()), Cg_got(Cg.size());
    cpu_product(Ag.data(), Bg.data(), Cg_ref.data(), g, g, g, 1);
    cudaMemcpy(Cg_got.data(), dC, Cg.size() * 4, cudaMemcpyDeviceToHost);
    const double relg = rel_err(Cg_ref, Cg_got);
    printf("overlap: GPU %d^3 (%.1f GFLOPS) + CPU %d^3 (%.1f GFLOPS)\n",
           g, fg / tg / 1e9, c, fc / tc / 1e9);
    printf("  sequential  %8.3f ms\n", seq * 1e3);
    printf("  concurrent  %8.3f ms   %.2fx\n", par * 1e3, seq / par);
    printf("  CPU result identical under contention: rel=%.1e %s\n", rel, rel == 0.0 ? "OK" : "CHANGED");
    printf("  GPU result vs CPU product:            rel=%.1e %s\n", relg, relg < 2e-4 ? "OK" : "MISMATCH");

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return (rel == 0.0 && relg < 2e-4) ? 0 : 1;
}


/* --- model-shaped products: where does the card stop being worth it? ---------------------------------
 * Every GEMM this engine issues is a small M (prefill batch) times a weight matrix. The tiled GPU
 * kernel has a fixed cost per launch, so there is an M below which the CPU wins outright; that
 * crossover is what a heterogeneous dispatcher needs, and it cannot be assumed. */
static int mode_shapes()
{
    struct shp { const char *name; int m, n, k; };
    const shp list[] = {
        {"tiny     32x32x32      ", 32,     32,     32},
        {"tiny     64x64x64      ", 64,     64,     64},
        {"tiny    128x128x128    ", 128,   128,    128},
        {"head     128 x d       ", 128,   128,   2304},
        {"decode matvec  d x d   ", 1,    2304,   2304},
        {"decode down    d x ff  ", 1,    2304,   1152},
        {"LM head       voc x d  ", 1,  201024,   2304},
        {"prefill  16   d x d    ", 16,   2304,   2304},
        {"prefill  64   d x d    ", 64,   2304,   2304},
        {"prefill 256   d x d    ", 256,  2304,   2304},
        {"LM head  16   voc x d  ", 16, 201024,   2304},
        {"LM head  64   voc x d  ", 64, 201024,   2304},
        {"square  512            ", 512,   512,    512},
        {"square 2048            ", 2048, 2048,   2048},
    };
    const cfg_t gc = CFGS[0];
    printf("%-24s %10s %10s %9s %9s %8s\n", "shape", "CPU GF/s", "GPU GF/s", "CPU ms", "GPU ms", "faster");
    int cpu_best_m = -1;   /* largest M at which the CPU still wins; -1 = none seen */
    for (const shp &q : list) {
        const int m = q.m, n = q.n, k = q.k;
        std::vector<float> A, B, Cc((size_t)m * n), Cg((size_t)m * n);
        fill(A, (size_t)m * k, 17u); fill(B, (size_t)k * n, 19u);
        const double flops = 2.0 * m * n * k;

        const double cs = cpu_product(A.data(), B.data(), Cc.data(), m, n, k, 2);

        float *dA, *dB, *dC;
        cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4); cudaMalloc(&dC, Cg.size() * 4);
        cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
        const int t_m = (m + gc.bm - 1) / gc.bm, t_n = (n + gc.bn - 1) / gc.bn;
        dim3 block(gc.bn / gc.tn, gc.bm / gc.tm);
        launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, m, n, k, t_n);   /* warm */
        cudaDeviceSynchronize();
        double gs = 1e30;
        for (int r = 0; r < 3; r++) {
            cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
            cudaEventRecord(a0);
            launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, m, n, k, t_n);
            cudaEventRecord(a1); cudaEventSynchronize(a1);
            float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
            gs = std::min(gs, (double)ms / 1000.0);
            cudaEventDestroy(a0); cudaEventDestroy(a1);
        }
        cudaMemcpy(Cg.data(), dC, Cg.size() * 4, cudaMemcpyDeviceToHost);
        const double rel = rel_err(Cc, Cg);
        const bool gpu_wins = gs < cs;
        if (!gpu_wins && m > cpu_best_m) cpu_best_m = m;
        printf("%-24s %10.1f %10.1f %9.3f %9.3f %8s  rel=%.1e\n", q.name,
               flops / cs / 1e9, flops / gs / 1e9, cs * 1e3, gs * 1e3,
               gpu_wins ? "GPU" : "CPU", rel);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    if (cpu_best_m < 0)
        printf("\ncrossover: none in this set -- the card wins EVERY shape tested, down to 32^3.\n"
               "  A dispatcher that routes by shape has nothing to route on here; the CPU is a\n"
               "  throughput share (%% below), not a specialist.\n");
    else
        printf("\ncrossover: the CPU still wins up to M=%d\n", cpu_best_m);
    return 0;
}

/* --- a queue of independent products, shared between the devices -------------------------------------
 * Splitting ONE product cannot beat the faster device (see `tandem`). Sharing a QUEUE can: while the
 * card works on the big items, the CPU eats the small ones, and both finish sooner than the card
 * finishing everything. Items are dispatched by measured preference, not by a guess. */
static int mode_queue(int big, int small, int n_big, int n_small)
{
    const cfg_t gc = CFGS[0];
    struct item { int m, n, k; bool gpu; };
    std::vector<item> q;
    for (int i = 0; i < n_big; i++) q.push_back({big, big, big, true});
    for (int i = 0; i < n_small; i++) q.push_back({small, small, small, false});

    /* buffers: one arena per device, sized for the largest item */
    const size_t bigsz = (size_t)big * big;
    std::vector<float> Ag(bigsz), Bg(bigsz), Cg(bigsz), Ah(bigsz), Bh(bigsz), Ch(bigsz);
    fill(Ag, bigsz, 17u); fill(Bg, bigsz, 19u); fill(Ah, bigsz, 17u); fill(Bh, bigsz, 19u);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bigsz * 4); cudaMalloc(&dB, bigsz * 4); cudaMalloc(&dC, bigsz * 4);

    auto gpu_item = [&](const item &it) {
        const int t_m = (it.m + gc.bm - 1) / gc.bm, t_n = (it.n + gc.bn - 1) / gc.bn;
        dim3 block(gc.bn / gc.tn, gc.bm / gc.tm);
        launch(gc, 0, dim3(t_m * t_n), block, dA, dB, dC, it.m, it.n, it.k, t_n);
    };
    auto cpu_item = [&](const item &it) {
        cpu_product(Ah.data(), Bh.data(), Ch.data(), it.m, it.n, it.k, 1);
    };

    double flops = 0; for (const item &it : q) flops += 2.0 * it.m * it.n * it.k;

    /* warm both devices so start-up is not charged to either arm */
    gpu_item(q[0]); cudaDeviceSynchronize(); cpu_item(q.back());

    /* A: the card does everything */
    auto t0 = std::chrono::steady_clock::now();
    for (const item &it : q) gpu_item(it);
    cudaDeviceSynchronize();
    const double wall_gpu = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    /* B: the card takes the big items while the CPU takes the small ones */
    t0 = std::chrono::steady_clock::now();
    std::thread ct([&]() { for (const item &it : q) if (!it.gpu) cpu_item(it); });
    for (const item &it : q) if (it.gpu) gpu_item(it);
    cudaDeviceSynchronize();
    ct.join();
    const double wall_both = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    printf("queue: %d x %d^3 on the card + %d x %d^3 on the CPU   (%.2f GFLOP)\n",
           n_big, big, n_small, small, flops / 1e9);
    printf("  card alone      %8.2f ms  %8.1f GFLOPS\n", wall_gpu * 1e3, flops / wall_gpu / 1e9);
    printf("  card + CPU      %8.2f ms  %8.1f GFLOPS   %.2fx\n",
           wall_both * 1e3, flops / wall_both / 1e9, wall_gpu / wall_both);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return (wall_both <= wall_gpu) ? 0 : 1;
}

/* --- the M=1 kernel the model actually spends its decode on ---------------------------------------
 * A tiled GEMM at M=1 computes 128-row tiles with 127 rows empty, so it is really a bandwidth test
 * wearing a GEMM's clothes. y[n] = sum_k A[k][n] * x[k] with A row-major is coalesced if threads walk
 * the COLUMNS, so one thread owns four output columns and streams the rows. */
__global__ void gemv4_k(const float4 *__restrict__ A, const float *__restrict__ x,
                        float4 *__restrict__ y, int rows, int n4)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n4) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < rows; ++r) {
        const float4 a = A[(size_t)r * n4 + c];
        const float xv = x[r];
        acc.x += a.x * xv; acc.y += a.y * xv; acc.z += a.z * xv; acc.w += a.w * xv;
    }
    y[c] = acc;
}

static int mode_gemv(int rows, int cols)
{
    std::vector<float> A((size_t)rows * cols), x((size_t)rows), yt((size_t)cols), yg((size_t)cols);
    fill(A, A.size(), 17u); fill(x, x.size(), 23u);

    /* reference: the CPU's own tiled path, which is what the engine runs today */
    /* cpu_product(A, B, C, m, n, k) is A[m x k] * B[k x n]: the left operand at m=1 is the
     * activation vector, not the weight matrix. Passing the weights there reads k*cols elements
     * out of a rows-long buffer -- the first version of this did exactly that and segfaulted. */
    const double cs = cpu_product(x.data(), A.data(), yt.data(), 1, cols, rows, 2);

    float *dA, *dx, *dy; const size_t bytes = A.size() * 4;
    cudaMalloc(&dA, bytes); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, yt.size() * 4);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

    const int n4 = cols / 4;
    const int threads = 256, blocks = (n4 + threads - 1) / threads;
    gemv4_k<<<blocks, threads>>>((const float4 *)dA, dx, (float4 *)dy, rows, n4);
    cudaDeviceSynchronize();
    {
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) { printf("gemv launch failed (blocks=%d n4=%d): %s\n", blocks, n4, cudaGetErrorString(le)); return 2; }
    }
    double gs = 1e30;
    for (int r = 0; r < 5; r++) {
        cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        gemv4_k<<<blocks, threads>>>((const float4 *)dA, dx, (float4 *)dy, rows, n4);
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
        gs = std::min(gs, (double)ms / 1000.0);
        cudaEventDestroy(a0); cudaEventDestroy(a1);
    }
    cudaMemcpy(yg.data(), dy, yt.size() * 4, cudaMemcpyDeviceToHost);
    const double rel = rel_err(yt, yg);

    /* the tiled GEMM on the same product, for the comparison that matters */
    const cfg_t gc = CFGS[0];
    const int t_m = (1 + gc.bm - 1) / gc.bm, t_n = (cols + gc.bn - 1) / gc.bn;
    dim3 block(gc.bn / gc.tn, gc.bm / gc.tm);
    float *dC; cudaMalloc(&dC, yt.size() * 4);
    /* the tiled kernel wants C = A[m x k] * B[k x n] too: the activation is A, the weights are B */
    launch(gc, 0, dim3(t_m * t_n), block, dx, dA, dC, 1, cols, rows, t_n);
    cudaDeviceSynchronize();
    {
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) { printf("tiled launch failed: %s\n", cudaGetErrorString(le)); return 2; }
    }
    double ts = 1e30;
    for (int r = 0; r < 5; r++) {
        cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        launch(gc, 0, dim3(t_m * t_n), block, dx, dA, dC, 1, cols, rows, t_n);
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
        ts = std::min(ts, (double)ms / 1000.0);
        cudaEventDestroy(a0); cudaEventDestroy(a1);
    }

    const double gb = bytes / 1e9;
    printf("gemv %d x %d (one token, %.1f MB of weights)\n", rows, cols, gb * 1e3);
    printf("  CPU tiled     %8.3f ms  %6.1f GB/s  %6.1f GFLOPS\n", cs * 1e3, gb / cs, 2.0 * rows * cols / cs / 1e9);
    printf("  GPU tiled     %8.3f ms  %6.1f GB/s  %6.1f GFLOPS\n", ts * 1e3, gb / ts, 2.0 * rows * cols / ts / 1e9);
    printf("  GPU gemv4     %8.3f ms  %6.1f GB/s  %6.1f GFLOPS   %.2fx vs GPU tiled, %.1fx vs CPU   rel=%.1e\n",
           gs * 1e3, gb / gs, 2.0 * rows * cols / gs / 1e9, ts / gs, cs / gs, rel);
    cudaFree(dA); cudaFree(dx); cudaFree(dy); cudaFree(dC);
    return (rel < 2e-4) ? 0 : 1;
}

int main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "sweep";
    const int size = (argc > 2) ? atoi(argv[2]) : 1024;

    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { printf("no CUDA device\n"); return 1; }
    printf("device: %s, %d SMs, %.1f GiB\n", p.name, p.multiProcessorCount, p.totalGlobalMem / 1073741824.0);

    if (!strcmp(mode, "gate"))   return mode_gate();
    if (!strcmp(mode, "sweep"))  return mode_sweep(size);
    if (!strcmp(mode, "tandem")) return mode_tandem(size);
    if (!strcmp(mode, "overlap")) return mode_overlap(size, (argc > 3) ? atoi(argv[3]) : 256);
    if (!strcmp(mode, "shapes"))  return mode_shapes();
    if (!strcmp(mode, "gemv"))    return mode_gemv(size, (argc > 3) ? atoi(argv[3]) : 2304);
    if (!strcmp(mode, "queue"))
        return mode_queue(size, (argc > 3) ? atoi(argv[3]) : 256,
                          (argc > 4) ? atoi(argv[4]) : 8, (argc > 5) ? atoi(argv[5]) : 16);
    printf("usage: %s gate|sweep|tandem|overlap|shapes|queue|gemv [gpu_size] [cpu_size] [n_big] [n_small]\n", argv[0]);
    return 1;
}
