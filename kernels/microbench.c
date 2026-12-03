// Isolated Q8_0 GEMV microbenchmark: our 8-row-blocked kernel vs ggml's
// per-row vec_dot (the actual inner loop ggml uses for Q8_0 mul_mat).
//
// Both compute the same thing: per 32-element block, int8 dot * (d_w * d_x).
// ggml reloads the x vector for every output row; ours loads it once per 8
// rows. Single-threaded, so this isolates kernel structure from the thread
// pool and from full-model/system noise.
//
// Reading the result:
//   - cache-resident matrices  -> compute-bound; shows the 8-row ILP/x-reuse win
//   - matrices much larger than L3 -> bandwidth-bound; both engines saturate
//     the memory bus, so parity here is expected and correct
// The full-model decode win (see README) comes from the thread pool, fused
// dispatches and zero graph/sampling overhead, not from single-core bandwidth.
//
// build:
//   clang -O3 -mavx2 -mf16c -mfma -o /tmp/mb microbench.c q8_gemv.c \
//     ../../llama.cpp/build/bin/libggml-cpu.dylib \
//     ../../llama.cpp/build/bin/libggml-base.dylib \
//     ../../llama.cpp/build/bin/libggml.dylib \
//     -Wl,-rpath,$PWD/../../llama.cpp/build/bin -lm -lpthread

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;

extern void q8_gemv_fast(const void *w, const float *x, int N, int K, float *out);
extern void q8_set_threads(int n);
extern void ggml_cpu_init(void);  // builds ggml's fp16->fp32 table
extern void ggml_vec_dot_q8_0_q8_0(int n, float *s, size_t bs,
                                   const void *vx, size_t bx,
                                   const void *vy, size_t by, int nrc);

static void *amalloc(size_t n) {
    size_t r = (n + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, r);
    if (!p) { fprintf(stderr, "alloc %zu failed\n", n); exit(1); }
    return p;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }

static uint64_t rng = 88172645463325252ULL;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static void quant_x(const float *x, int K, block_q8_0 *q) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) { float a = fabsf(x[b * 32 + j]); if (a > amax) amax = a; }
        float d = amax / 127.f; if (d == 0) d = 1e-8f;
        q[b].d = f2h(d);
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(x[b * 32 + j] / d);
            if (v > 127) v = 127; if (v < -127) v = -127;
            q[b].qs[j] = (int8_t)v;
        }
    }
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench(const char *name, int N, int K) {
    int nb = K / 32;
    size_t wbytes = (size_t)N * nb * sizeof(block_q8_0);
    block_q8_0 *w = amalloc(wbytes);
    float *x = amalloc((size_t)K * sizeof(float));
    float *o1 = amalloc((size_t)N * sizeof(float));
    float *o2 = amalloc((size_t)N * sizeof(float));
    block_q8_0 *xq = amalloc((size_t)nb * sizeof(block_q8_0));

    for (int r = 0; r < N; r++)
        for (int b = 0; b < nb; b++) {
            w[(size_t)r * nb + b].d = f2h((0.5f + (xr() % 1000) / 1000.f) * 4.f / 127.f);
            for (int j = 0; j < 32; j++)
                w[(size_t)r * nb + b].qs[j] = (int8_t)((int)(xr() % 255) - 127);
        }
    for (int i = 0; i < K; i++) x[i] = ((int)(xr() % 2001) - 1000) / 1000.f;
    quant_x(x, K, xq);

    q8_set_threads(1);

    // correctness: both must agree (they differ only by fp32 vs fp16 x-scale)
    q8_gemv_fast(w, x, N, K, o1);
    for (int r = 0; r < N; r++) {
        float s; ggml_vec_dot_q8_0_q8_0(K, &s, 0, &w[(size_t)r * nb], 0, xq, 0, 1);
        o2[r] = s;
    }
    float maxd = 0, maxv = 1e-9f;
    for (int r = 0; r < N; r++) {
        float d = fabsf(o1[r] - o2[r]); if (d > maxd) maxd = d;
        if (fabsf(o2[r]) > maxv) maxv = fabsf(o2[r]);
    }

    int reps = (int)(3e8 / ((double)N * K));
    if (reps < 7) reps = 7;
    if (reps > 400) reps = 400;
    double *ta = malloc(sizeof(double) * reps), *tb = malloc(sizeof(double) * reps);
    for (int i = 0; i < reps; i++) {
        double t0 = now(); q8_gemv_fast(w, x, N, K, o1); double t1 = now();
        double t2 = now();
        for (int r = 0; r < N; r++) {
            float s; ggml_vec_dot_q8_0_q8_0(K, &s, 0, &w[(size_t)r * nb], 0, xq, 0, 1);
            o2[r] = s;
        }
        double t3 = now();
        ta[i] = t1 - t0; tb[i] = t3 - t2;
    }
    qsort(ta, reps, sizeof(double), cmpd);
    qsort(tb, reps, sizeof(double), cmpd);
    double ma = ta[reps / 2], mb = tb[reps / 2];
    double gb = (double)wbytes / 1e9;
    printf("%-11s %6.1f MB | ours %7.2f ms %6.2f GB/s | ggml %7.2f ms %6.2f GB/s | %5.2fx | rel %.1e\n",
           name, wbytes / 1e6, ma * 1e3, gb / ma, mb * 1e3, gb / mb, mb / ma, maxd / maxv);

    free(w); free(x); free(o1); free(o2); free(xq); free(ta); free(tb);
}

int main(void) {
    ggml_cpu_init();
    printf("single-thread Q8_0 GEMV: our 8-row block vs ggml per-row vec_dot\n");
    printf("(rel = max output diff / max |ggml|; fp32 vs fp16 x-scale)\n\n");
    bench("cache",     1024, 1024);   // 1.1 MB  -> compute-bound
    bench("135M-ffn",  1536,  576);   // 0.9 MB  -> compute-bound
    bench("2B-attn",   2048, 2048);   // 4.5 MB  -> L3
    bench("2B-ffn",    6144, 2048);   // 13.4 MB -> L3 edge
    bench("135M-head", 49152, 576);   // 30.8 MB -> DRAM
    bench("DRAM-40MB", 65536, 576);   // 41 MB   -> DRAM
    bench("DRAM-71MB", 32768, 2048);  // 71.8 MB -> DRAM
    return 0;
}
