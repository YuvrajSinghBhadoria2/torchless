// Physics check for speculative decoding: does one batched pass over a Q8_0
// weight matrix (K input rows) cost ~the same as ONE single-row pass, instead
// of K times as much? If yes, we can produce K tokens per weight read.
//
// build: clang -O3 -mavx2 -mf16c -mfma -o /tmp/gemm_micro tools/gemm_micro.c -lm -lpthread
// run:   /tmp/gemm_micro [rows] [cols] [K]
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct __attribute__((packed)) { uint16_t d; int8_t qs[32]; } block_q8_0;

static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
static inline __m256 mul_sum_i8_pairs_float(__m256i x, __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return _mm256_cvtepi32_ps(p32);
}

static void quantize(const float *x, int8_t *qx, float *xs, int K) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < K / 32; b++) {
        __m256 v0 = _mm256_loadu_ps(x + b * 32), v1 = _mm256_loadu_ps(x + b * 32 + 8);
        __m256 v2 = _mm256_loadu_ps(x + b * 32 + 16), v3 = _mm256_loadu_ps(x + b * 32 + 24);
        __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
                                  _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3)));
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m)); m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        float amax = _mm_cvtss_f32(m), scale = amax > 0 ? amax / 127.0f : 1.0f;
        xs[b] = scale;
        __m256 iv = _mm256_set1_ps(1.0f / scale);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, iv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, iv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, iv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, iv));
        __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
        i0 = _mm256_min_epi32(_mm256_max_epi32(i0, lo), hi);
        i1 = _mm256_min_epi32(_mm256_max_epi32(i1, lo), hi);
        i2 = _mm256_min_epi32(_mm256_max_epi32(i2, lo), hi);
        i3 = _mm256_min_epi32(_mm256_max_epi32(i3, lo), hi);
        __m256i p8 = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        p8 = _mm256_permutevar8x32_epi32(p8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i *)(qx + b * 32), p8);
    }
}

// One output row, one input row: reads the whole weight row once.
static void gemv1(const block_q8_0 *w, const int8_t *qx, const float *xs,
                  int N, int nblk, float *out) {
    for (int r = 0; r < N; r++) {
        const block_q8_0 *rp = w + (size_t)r * nblk;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nblk; b++) {
            __m256i q8 = _mm256_loadu_si256((const __m256i *)rp[b].qs);
            __m256i x8 = _mm256_loadu_si256((const __m256i *)(qx + b * 32));
            __m256 pf = mul_sum_i8_pairs_float(x8, q8);
            acc = _mm256_fmadd_ps(pf, _mm256_set1_ps(f16_to_f32(rp[b].d) * xs[b]), acc);
        }
        out[r] = hsum256_ps(acc);
    }
}

// Batched: for each weight row, load each block ONCE and dot it against all K
// input rows. Reads the matrix once total instead of K times.
#define GEN_GEMM(NK)                                                            \
static void gemm##NK(const block_q8_0 *w, const int8_t *qx, const float *xs,    \
                     int N, int nblk, float *out) {                             \
    for (int r = 0; r < N; r++) {                                               \
        const block_q8_0 *rp = w + (size_t)r * nblk;                            \
        __m256 acc[NK];                                                         \
        for (int k = 0; k < NK; k++) acc[k] = _mm256_setzero_ps();              \
        for (int b = 0; b < nblk; b++) {                                        \
            const __m256i q8 = _mm256_loadu_si256((const __m256i *)rp[b].qs);   \
            const float wd = f16_to_f32(rp[b].d);                               \
            for (int k = 0; k < NK; k++) {                                      \
                const __m256i x8 = _mm256_loadu_si256(                          \
                    (const __m256i *)(qx + (size_t)k * nblk * 32 + b * 32));    \
                const __m256 pf = mul_sum_i8_pairs_float(x8, q8);               \
                acc[k] = _mm256_fmadd_ps(pf, _mm256_set1_ps(wd * xs[k * nblk + b]), acc[k]); \
            }                                                                   \
        }                                                                       \
        for (int k = 0; k < NK; k++) out[(size_t)k * N + r] = hsum256_ps(acc[k]); \
    }                                                                           \
}
GEN_GEMM(2) GEN_GEMM(4) GEN_GEMM(6) GEN_GEMM(8)

typedef struct { const block_q8_0 *w; const int8_t *qx; const float *xs; int N, nblk, K, mode; float *out; } job;
static void *work(void *a) {
    job *j = (job *)a;
    if (j->mode == 0) {
        for (int k = 0; k < j->K; k++) gemv1(j->w, j->qx + (size_t)k * j->nblk * 32,
                                            j->xs + (size_t)k * j->nblk, j->N, j->nblk,
                                            j->out + (size_t)k * j->N);
    } else if (j->K == 2) gemm2(j->w, j->qx, j->xs, j->N, j->nblk, j->out);
    else if (j->K == 4) gemm4(j->w, j->qx, j->xs, j->N, j->nblk, j->out);
    else if (j->K == 6) gemm6(j->w, j->qx, j->xs, j->N, j->nblk, j->out);
    else gemm8(j->w, j->qx, j->xs, j->N, j->nblk, j->out);
    return NULL;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 8192;
    int Kd = argc > 2 ? atoi(argv[2]) : 2048;
    int K = argc > 3 ? atoi(argv[3]) : 4;
    int nt = argc > 4 ? atoi(argv[4]) : 1;
    int nblk = Kd / 32;
    size_t wbytes = (size_t)N * nblk * sizeof(block_q8_0);
    block_q8_0 *w = aligned_alloc(64, wbytes);
    for (size_t i = 0; i < (size_t)N * nblk; i++) {
        w[i].d = 0x3c00;  // 1.0
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((i * 31 + j * 7) % 255 - 127);
    }
    int8_t *qx = aligned_alloc(64, (size_t)K * nblk * 32);
    float *xs = aligned_alloc(64, (size_t)K * nblk * sizeof(float));
    float *xin = aligned_alloc(64, (size_t)K * Kd * sizeof(float));
    for (int k = 0; k < K; k++) {
        for (int i = 0; i < Kd; i++) xin[(size_t)k * Kd + i] = sinf(i * 0.01f + k);
        quantize(xin + (size_t)k * Kd, qx + (size_t)k * nblk * 32, xs + (size_t)k * nblk, Kd);
    }
    float *o_seq = aligned_alloc(64, (size_t)K * N * sizeof(float));
    float *o_bat = aligned_alloc(64, (size_t)K * N * sizeof(float));

    // Correctness: batched must match K sequential passes.
    job j = {w, qx, xs, N, nblk, K, 0, o_seq};
    work(&j);
    j.mode = 1; j.out = o_bat; work(&j);
    double maxd = 0;
    for (int i = 0; i < K * N; i++) { double d = fabs(o_seq[i] - o_bat[i]); if (d > maxd) maxd = d; }

    // Timing: split rows across nt threads, each thread with its own output region.
    double tseq = 1e9, tbat = 1e9;
    float *scratch = aligned_alloc(64, (size_t)K * N * sizeof(float));
    for (int rep = 0; rep < 3; rep++) {
        for (int mode = 0; mode < 2; mode++) {
            pthread_t th[16]; job jobs[16];
            int per = (N + nt - 1) / nt;
            double t0 = now();
            for (int t = 0; t < nt; t++) {
                int lo = t * per, hi = lo + per; if (hi > N) hi = N;
                jobs[t] = (job){w + (size_t)lo * nblk, qx, xs, hi - lo, nblk, K, mode,
                                scratch + (size_t)t * K * per};
                pthread_create(&th[t], NULL, work, &jobs[t]);
            }
            for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
            double dt = now() - t0;
            if (mode == 0) { if (dt < tseq) tseq = dt; }
            else { if (dt < tbat) tbat = dt; }
        }
    }
    printf("matrix %dx%d Q8_0 = %.1f MB, batch K=%d, threads=%d\n", N, Kd, wbytes / 1e6, K, nt);
    printf("max |seq - batched| = %.6f  %s\n", maxd, maxd < 1e-3 ? "OK" : "MISMATCH");
    printf("sequential (K passes): %7.2f ms   %.1f GB/s effective\n", tseq * 1e3, wbytes / 1e9 / tseq);
    printf("batched    (1 pass)  : %7.2f ms   %.1f GB/s effective\n", tbat * 1e3, wbytes / 1e9 / tbat);
    printf("speedup              : %.2fx   (ideal %d.00x)\n", tseq / tbat, K);
    return 0;
}
