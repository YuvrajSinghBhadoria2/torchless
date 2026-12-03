// Q8_0 GEMV kernels for torchless: AVX2 + F16C + FMA, optional pthread pool.
//
// Two numeric paths:
//   exact: 8-bit x  (Q8 x Q8 -> int32 via int8->int16 widen + vpmaddwd)
//   fast : 6-bit x  (Q8 x Q6 -> int32 via vpmaddubsw on biased weights)
//
// A "batch" call fuses several matrices that share the same input vector
// (e.g. Q/K/V, or gate/up), so x is quantized once and all rows are spread
// over the thread pool in one dispatch.
//
// Build (macOS):
//   clang -O3 -mavx2 -mf16c -mfma -dynamiclib -o libq8.dylib q8_gemv.c -lm -lpthread
// Build (Linux):
//   gcc -O3 -mavx2 -mf16c -mfma -shared -fPIC -o libq8.so q8_gemv.c -lm -lpthread

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[32];
} block_q8_0;

// Q4_0: fp16 scale + 16 packed bytes. Byte i holds value i in its low nibble
// and value i+16 in its high nibble; each stored value means (nibble - 8).
typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[16];
} block_q4_0;

#ifndef R
#define R 8
#endif
#ifndef Q8_PREFETCH
#define Q8_PREFETCH 0
#endif
// Software-prefetch distance in Q8_0 blocks (0 = off). Real decode streams every
// weight from DRAM once per token, so a distance that covers ~100 ns of latency
// (tens of blocks) matters more than the 2-block value used when this was a
// cache-resident experiment.
#ifndef Q8_PREFETCH_DIST
#define Q8_PREFETCH_DIST 0
#endif
#define MAX_THREADS 32
#define MAX_TENSORS 8

static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// ---------------------------------------------------------------------------
// x quantization (AVX2). qmax is 127 (exact) or 63 (fast).
// lrintf semantics = round-to-nearest-even, same as _mm256_cvtps_epi32.
// ---------------------------------------------------------------------------
static void quantize_x(const float *x, int8_t *qx, float *xscale, int *xsum,
                       int K, int qmax) {
    const int nblk = K / 32;
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256i lo = _mm256_set1_epi32(-qmax);
    const __m256i hi = _mm256_set1_epi32(qmax);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int b = 0; b < nblk; b++) {
        const float *xb = x + b * 32;
        __m256 v0 = _mm256_loadu_ps(xb + 0);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 a0 = _mm256_andnot_ps(sign, v0);
        __m256 a1 = _mm256_andnot_ps(sign, v1);
        __m256 a2 = _mm256_andnot_ps(sign, v2);
        __m256 a3 = _mm256_andnot_ps(sign, v3);
        __m256 am = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        float amax = _mm_cvtss_f32(m);
        float scale = amax > 0.0f ? amax / (float)qmax : 1.0f;
        float inv = 1.0f / scale;
        xscale[b] = scale;

        __m256 iv = _mm256_set1_ps(inv);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, iv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, iv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, iv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, iv));
        i0 = _mm256_min_epi32(_mm256_max_epi32(i0, lo), hi);
        i1 = _mm256_min_epi32(_mm256_max_epi32(i1, lo), hi);
        i2 = _mm256_min_epi32(_mm256_max_epi32(i2, lo), hi);
        i3 = _mm256_min_epi32(_mm256_max_epi32(i3, lo), hi);

        __m256i sum = _mm256_add_epi32(_mm256_add_epi32(i0, i1),
                                       _mm256_add_epi32(i2, i3));
        if (xsum) {
            __m128 s = _mm_add_epi32(_mm256_castsi256_si128(sum),
                                     _mm256_extracti128_si256(sum, 1));
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            xsum[b] = _mm_cvtsi128_si32(s);
        }

        __m256i p16a = _mm256_packs_epi32(i0, i1);
        __m256i p16b = _mm256_packs_epi32(i2, i3);
        __m256i p8 = _mm256_packs_epi16(p16a, p16b);
        p8 = _mm256_permutevar8x32_epi32(p8, perm);
        _mm256_storeu_si256((__m256i *)(qx + b * 32), p8);
    }
}

// ---------------------------------------------------------------------------
// Row kernels. `rows` is the row offset inside the matrix.
// ---------------------------------------------------------------------------
static inline void gemv_rows_exact(const block_q8_0 *w, const int8_t *qx,
                                   const float *xscale, int row0, int rows,
                                   int nblk, float *out) {
    int n = 0;
    for (; n + R <= rows; n += R) {
        const block_q8_0 *r0 = w + (size_t)(row0 + n + 0) * nblk;
        const block_q8_0 *r1 = w + (size_t)(row0 + n + 1) * nblk;
        const block_q8_0 *r2 = w + (size_t)(row0 + n + 2) * nblk;
        const block_q8_0 *r3 = w + (size_t)(row0 + n + 3) * nblk;
        const block_q8_0 *r4 = w + (size_t)(row0 + n + 4) * nblk;
        const block_q8_0 *r5 = w + (size_t)(row0 + n + 5) * nblk;
        const block_q8_0 *r6 = w + (size_t)(row0 + n + 6) * nblk;
        const block_q8_0 *r7 = w + (size_t)(row0 + n + 7) * nblk;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

        for (int b = 0; b < nblk; b++) {
            const __m256i x8 = _mm256_loadu_si256((const __m256i *)(qx + b * 32));
            const __m256i xlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x8));
            const __m256i xhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x8, 1));
            const __m256 xs = _mm256_set1_ps(xscale[b]);

#define EXACT_ROW(acc, rp)                                                      \
    do {                                                                        \
        const __m256i q8 = _mm256_loadu_si256((const __m256i *)((rp)[b].qs));   \
        const __m256i qlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q8));   \
        const __m256i qhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q8, 1)); \
        const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(qlo, xlo),         \
                                            _mm256_madd_epi16(qhi, xhi));       \
        const __m256 pf = _mm256_cvtepi32_ps(p);                                \
        const __m256 s = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32((rp)[b].d)), xs); \
        (acc) = _mm256_fmadd_ps(pf, s, (acc));                                  \
    } while (0)

            EXACT_ROW(acc0, r0);
            EXACT_ROW(acc1, r1);
            EXACT_ROW(acc2, r2);
            EXACT_ROW(acc3, r3);
            EXACT_ROW(acc4, r4);
            EXACT_ROW(acc5, r5);
            EXACT_ROW(acc6, r6);
            EXACT_ROW(acc7, r7);
#undef EXACT_ROW
        }
        out[row0 + n + 0] = hsum256_ps(acc0);
        out[row0 + n + 1] = hsum256_ps(acc1);
        out[row0 + n + 2] = hsum256_ps(acc2);
        out[row0 + n + 3] = hsum256_ps(acc3);
        out[row0 + n + 4] = hsum256_ps(acc4);
        out[row0 + n + 5] = hsum256_ps(acc5);
        out[row0 + n + 6] = hsum256_ps(acc6);
        out[row0 + n + 7] = hsum256_ps(acc7);
    }
    for (; n < rows; n++) {
        const block_q8_0 *rp = w + (size_t)(row0 + n) * nblk;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nblk; b++) {
            const __m256i x8 = _mm256_loadu_si256((const __m256i *)(qx + b * 32));
            const __m256i xlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x8));
            const __m256i xhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x8, 1));
            const __m256 xs = _mm256_set1_ps(xscale[b]);
            const __m256i q8 = _mm256_loadu_si256((const __m256i *)(rp[b].qs));
            const __m256i qlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q8));
            const __m256i qhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q8, 1));
            const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(qlo, xlo),
                                                _mm256_madd_epi16(qhi, xhi));
            const __m256 pf = _mm256_cvtepi32_ps(p);
            const __m256 s = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(rp[b].d)), xs);
            acc = _mm256_fmadd_ps(pf, s, acc);
        }
        out[row0 + n] = hsum256_ps(acc);
    }
}

// 8-bit x via psignb+vpmaddubsw (no VNNI needed), exact int8 arithmetic:
//   ax = |x|, sy = y * sign(x)  ->  maddubs(ax, sy) == x*y pairwise.
static inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return _mm256_cvtepi32_ps(p32);
}

// Q4_0 block dot: unsigned nibbles (0..15) x signed int8. maddubs gives
// sum(nibble*x); the stored value is (nibble-8), so subtract 8*sum(x).
// xlo/xhi are the two 16-byte halves of the int8 activation block; xsum8 is
// precomputed as 8*sum(x). Result is in the low 4 float lanes.
static inline __m256 u4_i8_dot_ps(const uint8_t *qs, const __m128i xlo,
                                  const __m128i xhi, int xsum8) {
    const __m128i q4 = _mm_loadu_si128((const __m128i *)qs);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(q4, m4);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(q4, 4), m4);
    const __m128i p16 = _mm_add_epi16(_mm_maddubs_epi16(lo, xlo),
                                      _mm_maddubs_epi16(hi, xhi));
    __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    // The -8*sum(x) correction is for the whole block, so apply it to lane 0
    // only (not to every lane).
    p32 = _mm_sub_epi32(p32, _mm_setr_epi32(xsum8, 0, 0, 0));
    return _mm256_cvtepi32_ps(_mm256_inserti128_si256(_mm256_setzero_si256(), p32, 0));
}

static inline void gemv_rows_fast(const block_q8_0 *w, const int8_t *qx,
                                  const float *xscale, int row0, int rows,
                                  int nblk, float *out) {
    int n = 0;
    for (; n + R <= rows; n += R) {
        const block_q8_0 *r0 = w + (size_t)(row0 + n + 0) * nblk;
        const block_q8_0 *r1 = w + (size_t)(row0 + n + 1) * nblk;
        const block_q8_0 *r2 = w + (size_t)(row0 + n + 2) * nblk;
        const block_q8_0 *r3 = w + (size_t)(row0 + n + 3) * nblk;
        const block_q8_0 *r4 = w + (size_t)(row0 + n + 4) * nblk;
        const block_q8_0 *r5 = w + (size_t)(row0 + n + 5) * nblk;
        const block_q8_0 *r6 = w + (size_t)(row0 + n + 6) * nblk;
        const block_q8_0 *r7 = w + (size_t)(row0 + n + 7) * nblk;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

        for (int b = 0; b < nblk; b++) {
            const __m256i x8 = _mm256_loadu_si256((const __m256i *)(qx + b * 32));
            const __m256 xs = _mm256_set1_ps(xscale[b]);
#if Q8_PREFETCH_DIST > 0
#define Q8_PD Q8_PREFETCH_DIST
#elif Q8_PREFETCH
#define Q8_PD 2
#else
#define Q8_PD 0
#endif
#if Q8_PD > 0
            if (b + Q8_PD < nblk) {
                _mm_prefetch((const char *)(r0[b + Q8_PD].qs), _MM_HINT_T0);
                _mm_prefetch((const char *)(r1[b + Q8_PD].qs), _MM_HINT_T0);
                _mm_prefetch((const char *)(r2[b + Q8_PD].qs), _MM_HINT_T0);
                _mm_prefetch((const char *)(r3[b + Q8_PD].qs), _MM_HINT_T0);
                _mm_prefetch((const char *)(r4[b + Q8_PD].qs), _MM_HINT_T0);
                _mm_prefetch((const char *)(r5[b + Q8_PD].qs), _MM_HINT_T0);
                _mm_prefetch((const char *)(r6[b + Q8_PD].qs), _MM_HINT_T0);
                _mm_prefetch((const char *)(r7[b + Q8_PD].qs), _MM_HINT_T0);
            }
#endif

#define FAST_ROW(acc, rp)                                                       \
    do {                                                                        \
        const __m256i q8 = _mm256_loadu_si256((const __m256i *)((rp)[b].qs));   \
        const __m256 pf = mul_sum_i8_pairs_float(x8, q8);                       \
        const __m256 s = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32((rp)[b].d)), xs); \
        (acc) = _mm256_fmadd_ps(pf, s, (acc));                                  \
    } while (0)

            FAST_ROW(acc0, r0);
            FAST_ROW(acc1, r1);
            FAST_ROW(acc2, r2);
            FAST_ROW(acc3, r3);
            FAST_ROW(acc4, r4);
            FAST_ROW(acc5, r5);
            FAST_ROW(acc6, r6);
            FAST_ROW(acc7, r7);
#undef FAST_ROW
        }
        out[row0 + n + 0] = hsum256_ps(acc0);
        out[row0 + n + 1] = hsum256_ps(acc1);
        out[row0 + n + 2] = hsum256_ps(acc2);
        out[row0 + n + 3] = hsum256_ps(acc3);
        out[row0 + n + 4] = hsum256_ps(acc4);
        out[row0 + n + 5] = hsum256_ps(acc5);
        out[row0 + n + 6] = hsum256_ps(acc6);
        out[row0 + n + 7] = hsum256_ps(acc7);
    }
    for (; n < rows; n++) {
        const block_q8_0 *rp = w + (size_t)(row0 + n) * nblk;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nblk; b++) {
            const __m256i x8 = _mm256_loadu_si256((const __m256i *)(qx + b * 32));
            const __m256i q8 = _mm256_loadu_si256((const __m256i *)(rp[b].qs));
            const __m256 pf = mul_sum_i8_pairs_float(x8, q8);
            const __m256 s = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(rp[b].d)),
                                           _mm256_set1_ps(xscale[b]));
            acc = _mm256_fmadd_ps(pf, s, acc);
        }
        out[row0 + n] = hsum256_ps(acc);
    }
}

// Q4_0 single-token row kernel (8-row blocked like the Q8 path).
static inline void gemv_rows_q4(const block_q4_0 *w, const int8_t *qx,
                                const float *xscale, const int *xsum,
                                int row0, int rows, int nblk, float *out) {
    int n = 0;
    for (; n + R <= rows; n += R) {
        const block_q4_0 *r0 = w + (size_t)(row0 + n + 0) * nblk;
        const block_q4_0 *r1 = w + (size_t)(row0 + n + 1) * nblk;
        const block_q4_0 *r2 = w + (size_t)(row0 + n + 2) * nblk;
        const block_q4_0 *r3 = w + (size_t)(row0 + n + 3) * nblk;
        const block_q4_0 *r4 = w + (size_t)(row0 + n + 4) * nblk;
        const block_q4_0 *r5 = w + (size_t)(row0 + n + 5) * nblk;
        const block_q4_0 *r6 = w + (size_t)(row0 + n + 6) * nblk;
        const block_q4_0 *r7 = w + (size_t)(row0 + n + 7) * nblk;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

        for (int b = 0; b < nblk; b++) {
            const __m128i xlo = _mm_loadu_si128((const __m128i *)(qx + b * 32));
            const __m128i xhi = _mm_loadu_si128((const __m128i *)(qx + b * 32 + 16));
            const int xs8 = 8 * xsum[b];
            const __m256 xs = _mm256_set1_ps(xscale[b]);

#define Q4_ROW(acc, rp)                                                          \
    do {                                                                         \
        const __m256 pf = u4_i8_dot_ps((rp)[b].qs, xlo, xhi, xs8);               \
        const __m256 s = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32((rp)[b].d)), xs); \
        (acc) = _mm256_fmadd_ps(pf, s, (acc));                                   \
    } while (0)

            Q4_ROW(acc0, r0);
            Q4_ROW(acc1, r1);
            Q4_ROW(acc2, r2);
            Q4_ROW(acc3, r3);
            Q4_ROW(acc4, r4);
            Q4_ROW(acc5, r5);
            Q4_ROW(acc6, r6);
            Q4_ROW(acc7, r7);
#undef Q4_ROW
        }
        out[row0 + n + 0] = hsum256_ps(acc0);
        out[row0 + n + 1] = hsum256_ps(acc1);
        out[row0 + n + 2] = hsum256_ps(acc2);
        out[row0 + n + 3] = hsum256_ps(acc3);
        out[row0 + n + 4] = hsum256_ps(acc4);
        out[row0 + n + 5] = hsum256_ps(acc5);
        out[row0 + n + 6] = hsum256_ps(acc6);
        out[row0 + n + 7] = hsum256_ps(acc7);
    }
    for (; n < rows; n++) {
        const block_q4_0 *rp = w + (size_t)(row0 + n) * nblk;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nblk; b++) {
            const __m128i xlo = _mm_loadu_si128((const __m128i *)(qx + b * 32));
            const __m128i xhi = _mm_loadu_si128((const __m128i *)(qx + b * 32 + 16));
            const __m256 pf = u4_i8_dot_ps(rp[b].qs, xlo, xhi, 8 * xsum[b]);
            const __m256 s = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(rp[b].d)),
                                           _mm256_set1_ps(xscale[b]));
            acc = _mm256_fmadd_ps(pf, s, acc);
        }
        out[row0 + n] = hsum256_ps(acc);
    }
}
// ---------------------------------------------------------------------------
// Batched GEMV ("GEMM" with a tiny batch): read each weight block ONCE and dot
// it against all B input rows. This is the speculative-decoding engine: B
// tokens cost one pass over the weights instead of B passes, which is exactly
// what the memory roofline makes valuable.
// ---------------------------------------------------------------------------
#define GEN_GEMM_FAST(NK)                                                       \
static inline void gemm_fast_##NK(const block_q8_0 *w, const int8_t *qxb,        \
                                  const float *xsb, int row0, int rows,          \
                                  int nblk, float *out, int ostride) {           \
    for (int n = 0; n < rows; n++) {                                             \
        const block_q8_0 *rp = w + (size_t)(row0 + n) * nblk;                    \
        __m256 acc[NK];                                                          \
        for (int k = 0; k < NK; k++) acc[k] = _mm256_setzero_ps();               \
        for (int b = 0; b < nblk; b++) {                                         \
            const __m256i q8 = _mm256_loadu_si256((const __m256i *)rp[b].qs);    \
            const float wd = f16_to_f32(rp[b].d);                                \
            for (int k = 0; k < NK; k++) {                                       \
                const __m256i x8 = _mm256_loadu_si256(                           \
                    (const __m256i *)(qxb + ((size_t)k * nblk + b) * 32));       \
                const __m256 pf = mul_sum_i8_pairs_float(x8, q8);                \
                acc[k] = _mm256_fmadd_ps(pf, _mm256_set1_ps(wd * xsb[k * nblk + b]), acc[k]); \
            }                                                                    \
        }                                                                        \
        for (int k = 0; k < NK; k++)                                             \
            out[(size_t)k * ostride + row0 + n] = hsum256_ps(acc[k]);            \
    }                                                                            \
}
GEN_GEMM_FAST(2)
GEN_GEMM_FAST(3)
GEN_GEMM_FAST(4)
GEN_GEMM_FAST(5)
GEN_GEMM_FAST(6)
GEN_GEMM_FAST(7)
GEN_GEMM_FAST(8)

static inline void gemm_rows_fast_dispatch(int B, const block_q8_0 *w,
                                           const int8_t *qxb, const float *xsb,
                                           int row0, int rows, int nblk,
                                           float *out, int ostride) {
    switch (B) {
        case 2: gemm_fast_2(w, qxb, xsb, row0, rows, nblk, out, ostride); break;
        case 3: gemm_fast_3(w, qxb, xsb, row0, rows, nblk, out, ostride); break;
        case 4: gemm_fast_4(w, qxb, xsb, row0, rows, nblk, out, ostride); break;
        case 5: gemm_fast_5(w, qxb, xsb, row0, rows, nblk, out, ostride); break;
        case 6: gemm_fast_6(w, qxb, xsb, row0, rows, nblk, out, ostride); break;
        case 7: gemm_fast_7(w, qxb, xsb, row0, rows, nblk, out, ostride); break;
        case 8: gemm_fast_8(w, qxb, xsb, row0, rows, nblk, out, ostride); break;
        default:  // B > 8: fall back to B independent single-row passes
            for (int k = 0; k < B; k++)
                gemv_rows_fast(w, qxb + (size_t)k * nblk * 32, xsb + (size_t)k * nblk,
                               row0, rows, nblk, out + (size_t)k * ostride);
    }
}

// Batched Q4_0: each weight block is loaded once and dotted against all B rows.
#define GEN_GEMM_Q4(NK)                                                         \
static inline void gemm_q4_##NK(const block_q4_0 *w, const int8_t *qxb,          \
                                const float *xsb, const int *xsbs, int row0,     \
                                int rows, int nblk, float *out, int ostride) {   \
    for (int n = 0; n < rows; n++) {                                             \
        const block_q4_0 *rp = w + (size_t)(row0 + n) * nblk;                    \
        __m256 acc[NK];                                                          \
        for (int k = 0; k < NK; k++) acc[k] = _mm256_setzero_ps();               \
        for (int b = 0; b < nblk; b++) {                                         \
            const float wd = f16_to_f32(rp[b].d);                                \
            for (int k = 0; k < NK; k++) {                                       \
                const int8_t *xk = qxb + ((size_t)k * nblk + b) * 32;            \
                const __m128i xlo = _mm_loadu_si128((const __m128i *)xk);        \
                const __m128i xhi = _mm_loadu_si128((const __m128i *)(xk + 16)); \
                const __m256 pf = u4_i8_dot_ps(rp[b].qs, xlo, xhi,               \
                                               8 * xsbs[k * nblk + b]);           \
                acc[k] = _mm256_fmadd_ps(                                        \
                    pf, _mm256_set1_ps(wd * xsb[k * nblk + b]), acc[k]);          \
            }                                                                    \
        }                                                                        \
        for (int k = 0; k < NK; k++)                                             \
            out[(size_t)k * ostride + row0 + n] = hsum256_ps(acc[k]);            \
    }                                                                            \
}
GEN_GEMM_Q4(2)
GEN_GEMM_Q4(3)
GEN_GEMM_Q4(4)
GEN_GEMM_Q4(5)
GEN_GEMM_Q4(6)
GEN_GEMM_Q4(7)
GEN_GEMM_Q4(8)

static inline void gemm_q4_dispatch(int B, const block_q4_0 *w,
                                    const int8_t *qxb, const float *xsb,
                                    const int *xsbs, int row0, int rows,
                                    int nblk, float *out, int ostride) {
    switch (B) {
        case 2: gemm_q4_2(w, qxb, xsb, xsbs, row0, rows, nblk, out, ostride); break;
        case 3: gemm_q4_3(w, qxb, xsb, xsbs, row0, rows, nblk, out, ostride); break;
        case 4: gemm_q4_4(w, qxb, xsb, xsbs, row0, rows, nblk, out, ostride); break;
        case 5: gemm_q4_5(w, qxb, xsb, xsbs, row0, rows, nblk, out, ostride); break;
        case 6: gemm_q4_6(w, qxb, xsb, xsbs, row0, rows, nblk, out, ostride); break;
        case 7: gemm_q4_7(w, qxb, xsb, xsbs, row0, rows, nblk, out, ostride); break;
        case 8: gemm_q4_8(w, qxb, xsb, xsbs, row0, rows, nblk, out, ostride); break;
        default:
            for (int k = 0; k < B; k++)
                gemv_rows_q4(w, qxb + (size_t)k * nblk * 32, xsb + (size_t)k * nblk,
                             xsbs + (size_t)k * nblk, row0, rows, nblk,
                             out + (size_t)k * ostride);
    }
}

// ---------------------------------------------------------------------------
// Thread pool
// ---------------------------------------------------------------------------
typedef struct {
    const block_q8_0 *w[MAX_TENSORS];
    float *out[MAX_TENSORS];
    int rows[MAX_TENSORS];
    int prefix[MAX_TENSORS + 1];
    int nt;
    int nblk;
    int total;
    const int8_t *qx;
    const float *xscale;
    const int *xsum;
    int fast;
    int B;                 // >1: batched path
    const int8_t *qxb;
    const float *xsb;
    const int *xsbs;       // per-(row, block) sums of x (Q4 only)
    int wtype;             // 0 = Q8_0, 1 = Q4_0
} job_t;

static job_t g_job;
static pthread_t g_threads[MAX_THREADS];
static int g_nworkers = 0;          // spawned workers (excluding caller)
static int g_nthreads = 0;          // total incl. caller
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;
static unsigned long g_gen = 0;
static int g_done = 0;
static int g_stop = 0;
static __thread int g_worker_id = -1;

// Shared scratch for quantized x (owned by the calling thread).
static int8_t *g_qx = NULL;
static float *g_xscale = NULL;
static int *g_xsum = NULL;
static size_t g_scratch_k = 0;

// Scratch for the batched path: B quantized input rows.
static int8_t *g_qxb = NULL;
static float *g_xsb = NULL;
static int *g_xsbs = NULL;
static size_t g_scratch_bk = 0;   // Kdim capacity
static size_t g_scratch_bb = 0;   // B capacity

static void run_range(int lo, int hi) {
    const job_t *j = &g_job;
    for (int t = 0; t < j->nt; t++) {
        int p = j->prefix[t];
        int a = lo > p ? lo : p;
        int e = p + j->rows[t];
        int b = hi < e ? hi : e;
        if (a >= b) continue;
        if (j->wtype == 1) {
            const block_q4_0 *wq4 = (const block_q4_0 *)j->w[t];
            if (j->B > 1) {
                gemm_q4_dispatch(j->B, wq4, j->qxb, j->xsb, j->xsbs,
                                 a - p, b - a, j->nblk, j->out[t], j->rows[t]);
            } else {
                gemv_rows_q4(wq4, j->qx, j->xscale, j->xsum,
                             a - p, b - a, j->nblk, j->out[t]);
            }
        } else if (j->B > 1) {
            if (j->fast) {
                gemm_rows_fast_dispatch(j->B, j->w[t], j->qxb, j->xsb,
                                        a - p, b - a, j->nblk, j->out[t], j->rows[t]);
            } else {
                for (int k = 0; k < j->B; k++)
                    gemv_rows_exact(j->w[t], j->qxb + (size_t)k * j->nblk * 32,
                                    j->xsb + (size_t)k * j->nblk, a - p, b - a,
                                    j->nblk, j->out[t] + (size_t)k * j->rows[t]);
            }
        } else if (j->fast) {
            gemv_rows_fast(j->w[t], j->qx, j->xscale,
                           a - p, b - a, j->nblk, j->out[t]);
        } else {
            gemv_rows_exact(j->w[t], j->qx, j->xscale,
                            a - p, b - a, j->nblk, j->out[t]);
        }
    }
}

static inline int chunk_size(int total, int workers) {
    int c = (total + workers) / (workers + 1);
    c = (c + R - 1) / R * R;
    return c < R ? R : c;
}

static void *worker_main(void *arg) {
    int id = (int)(intptr_t)arg;
    unsigned long seen = 0;
    for (;;) {
        // Fast path: spin briefly for the next job (decode runs back-to-back).
        int idle = 0;
        while (__atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) == seen) {
            if (__atomic_load_n(&g_stop, __ATOMIC_RELAXED)) return NULL;
            _mm_pause();
            if (++idle > 200000) break;
        }
        if (__atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) == seen) {
            // Slow path: block until the next job.
            pthread_mutex_lock(&g_mu);
            while (!g_stop && g_gen == seen) pthread_cond_wait(&g_cv_work, &g_mu);
            if (g_stop) { pthread_mutex_unlock(&g_mu); return NULL; }
            pthread_mutex_unlock(&g_mu);
        }
        seen = __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE);

        int chunk = chunk_size(g_job.total, g_nworkers);
        int lo = id * chunk;
        int hi = lo + chunk;
        if (hi > g_job.total) hi = g_job.total;
        if (lo < hi) run_range(lo, hi);

        int d = __atomic_add_fetch(&g_done, 1, __ATOMIC_ACQ_REL);
        if (d == g_nworkers) {
            pthread_mutex_lock(&g_mu);
            pthread_cond_signal(&g_cv_done);
            pthread_mutex_unlock(&g_mu);
        }
    }
}

static int default_threads(void) {
#if defined(__APPLE__)
    int n = 0;
    size_t sz = sizeof(n);
    if (sysctlbyname("hw.physicalcpu", &n, &sz, NULL, 0) == 0 && n > 0)
        return n;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return (int)n;
#endif
    return 1;
}

static void pool_shutdown(void) {
    if (g_nthreads == 0) return;
    pthread_mutex_lock(&g_mu);
    g_stop = 1;
    pthread_cond_broadcast(&g_cv_work);
    pthread_mutex_unlock(&g_mu);
    for (int i = 0; i < g_nworkers; i++) pthread_join(g_threads[i], NULL);
    pthread_mutex_lock(&g_mu);
    g_stop = 0;
    g_nthreads = 0;
    g_nworkers = 0;
    g_gen = 0;
    g_done = 0;
    pthread_mutex_unlock(&g_mu);
}

void q8_set_threads(int n) {
    if (n <= 0) n = default_threads();
    if (n > MAX_THREADS) n = MAX_THREADS;
    pool_shutdown();
    if (n == 1) { g_nthreads = 1; g_nworkers = 0; return; }
    g_nthreads = n;
    g_nworkers = n - 1;
    for (int i = 0; i < g_nworkers; i++) {
        if (pthread_create(&g_threads[i], NULL, worker_main,
                           (void *)(intptr_t)(i + 1)) != 0) {
            g_nworkers = i;
            g_nthreads = i + 1;
            break;
        }
    }
}

int q8_threads(void) {
    if (g_nthreads == 0) q8_set_threads(0);
    return g_nthreads;
}

static void ensure_scratch(int K) {
    if ((size_t)K > g_scratch_k) {
        free(g_qx); free(g_xscale); free(g_xsum);
        size_t nblk = (size_t)K / 32 + 1;
        void *p = NULL;
        if (posix_memalign(&p, 64, (size_t)K + 64) != 0) abort();
        g_qx = (int8_t *)p;
        if (posix_memalign(&p, 64, nblk * sizeof(float)) != 0) abort();
        g_xscale = (float *)p;
        if (posix_memalign(&p, 64, nblk * sizeof(int)) != 0) abort();
        g_xsum = (int *)p;
        g_scratch_k = (size_t)K;
    }
}

static void ensure_scratch_batch(int Kdim, int B) {
    size_t need = (size_t)B * (size_t)Kdim;
    size_t nblk = (size_t)B * ((size_t)Kdim / 32 + 1);
    if (need > g_scratch_bk || (size_t)B > g_scratch_bb) {
        free(g_qxb); free(g_xsb); free(g_xsbs);
        void *p = NULL;
        if (posix_memalign(&p, 64, need + 64) != 0) abort();
        g_qxb = (int8_t *)p;
        if (posix_memalign(&p, 64, nblk * sizeof(float)) != 0) abort();
        g_xsb = (float *)p;
        if (posix_memalign(&p, 64, nblk * sizeof(int)) != 0) abort();
        g_xsbs = (int *)p;
        g_scratch_bk = need;
        g_scratch_bb = (size_t)B;
    }
}

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------
static void dispatch(const void *const *ws, const int *ns, int nt,
                     const float *x, int K, float *const *outs, int fast,
                     int wtype) {
    if (g_nthreads == 0) q8_set_threads(0);
    ensure_scratch(K);
    quantize_x(x, g_qx, g_xscale, wtype ? g_xsum : NULL, K, 127);

    job_t *j = &g_job;
    j->nt = nt;
    j->nblk = K / 32;
    j->qx = g_qx;
    j->xscale = g_xscale;
    j->xsum = g_xsum;
    j->fast = fast;
    j->B = 1;
    j->wtype = wtype;
    j->xsbs = NULL;
    int total = 0;
    for (int t = 0; t < nt; t++) {
        j->w[t] = (const block_q8_0 *)ws[t];
        j->out[t] = outs[t];
        j->rows[t] = ns[t];
        j->prefix[t] = total;
        total += ns[t];
    }
    j->prefix[nt] = total;
    j->total = total;

    if (g_nworkers == 0 || total < 256) {
        run_range(0, total);
        return;
    }

    __atomic_store_n(&g_done, 0, __ATOMIC_RELEASE);
    pthread_mutex_lock(&g_mu);
    __atomic_add_fetch(&g_gen, 1, __ATOMIC_ACQ_REL);
    pthread_cond_broadcast(&g_cv_work);
    pthread_mutex_unlock(&g_mu);

    // Caller owns chunk 0; worker i owns chunk i (i >= 1).
    int chunk = chunk_size(total, g_nworkers);
    int hi = chunk < total ? chunk : total;
    run_range(0, hi);

    // Spin briefly for the common (decode) case, then block. Never proceed
    // with partial results just because a worker got descheduled.
    int spins = 0;
    while (__atomic_load_n(&g_done, __ATOMIC_ACQUIRE) < g_nworkers) {
        if (++spins < 100000) { _mm_pause(); continue; }
        pthread_mutex_lock(&g_mu);
        while (g_done < g_nworkers) pthread_cond_wait(&g_cv_done, &g_mu);
        pthread_mutex_unlock(&g_mu);
    }
}

// Batched dispatcher: B input rows share one pass over each weight matrix.
// outs[t] is a B x ns[t] buffer (row-major per input token).
static void dispatch_batch(const void *const *ws, const int *ns, int nt,
                           const float *xb, int Kdim, int B,
                           float *const *outs, int fast, int wtype) {
    if (g_nthreads == 0) q8_set_threads(0);
    ensure_scratch_batch(Kdim, B);
    const int nblk = Kdim / 32;
    for (int b = 0; b < B; b++)
        quantize_x(xb + (size_t)b * Kdim, g_qxb + (size_t)b * Kdim,
                   g_xsb + (size_t)b * nblk,
                   wtype ? g_xsbs + (size_t)b * nblk : NULL, Kdim, 127);

    job_t *j = &g_job;
    j->nt = nt;
    j->nblk = nblk;
    j->qx = NULL;
    j->xscale = NULL;
    j->xsum = NULL;
    j->fast = fast;
    j->B = B;
    j->wtype = wtype;
    j->qxb = g_qxb;
    j->xsb = g_xsb;
    j->xsbs = g_xsbs;
    int total = 0;
    for (int t = 0; t < nt; t++) {
        j->w[t] = (const block_q8_0 *)ws[t];
        j->out[t] = outs[t];
        j->rows[t] = ns[t];
        j->prefix[t] = total;
        total += ns[t];
    }
    j->prefix[nt] = total;
    j->total = total;

    if (g_nworkers == 0 || total < 256) {
        run_range(0, total);
        return;
    }

    __atomic_store_n(&g_done, 0, __ATOMIC_RELEASE);
    pthread_mutex_lock(&g_mu);
    __atomic_add_fetch(&g_gen, 1, __ATOMIC_ACQ_REL);
    pthread_cond_broadcast(&g_cv_work);
    pthread_mutex_unlock(&g_mu);

    int chunk = chunk_size(total, g_nworkers);
    int hi = chunk < total ? chunk : total;
    run_range(0, hi);

    int spins = 0;
    while (__atomic_load_n(&g_done, __ATOMIC_ACQUIRE) < g_nworkers) {
        if (++spins < 100000) { _mm_pause(); continue; }
        pthread_mutex_lock(&g_mu);
        while (g_done < g_nworkers) pthread_cond_wait(&g_cv_done, &g_mu);
        pthread_mutex_unlock(&g_mu);
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
void q8_gemv_exact(const void *w, const float *x, int N, int K, float *out) {
    const void *ws[1] = {w};
    float *outs[1] = {out};
    dispatch(ws, &N, 1, x, K, outs, 0, 0);
}

void q8_gemv_fast(const void *w, const float *x, int N, int K, float *out) {
    const void *ws[1] = {w};
    float *outs[1] = {out};
    dispatch(ws, &N, 1, x, K, outs, 1, 0);
}

void q8_gemv_batch(const void *const *ws, const int *ns, int nt,
                   const float *x, int K, float *const *outs, int fast) {
    dispatch(ws, ns, nt, x, K, outs, fast, 0);
}

// Q4_0 variants (same interface; weights are block_q4_0 instead of block_q8_0).
void q8_gemv_fast_q4(const void *w, const float *x, int N, int K, float *out) {
    const void *ws[1] = {w};
    float *outs[1] = {out};
    dispatch(ws, &N, 1, x, K, outs, 1, 1);
}

void q8_gemv_batch_q4(const void *const *ws, const int *ns, int nt,
                      const float *x, int K, float *const *outs, int fast) {
    dispatch(ws, ns, nt, x, K, outs, fast, 1);
}

// ===========================================================================
// Full single-token decode forward (T=1): everything in C.
// Removes Python/numpy glue from the hot path.
// ===========================================================================
#define Q8_MAX_LAYERS 64

typedef struct {
    const float *attn_norm, *ffn_norm;
    const void *wq, *wk, *wv, *wo, *wg, *wu, *wd;
    const float *bq, *bk, *bv, *bo, *bg, *bu, *bd;
    int nq, nk, nv, nff;
} q8_layer;

typedef struct {
    int n_embd, n_heads, n_kv, head_dim, n_rot, n_vocab, n_layers, n_ff;
    int group, kv_dim, cap, len;
    int wtype;                  // 0 = Q8_0 weights, 1 = Q4_0 weights
    float eps, freq_base;
    const void *tok_emb;
    const void *out_w;          // LM head (== tok_emb when tied)
    const float *out_norm;
    q8_layer L[Q8_MAX_LAYERS];
    float *kcache, *vcache;      // [n_layers][cap][kv_dim]
    float *h, *hh, *q, *k, *v, *attn, *proj;
    float *gate, *up, *act, *logits;
    float *rope_cos, *rope_sin;
    int rope_cap;
    // Batched (speculative verification) buffers: [bmax][dim].
    int bmax;
    float *hb, *hhb, *qb, *kb, *vb, *attnb, *projb;
    float *gateb, *upb, *actb, *logitsb;
} q8_ctx;

static float *xmalloc_f32(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (n + 15) / 16 * 16 * sizeof(float)) != 0) abort();
    memset(p, 0, (n + 15) / 16 * 16 * sizeof(float));
    return (float *)p;
}

q8_ctx *q8_ctx_create(int n_embd, int n_heads, int n_kv, int n_rot, int n_vocab,
                      int n_layers, int n_ff, float eps, float freq_base, int cap) {
    if (n_layers > Q8_MAX_LAYERS) return NULL;
    q8_ctx *c = (q8_ctx *)calloc(1, sizeof(q8_ctx));
    if (!c) return NULL;
    c->n_embd = n_embd;
    c->n_heads = n_heads;
    c->n_kv = n_kv;
    c->n_rot = n_rot;
    c->n_vocab = n_vocab;
    c->n_layers = n_layers;
    c->n_ff = n_ff;
    c->eps = eps;
    c->freq_base = freq_base;
    c->head_dim = n_embd / n_heads;
    c->group = n_kv > 0 ? n_heads / n_kv : 1;
    c->kv_dim = n_kv * c->head_dim;
    c->cap = cap > 0 ? cap : 2048;
    c->len = 0;
    size_t kvn = (size_t)n_layers * c->cap * c->kv_dim;
    c->kcache = xmalloc_f32(kvn);
    c->vcache = xmalloc_f32(kvn);
    c->h = xmalloc_f32(n_embd);
    c->hh = xmalloc_f32(n_embd);
    c->q = xmalloc_f32(n_embd);
    c->k = xmalloc_f32(c->kv_dim);
    c->v = xmalloc_f32(c->kv_dim);
    c->attn = xmalloc_f32(n_embd);
    c->proj = xmalloc_f32(n_embd);
    int nff = n_ff > 0 ? n_ff : n_embd;
    c->gate = xmalloc_f32(nff);
    c->up = xmalloc_f32(nff);
    c->act = xmalloc_f32(nff);
    c->logits = xmalloc_f32(n_vocab);
    // Batched buffers (speculative verification).
    c->bmax = 16;
    c->hb = xmalloc_f32((size_t)c->bmax * n_embd);
    c->hhb = xmalloc_f32((size_t)c->bmax * n_embd);
    c->qb = xmalloc_f32((size_t)c->bmax * n_embd);
    c->kb = xmalloc_f32((size_t)c->bmax * c->kv_dim);
    c->vb = xmalloc_f32((size_t)c->bmax * c->kv_dim);
    c->attnb = xmalloc_f32((size_t)c->bmax * n_embd);
    c->projb = xmalloc_f32((size_t)c->bmax * n_embd);
    c->gateb = xmalloc_f32((size_t)c->bmax * nff);
    c->upb = xmalloc_f32((size_t)c->bmax * nff);
    c->actb = xmalloc_f32((size_t)c->bmax * nff);
    c->logitsb = xmalloc_f32((size_t)c->bmax * n_vocab);
    return c;
}

void q8_ctx_free(q8_ctx *c) {
    if (!c) return;
    free(c->kcache); free(c->vcache);
    free(c->h); free(c->hh); free(c->q); free(c->k); free(c->v);
    free(c->attn); free(c->proj); free(c->gate); free(c->up); free(c->act);
    free(c->logits); free(c->rope_cos); free(c->rope_sin);
    free(c->hb); free(c->hhb); free(c->qb); free(c->kb); free(c->vb);
    free(c->attnb); free(c->projb); free(c->gateb); free(c->upb);
    free(c->actb); free(c->logitsb);
    free(c);
}

void q8_ctx_set_layer(q8_ctx *c, int i,
                      const void *wq, const void *wk, const void *wv, const void *wo,
                      const void *wg, const void *wu, const void *wd,
                      const float *bq, const float *bk, const float *bv, const float *bo,
                      const float *bg, const float *bu, const float *bd,
                      int nq, int nk, int nv, int nff,
                      const float *attn_norm, const float *ffn_norm) {
    if (!c || i < 0 || i >= c->n_layers) return;
    q8_layer *L = &c->L[i];
    L->wq = wq; L->wk = wk; L->wv = wv; L->wo = wo;
    L->wg = wg; L->wu = wu; L->wd = wd;
    L->bq = bq; L->bk = bk; L->bv = bv; L->bo = bo;
    L->bg = bg; L->bu = bu; L->bd = bd;
    L->nq = nq; L->nk = nk; L->nv = nv; L->nff = nff;
    L->attn_norm = attn_norm;
    L->ffn_norm = ffn_norm;
}

void q8_ctx_set_embed(q8_ctx *c, const void *tok_emb, const void *out_w,
                      const float *out_norm) {
    if (!c) return;
    c->tok_emb = tok_emb;
    c->out_w = out_w ? out_w : tok_emb;
    c->out_norm = out_norm;
}

// 0 = Q8_0 weights, 1 = Q4_0 weights (must match every matrix in the model).
void q8_ctx_set_wtype(q8_ctx *c, int wtype) {
    if (c) c->wtype = wtype ? 1 : 0;
}

void q8_ctx_reset(q8_ctx *c) {
    if (c) c->len = 0;
}

int q8_ctx_len(const q8_ctx *c) { return c ? c->len : 0; }
float *q8_ctx_logits(q8_ctx *c) { return c ? c->logits : NULL; }
float *q8_ctx_hidden(q8_ctx *c) { return c ? c->hh : NULL; }  // post-final-norm
float *q8_ctx_resid(q8_ctx *c) { return c ? c->h : NULL; }    // pre-final-norm

// -- small AVX2 helpers -----------------------------------------------------
static void rms_norm_f32(const float *x, const float *w, float *out, int n, float eps) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float ss = hsum256_ps(acc);
    for (; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 rv = _mm256_set1_ps(r);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(v, rv), wv));
    }
    for (; i < n; i++) out[i] = x[i] * r * w[i];
}

static void ensure_rope(q8_ctx *c, int need) {
    if (c->rope_cap >= need) return;
    int size = need < 256 ? 256 : need;
    free(c->rope_cos); free(c->rope_sin);
    c->rope_cos = xmalloc_f32((size_t)size * (c->n_rot / 2));
    c->rope_sin = xmalloc_f32((size_t)size * (c->n_rot / 2));
    int half = c->n_rot / 2;
    for (int p = 0; p < size; p++) {
        for (int j = 0; j < half; j++) {
            double ang = (double)p * pow((double)c->freq_base, -2.0 * (double)j / (double)c->n_rot);
            c->rope_cos[(size_t)p * half + j] = (float)cos(ang);
            c->rope_sin[(size_t)p * half + j] = (float)sin(ang);
        }
    }
    c->rope_cap = size;
}

static void rope_apply(q8_ctx *c, float *x, int nheads, int pos) {
    if (c->n_rot <= 0 || c->n_rot != c->head_dim) return;
    ensure_rope(c, pos + 1);
    int half = c->n_rot / 2;
    const float *cs = c->rope_cos + (size_t)pos * half;
    const float *sn = c->rope_sin + (size_t)pos * half;
    for (int h = 0; h < nheads; h++) {
        float *xh = x + (size_t)h * c->head_dim;
        for (int j = 0; j < half; j++) {
            float e = xh[2 * j], o = xh[2 * j + 1];
            xh[2 * j] = e * cs[j] - o * sn[j];
            xh[2 * j + 1] = e * sn[j] + o * cs[j];
        }
    }
}

static inline float dot_f32(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    float s = hsum256_ps(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

// Causal attention for one query row at `pos`, writing `out` (n_embd).
static void attention_row(q8_ctx *c, int layer, int pos, const float *q, float *out) {
    const int hd = c->head_dim, nh = c->n_heads, g = c->group;
    const int L = pos + 1;
    const float *kc = c->kcache + (size_t)layer * c->cap * c->kv_dim;
    const float *vc = c->vcache + (size_t)layer * c->cap * c->kv_dim;
    const float scale = 1.0f / sqrtf((float)hd);
    float *scores = (float *)alloca((size_t)L * sizeof(float));
    for (int h = 0; h < nh; h++) {
        int kv = h / g;
        const float *qh = q + (size_t)h * hd;
        const float *kbase = kc + (size_t)kv * hd;
        float mx = -INFINITY;
        for (int l = 0; l < L; l++) {
            float s = dot_f32(kbase + (size_t)l * c->kv_dim, qh, hd) * scale;
            scores[l] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int l = 0; l < L; l++) {
            float e = expf(scores[l] - mx);
            scores[l] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        float *oh = out + (size_t)h * hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        const float *vbase = vc + (size_t)kv * hd;
        for (int l = 0; l < L; l++) {
            float w = scores[l] * inv;
            const float *vl = vbase + (size_t)l * c->kv_dim;
            for (int j = 0; j < hd; j++) oh[j] += w * vl[j];
        }
    }
}

static void attention(q8_ctx *c, int layer, int pos) {
    attention_row(c, layer, pos, c->q, c->attn);
}

// Add bias (if any) to v[0..n).
static inline void add_bias(float *v, const float *b, int n) {
    if (!b) return;
    for (int i = 0; i < n; i++) v[i] += b[i];
}

// Dequantize one Q4_0 embedding row: value j = (low nibble - 8) * d,
// value 16+j = (high nibble - 8) * d.
static void dequant_row_q4(const block_q4_0 *row, float *out, int n_embd) {
    const int nblk = n_embd / 32;
    for (int b = 0; b < nblk; b++) {
        const float d = f16_to_f32(row[b].d);
        const uint8_t *qs = row[b].qs;
        float *o = out + b * 32;
        for (int j = 0; j < 16; j++) {
            o[j] = d * (float)((int)(qs[j] & 0x0F) - 8);
            o[16 + j] = d * (float)((int)(qs[j] >> 4) - 8);
        }
    }
}

int q8_forward(q8_ctx *c, int token, int pos) {
    if (!c || pos < 0 || pos >= c->cap) return -1;
    if (token < 0 || token >= c->n_vocab) return -1;
    if (g_nthreads == 0) q8_set_threads(0);

    const int n_embd = c->n_embd;
    const int kv_dim = c->kv_dim;

    // 1. Embedding row -> fp32, exact dequant.
    if (c->wtype == 1) {
        const block_q4_0 *row = (const block_q4_0 *)c->tok_emb
                                + (size_t)token * (n_embd / 32);
        dequant_row_q4(row, c->h, n_embd);
    } else {
        const block_q8_0 *row = (const block_q8_0 *)c->tok_emb + (size_t)token * (n_embd / 32);
        for (int b = 0; b < n_embd / 32; b++) {
            float d = f16_to_f32(row[b].d);
            for (int j = 0; j < 32; j++) c->h[b * 32 + j] = d * (float)row[b].qs[j];
        }
    }

    for (int li = 0; li < c->n_layers; li++) {
        const q8_layer *L = &c->L[li];
        float *kc = c->kcache + (size_t)li * c->cap * kv_dim;
        float *vc = c->vcache + (size_t)li * c->cap * kv_dim;

        // 2. attn norm + QKV (one fused dispatch)
        rms_norm_f32(c->h, L->attn_norm, c->hh, n_embd, c->eps);
        {
            const void *ws[3] = {L->wq, L->wk, L->wv};
            int ns[3] = {L->nq, L->nk, L->nv};
            float *outs[3] = {c->q, c->k, c->v};
            dispatch(ws, ns, 3, c->hh, n_embd, outs, 1, c->wtype);
        }
        add_bias(c->q, L->bq, L->nq);
        add_bias(c->k, L->bk, L->nk);
        add_bias(c->v, L->bv, L->nv);

        // 3. RoPE + KV append
        rope_apply(c, c->q, c->n_heads, pos);
        rope_apply(c, c->k, c->n_kv, pos);
        memcpy(kc + (size_t)pos * kv_dim, c->k, (size_t)kv_dim * sizeof(float));
        memcpy(vc + (size_t)pos * kv_dim, c->v, (size_t)kv_dim * sizeof(float));

        // 4. GQA attention
        attention(c, li, pos);

        // 5. output projection + residual
        {
            const void *ws[1] = {L->wo};
            int ns[1] = {L->nq};
            float *outs[1] = {c->proj};
            dispatch(ws, ns, 1, c->attn, n_embd, outs, 1, c->wtype);
        }
        add_bias(c->proj, L->bo, n_embd);
        for (int i = 0; i < n_embd; i++) c->h[i] += c->proj[i];

        // 6. ffn norm + gate/up (one fused dispatch)
        rms_norm_f32(c->h, L->ffn_norm, c->hh, n_embd, c->eps);
        {
            const void *ws[2] = {L->wg, L->wu};
            int ns[2] = {L->nff, L->nff};
            float *outs[2] = {c->gate, c->up};
            dispatch(ws, ns, 2, c->hh, n_embd, outs, 1, c->wtype);
        }
        add_bias(c->gate, L->bg, L->nff);
        add_bias(c->up, L->bu, L->nff);
        for (int i = 0; i < L->nff; i++) {
            float gv = c->gate[i];
            c->act[i] = (gv / (1.0f + expf(-gv))) * c->up[i];
        }

        // 7. down projection + residual
        {
            const void *ws[1] = {L->wd};
            int ns[1] = {n_embd};
            float *outs[1] = {c->proj};
            dispatch(ws, ns, 1, c->act, L->nff, outs, 1, c->wtype);
        }
        add_bias(c->proj, L->bd, n_embd);
        for (int i = 0; i < n_embd; i++) c->h[i] += c->proj[i];
    }

    // 8. final norm + logits
    rms_norm_f32(c->h, c->out_norm, c->hh, n_embd, c->eps);
    {
        const void *ws[1] = {c->out_w};
        int ns[1] = {c->n_vocab};
        float *outs[1] = {c->logits};
        dispatch(ws, ns, 1, c->hh, n_embd, outs, 1, c->wtype);
    }

    c->len = pos + 1;

    int best = 0;
    float bv = c->logits[0];
    for (int i = 1; i < c->n_vocab; i++) {
        if (c->logits[i] > bv) { bv = c->logits[i]; best = i; }
    }
    return best;
}

// ===========================================================================
// Batched decode forward: B new tokens at positions pos..pos+B-1, one pass
// over the weights. Produces logits for every position in c->logitsb
// ([B][n_vocab]). This is the speculative-decoding verifier.
// ===========================================================================
int q8_forward_batch(q8_ctx *c, const int *tokens, int pos, int B) {
    if (!c || B <= 0 || B > c->bmax || pos < 0 || pos + B > c->cap) return -1;
    for (int i = 0; i < B; i++)
        if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return -1;
    if (g_nthreads == 0) q8_set_threads(0);

    const int n_embd = c->n_embd;
    const int kv_dim = c->kv_dim;

    // 1. Embedding rows.
    for (int i = 0; i < B; i++) {
        float *h = c->hb + (size_t)i * n_embd;
        if (c->wtype == 1) {
            const block_q4_0 *row = (const block_q4_0 *)c->tok_emb
                                    + (size_t)tokens[i] * (n_embd / 32);
            dequant_row_q4(row, h, n_embd);
        } else {
            const block_q8_0 *row =
                (const block_q8_0 *)c->tok_emb + (size_t)tokens[i] * (n_embd / 32);
            for (int b = 0; b < n_embd / 32; b++) {
                float d = f16_to_f32(row[b].d);
                for (int j = 0; j < 32; j++) h[b * 32 + j] = d * (float)row[b].qs[j];
            }
        }
    }

    for (int li = 0; li < c->n_layers; li++) {
        const q8_layer *L = &c->L[li];
        float *kc = c->kcache + (size_t)li * c->cap * kv_dim;
        float *vc = c->vcache + (size_t)li * c->cap * kv_dim;

        // 2. attn norm (all rows) + fused QKV in one weight pass.
        for (int i = 0; i < B; i++)
            rms_norm_f32(c->hb + (size_t)i * n_embd, L->attn_norm,
                         c->hhb + (size_t)i * n_embd, n_embd, c->eps);
        {
            const void *ws[3] = {L->wq, L->wk, L->wv};
            int ns[3] = {L->nq, L->nk, L->nv};
            float *outs[3] = {c->qb, c->kb, c->vb};
            dispatch_batch(ws, ns, 3, c->hhb, n_embd, B, outs, 1, c->wtype);
        }

        // 3. bias + RoPE + KV append, per row.
        for (int i = 0; i < B; i++) {
            float *q = c->qb + (size_t)i * L->nq;
            float *k = c->kb + (size_t)i * L->nk;
            float *v = c->vb + (size_t)i * L->nv;
            add_bias(q, L->bq, L->nq);
            add_bias(k, L->bk, L->nk);
            add_bias(v, L->bv, L->nv);
            rope_apply(c, q, c->n_heads, pos + i);
            rope_apply(c, k, c->n_kv, pos + i);
            memcpy(kc + (size_t)(pos + i) * kv_dim, k, (size_t)kv_dim * sizeof(float));
            memcpy(vc + (size_t)(pos + i) * kv_dim, v, (size_t)kv_dim * sizeof(float));
        }

        // 4. causal GQA attention, one query row at a time.
        for (int i = 0; i < B; i++)
            attention_row(c, li, pos + i, c->qb + (size_t)i * L->nq,
                          c->attnb + (size_t)i * n_embd);

        // 5. output projection (one pass) + residual.
        {
            const void *ws[1] = {L->wo};
            int ns[1] = {L->nq};
            float *outs[1] = {c->projb};
            dispatch_batch(ws, ns, 1, c->attnb, n_embd, B, outs, 1, c->wtype);
        }
        for (int i = 0; i < B; i++) {
            float *proj = c->projb + (size_t)i * n_embd;
            float *h = c->hb + (size_t)i * n_embd;
            add_bias(proj, L->bo, n_embd);
            for (int j = 0; j < n_embd; j++) h[j] += proj[j];
        }

        // 6. ffn norm (all rows) + fused gate/up in one weight pass.
        for (int i = 0; i < B; i++)
            rms_norm_f32(c->hb + (size_t)i * n_embd, L->ffn_norm,
                         c->hhb + (size_t)i * n_embd, n_embd, c->eps);
        {
            const void *ws[2] = {L->wg, L->wu};
            int ns[2] = {L->nff, L->nff};
            float *outs[2] = {c->gateb, c->upb};
            dispatch_batch(ws, ns, 2, c->hhb, n_embd, B, outs, 1, c->wtype);
        }
        for (int i = 0; i < B; i++) {
            float *g = c->gateb + (size_t)i * L->nff;
            float *u = c->upb + (size_t)i * L->nff;
            float *a = c->actb + (size_t)i * L->nff;
            add_bias(g, L->bg, L->nff);
            add_bias(u, L->bu, L->nff);
            for (int j = 0; j < L->nff; j++) {
                float gv = g[j];
                a[j] = (gv / (1.0f + expf(-gv))) * u[j];
            }
        }

        // 7. down projection (one pass) + residual.
        {
            const void *ws[1] = {L->wd};
            int ns[1] = {n_embd};
            float *outs[1] = {c->projb};
            dispatch_batch(ws, ns, 1, c->actb, L->nff, B, outs, 1, c->wtype);
        }
        for (int i = 0; i < B; i++) {
            float *proj = c->projb + (size_t)i * n_embd;
            float *h = c->hb + (size_t)i * n_embd;
            add_bias(proj, L->bd, n_embd);
            for (int j = 0; j < n_embd; j++) h[j] += proj[j];
        }
    }

    // 8. final norm (all rows) + LM head (one weight pass) -> [B][n_vocab].
    for (int i = 0; i < B; i++)
        rms_norm_f32(c->hb + (size_t)i * n_embd, c->out_norm,
                     c->hhb + (size_t)i * n_embd, n_embd, c->eps);
    {
        const void *ws[1] = {c->out_w};
        int ns[1] = {c->n_vocab};
        float *outs[1] = {c->logitsb};
        dispatch_batch(ws, ns, 1, c->hhb, n_embd, B, outs, 1, c->wtype);
    }

    c->len = pos + B;
    return 0;
}

float *q8_ctx_logits_batch(q8_ctx *c, int i) {
    if (!c || i < 0 || i >= c->bmax) return NULL;
    return c->logitsb + (size_t)i * c->n_vocab;
}

void q8_ctx_set_len(q8_ctx *c, int len) {
    if (c && len >= 0 && len <= c->cap) c->len = len;
}
