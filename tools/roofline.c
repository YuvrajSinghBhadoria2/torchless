// DRAM read-bandwidth roofline for this machine.
//
// Decode is a streaming read of the model weights, so the achievable read
// bandwidth is the ceiling any GEMV engine can hit. This measures it directly:
// a 256 MB buffer (well past L3) summed with AVX2, 1..N threads, median of
// several runs. Compare an engine's effective GB/s (tok/s * bytes/token) to
// the value here to get its fraction of the roofline.
//
// build: clang -O3 -mavx2 -o /tmp/roofline roofline.c -lpthread
// run:   /tmp/roofline [MB]      -> prints "threads GB/s" lines

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <immintrin.h>

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static size_t g_n;
static char *g_buf;
static int g_nt;

static void *worker(void *arg) {
    long id = (long)arg;
    size_t per = g_n / g_nt;
    size_t lo = (size_t)id * per;
    size_t hi = (id == g_nt - 1) ? g_n : lo + per;
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = lo; i + 32 <= hi; i += 32)
        acc = _mm256_add_epi8(acc, _mm256_loadu_si256((const __m256i *)(g_buf + i)));
    volatile int s = _mm256_extract_epi32(acc, 0); (void)s;
    return NULL;
}

static double once(int nt) {
    g_nt = nt;
    pthread_t th[64];
    double t0 = now();
    for (long i = 1; i < nt; i++) pthread_create(&th[i], NULL, worker, (void *)i);
    worker((void *)0);
    for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
    return now() - t0;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    size_t mb = argc > 1 ? (size_t)atoi(argv[1]) : 256;
    g_n = mb << 20;
    g_buf = aligned_alloc(64, g_n);
    if (!g_buf) { fprintf(stderr, "alloc failed\n"); return 1; }
    memset(g_buf, 1, g_n);

    int threads[] = {1, 2, 4, 6, 8};
    for (int ti = 0; ti < 5; ti++) {
        int nt = threads[ti];
        double t[5];
        for (int r = 0; r < 5; r++) t[r] = once(nt);
        qsort(t, 5, sizeof(double), cmpd);
        printf("%d %.2f\n", nt, (double)g_n / 1e9 / t[2]);  // median GB/s
    }
    free(g_buf);
    return 0;
}
