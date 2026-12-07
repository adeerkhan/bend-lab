// The ceiling probe for a blocked SIMD matmul_nt: 8 output columns per vector, 4 rows per
// micro-kernel, k blocked, both operands packed, four rotating accumulators per cell so the
// per-cell order is the scalar reference's. mul+add only (no FMA), so the bits cannot move;
// max|diff| is checked against the scalar loop and printed.
//
//   gcc -O3 -mavx2 -ffp-contract=off -fno-tree-vectorize kernel.c -o kernel
//   taskset -c 3 ./kernel
//
// The scalar half is built with -fno-tree-vectorize so the compiler cannot quietly vectorise the
// baseline; the AVX2 half uses intrinsics and is unaffected by it.
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

#define KB 256
#define MB 4

static void pack_A(const float *A, float *Ap, int N, int K) {
    int nkb = K / KB, nib = N / MB;
    for (int ib = 0; ib < nib; ib++)
        for (int kb = 0; kb < nkb; kb++)
            for (int ii = 0; ii < MB; ii++)
                for (int kk = 0; kk < KB; kk++)
                    Ap[(((size_t)ib * nkb + kb) * MB + ii) * KB + kk] =
                        A[(size_t)(ib * MB + ii) * K + kb * KB + kk];
}

static void pack_B(const float *B, float *Bp, int N, int K) {
    int nkb = K / KB, njb = N / 8;
    for (int jb = 0; jb < njb; jb++)
        for (int kb = 0; kb < nkb; kb++)
            for (int kk = 0; kk < KB; kk++)
                for (int l = 0; l < 8; l++)
                    Bp[(((size_t)jb * nkb + kb) * KB + kk) * 8 + l] =
                        B[(size_t)(jb * 8 + l) * K + kb * KB + kk];
}

void mm_blocked(const float *Ap, const float *Bp, float *C, int N, int K) {
    int nkb = K / KB, nib = N / MB, njb = N / 8;
    for (int jb = 0; jb < njb; jb++) {
        const float *bj = Bp + (size_t)jb * K * 8;   // K x 8 for this j-block: 32 KB, L1-resident
        for (int ib = 0; ib < nib; ib++) {
            const float *ai = Ap + (size_t)ib * K * MB;  // K x 4 for this i-block: 16 KB
            __m256 c00 = _mm256_setzero_ps(), c01 = c00, c02 = c00, c03 = c00;
            __m256 c10 = c00, c11 = c00, c12 = c00, c13 = c00;
            __m256 c20 = c00, c21 = c00, c22 = c00, c23 = c00;
            __m256 c30 = c00, c31 = c00, c32 = c00, c33 = c00;
            for (int kb = 0; kb < nkb; kb++) {
                const float *b = bj + (size_t)kb * KB * 8;
                const float *a = ai + (size_t)kb * MB * KB;
                for (int kk = 0; kk + 4 <= KB; kk += 4) {
                    __m256 b0 = _mm256_loadu_ps(b + (size_t)(kk + 0) * 8);
                    __m256 b1 = _mm256_loadu_ps(b + (size_t)(kk + 1) * 8);
                    __m256 b2 = _mm256_loadu_ps(b + (size_t)(kk + 2) * 8);
                    __m256 b3 = _mm256_loadu_ps(b + (size_t)(kk + 3) * 8);
                    c00 = _mm256_add_ps(c00, _mm256_mul_ps(b0, _mm256_broadcast_ss(a + 0 * KB + kk + 0)));
                    c10 = _mm256_add_ps(c10, _mm256_mul_ps(b0, _mm256_broadcast_ss(a + 1 * KB + kk + 0)));
                    c20 = _mm256_add_ps(c20, _mm256_mul_ps(b0, _mm256_broadcast_ss(a + 2 * KB + kk + 0)));
                    c30 = _mm256_add_ps(c30, _mm256_mul_ps(b0, _mm256_broadcast_ss(a + 3 * KB + kk + 0)));
                    c01 = _mm256_add_ps(c01, _mm256_mul_ps(b1, _mm256_broadcast_ss(a + 0 * KB + kk + 1)));
                    c11 = _mm256_add_ps(c11, _mm256_mul_ps(b1, _mm256_broadcast_ss(a + 1 * KB + kk + 1)));
                    c21 = _mm256_add_ps(c21, _mm256_mul_ps(b1, _mm256_broadcast_ss(a + 2 * KB + kk + 1)));
                    c31 = _mm256_add_ps(c31, _mm256_mul_ps(b1, _mm256_broadcast_ss(a + 3 * KB + kk + 1)));
                    c02 = _mm256_add_ps(c02, _mm256_mul_ps(b2, _mm256_broadcast_ss(a + 0 * KB + kk + 2)));
                    c12 = _mm256_add_ps(c12, _mm256_mul_ps(b2, _mm256_broadcast_ss(a + 1 * KB + kk + 2)));
                    c22 = _mm256_add_ps(c22, _mm256_mul_ps(b2, _mm256_broadcast_ss(a + 2 * KB + kk + 2)));
                    c32 = _mm256_add_ps(c32, _mm256_mul_ps(b2, _mm256_broadcast_ss(a + 3 * KB + kk + 2)));
                    c03 = _mm256_add_ps(c03, _mm256_mul_ps(b3, _mm256_broadcast_ss(a + 0 * KB + kk + 3)));
                    c13 = _mm256_add_ps(c13, _mm256_mul_ps(b3, _mm256_broadcast_ss(a + 1 * KB + kk + 3)));
                    c23 = _mm256_add_ps(c23, _mm256_mul_ps(b3, _mm256_broadcast_ss(a + 2 * KB + kk + 3)));
                    c33 = _mm256_add_ps(c33, _mm256_mul_ps(b3, _mm256_broadcast_ss(a + 3 * KB + kk + 3)));
                }
            }
            float *o = C + (size_t)(ib * MB) * N + jb * 8;
            _mm256_storeu_ps(o + 0 * N, _mm256_add_ps(_mm256_add_ps(c00, c01), _mm256_add_ps(c02, c03)));
            _mm256_storeu_ps(o + 1 * N, _mm256_add_ps(_mm256_add_ps(c10, c11), _mm256_add_ps(c12, c13)));
            _mm256_storeu_ps(o + 2 * N, _mm256_add_ps(_mm256_add_ps(c20, c21), _mm256_add_ps(c22, c23)));
            _mm256_storeu_ps(o + 3 * N, _mm256_add_ps(_mm256_add_ps(c30, c31), _mm256_add_ps(c32, c33)));
        }
    }
}

void mm_scalar(const float *A, const float *B, float *C, int N, int K) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const float *a = A + (size_t)i * K, *b = B + (size_t)j * K;
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                a0 += a[k] * b[k]; a1 += a[k + 1] * b[k + 1];
                a2 += a[k + 2] * b[k + 2]; a3 += a[k + 3] * b[k + 3];
            }
            for (; k < K; k++) a0 += a[k] * b[k];
            C[(size_t)i * N + j] = (a0 + a1) + (a2 + a3);
        }
}

static float frand(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return (float)((*s >> 8) & 0xffff) / 65536.0f - 0.5f;
}
static void fill(float *p, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) p[i] = frand(&s);
}

int main(void) {
    int N = 1024, K = 1024;
    float *A = aligned_alloc(64, (size_t)N * K * 4);
    float *B = aligned_alloc(64, (size_t)N * K * 4);
    float *Ap = aligned_alloc(64, (size_t)N * K * 4);
    float *Bp = aligned_alloc(64, (size_t)N * K * 4);
    float *C = aligned_alloc(64, (size_t)N * N * 4);
    float *C2 = aligned_alloc(64, (size_t)N * N * 4);
    fill(A, (size_t)N * K, 3); fill(B, (size_t)N * K, 4);

    double t0 = now_ms(); pack_A(A, Ap, N, K); pack_B(B, Bp, N, K); double tp = now_ms() - t0;

    double sb = 1e9, bb = 1e9;
    for (int r = 0; r < 3; r++) {
        double a = now_ms(); mm_scalar(A, B, C, N, K); double b = now_ms();
        mm_blocked(Ap, Bp, C2, N, K); double c = now_ms();
        if (b - a < sb) sb = b - a;
        if (c - b < bb) bb = c - b;
    }
    double flops = 2.0 * N * N * K, err = 0;
    for (size_t i = 0; i < (size_t)N * N; i++) { double d = C[i] - C2[i]; if (d < 0) d = -d; if (d > err) err = d; }
    printf("mm_nt 1024^3: scalar %.1f ms (%.1f GFLOP/s)  blocked-avx2 %.1f ms (%.1f GFLOP/s)  speedup %.2fx  pack %.1f ms  max|diff| %.3g\n",
           sb, flops / sb / 1e6, bb, flops / bb / 1e6, sb / bb, tp, err);
    return 0;
}
