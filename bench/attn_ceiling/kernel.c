// Causal attention, one head, hd = 64, scalar C: the materialized form (what Bend does today),
// the naive online-softmax form, and the blocked one (FlashAttention's actual algorithm), plus
// how far their results are from the materialized one's.
//
//   gcc -O3 -mavx2 -ffp-contract=off -fno-tree-vectorize kernel.c -o kernel -lm
//   taskset -c 3 ./kernel
//
// What it is for: at hd = 64 the dots dominate, so the memory the materialized form spends
// (t x t per head) is a small share of the time, and the online forms -- which do extra
// rescaling and cannot reuse the scores -- are not automatically faster. `reference/bench_attn_ceiling.py`
// builds and runs it.
//
// Both compute, for row i: s_j = scale * (q_i . k_j) for j <= i, p = softmax(s), o_i = sum p_j v_j.
// The materialized one writes every s_j, finds the max, exponentiates, sums, normalizes, then
// multiplies by V. The online one keeps a running max m and sum l, rescaling the output
// accumulator when m grows, so it never stores a row of scores.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static float frand(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return (float)((*s >> 8) & 0xffff) / 65536.0f - 0.5f;
}

static void fill(float *p, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) p[i] = frand(&s);
}

#define HD 64

// the whole matrix's scores for one head, t x t (row i keeps j <= i), then softmax per row, then P . V
static void materialized(const float *q, const float *k, const float *v, float *o, float *p, int t, float sc) {
    for (int i = 0; i < t; i++) {
        float *row = p + (size_t)i * t;
        float mx = -INFINITY;
        for (int j = 0; j <= i; j++) {
            float s = 0.0f;
            for (int d = 0; d < HD; d++) s += q[(size_t)i * HD + d] * k[(size_t)j * HD + d];
            s *= sc;
            row[j] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int j = 0; j <= i; j++) {
            float e = expf(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        for (int j = 0; j <= i; j++) row[j] /= sum;
        float *oi = o + (size_t)i * HD;
        for (int d = 0; d < HD; d++) oi[d] = 0.0f;
        for (int j = 0; j <= i; j++) {
            float pj = row[j];
            for (int d = 0; d < HD; d++) oi[d] += pj * v[(size_t)j * HD + d];
        }
    }
}

// online softmax: one row at a time, no t x t array
static void online(const float *q, const float *k, const float *v, float *o, int t, float sc) {
    float acc[HD];
    for (int i = 0; i < t; i++) {
        float m = -INFINITY, l = 0.0f;
        for (int d = 0; d < HD; d++) acc[d] = 0.0f;
        for (int j = 0; j <= i; j++) {
            float s = 0.0f;
            for (int d = 0; d < HD; d++) s += q[(size_t)i * HD + d] * k[(size_t)j * HD + d];
            s *= sc;
            float m2 = s > m ? s : m;
            float corr = expf(m - m2);
            float pj = expf(s - m2);
            l = l * corr + pj;
            for (int d = 0; d < HD; d++) acc[d] = acc[d] * corr + pj * v[(size_t)j * HD + d];
            m = m2;
        }
        for (int d = 0; d < HD; d++) o[(size_t)i * HD + d] = acc[d] / l;
    }
}

// blocked online softmax (FlashAttention's actual algorithm): scores for B keys at a time,
// one block max, one rescale of the accumulator per block, then the block's P . V
#define B 64
static void online_blocked(const float *q, const float *k, const float *v, float *o, float *pb, int t, float sc) {
    float acc[HD];
    for (int i = 0; i < t; i++) {
        float m = -INFINITY, l = 0.0f;
        for (int d = 0; d < HD; d++) acc[d] = 0.0f;
        for (int j0 = 0; j0 <= i; j0 += B) {
            int jn = (i - j0 + 1) < B ? (i - j0 + 1) : B;
            float bm = -INFINITY;
            for (int jj = 0; jj < jn; jj++) {
                float s = 0.0f;
                for (int d = 0; d < HD; d++) s += q[(size_t)i * HD + d] * k[(size_t)(j0 + jj) * HD + d];
                s *= sc;
                pb[jj] = s;
                if (s > bm) bm = s;
            }
            float m2 = bm > m ? bm : m;
            float corr = expf(m - m2);
            float lsum = 0.0f;
            for (int jj = 0; jj < jn; jj++) { pb[jj] = expf(pb[jj] - m2); lsum += pb[jj]; }
            l = l * corr + lsum;
            for (int d = 0; d < HD; d++) acc[d] *= corr;
            for (int jj = 0; jj < jn; jj++) {
                float pj = pb[jj];
                for (int d = 0; d < HD; d++) acc[d] += pj * v[(size_t)(j0 + jj) * HD + d];
            }
            m = m2;
        }
        for (int d = 0; d < HD; d++) o[(size_t)i * HD + d] = acc[d] / l;
    }
}

int main(void) {
    int ts[] = {256, 1024, 4096};
    for (int c = 0; c < 3; c++) {
        int t = ts[c];
        float *q = malloc((size_t)t * HD * 4), *k = malloc((size_t)t * HD * 4), *v = malloc((size_t)t * HD * 4);
        float *o1 = malloc((size_t)t * HD * 4), *o2 = malloc((size_t)t * HD * 4);
        float *p = malloc((size_t)t * t * 4);
        fill(q, (size_t)t * HD, 1); fill(k, (size_t)t * HD, 2); fill(v, (size_t)t * HD, 3);
        float sc = (float)(1.0 / sqrt((double)HD));
        materialized(q, k, v, o1, p, t, sc);
        double a = now_ms(); materialized(q, k, v, o1, p, t, sc); double b = now_ms();
        online(q, k, v, o2, t, sc);
        online(q, k, v, o2, t, sc);
        double c2 = now_ms(); online(q, k, v, o2, t, sc); double d = now_ms();
        float *ob = malloc((size_t)t * HD * 4), *pb = malloc(B * 4);
        online_blocked(q, k, v, ob, pb, t, sc);
        double e0 = now_ms(); online_blocked(q, k, v, ob, pb, t, sc); double e1 = now_ms();
        double maxd = 0, maxrel = 0;
        for (size_t i = 0; i < (size_t)t * HD; i++) {
            double e = fabs(o1[i] - o2[i]);
            if (e > maxd) maxd = e;
            double r = e / (fabs(o1[i]) + 1e-6);
            if (r > maxrel) maxrel = r;
        }
        printf("t=%5d  materialized %8.2f ms (%7.1f MB scores)  online %8.2f ms (%5.2fx)  blocked %8.2f ms (%5.2fx)  max rel %.3g\n",
               t, b - a, (double)t * t * 4 / 1e6, d - c2, (b - a) / (d - c2), e1 - e0, (b - a) / (e1 - e0), maxrel);
        free(q); free(k); free(v); free(o1); free(o2); free(p);
    }
    return 0;
}
