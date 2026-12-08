// gemv_packed: y (m) = Wp (m x k, packed) . x (k), AVX2, 8 output cells per vector.
// pack: Wp[b][kk][l] = W[b*8 + l][kk], so one 8-float load holds 8 output cells for one k;
// it runs once per weight matrix, not once per product.
//
// The bits are tensor-array's dotr: product p of a dot goes to sum p mod 4, each sum
// starting at +0.0, and the four are combined with t8_comb's rotation (k mod 4).
// No FMA: mul then add, so each product is rounded before it is added, as Bend's C is.
//
// w->size = m, w->word = k; for gemv_packed w->data = Wp, w->text = x, w->made = y; for pack
// w->data = W and w->text = Wp (all inside their blocks).

#include <immintrin.h>

static float gemv_comb(u32 rot, float s0, float s1, float s2, float s3) {
  switch (rot & 3) {
    case 0: return (s0 + s1) + (s2 + s3);
    case 1: return (s1 + s2) + (s3 + s0);
    case 2: return (s2 + s3) + (s0 + s1);
    default: return (s3 + s0) + (s1 + s2);
  }
}

// the generated C is built without -mavx2, so the kernel asks for it itself; a host
// without AVX2 takes the scalar loop below, which computes the same sums in the same order
__attribute__((target("avx2")))
static void gemv_avx(u32 m, u32 k, const float* Wp, const float* x, float* y) {
  u32 nb = m / 8;
  for (u32 b = 0; b < nb; b++) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const float* t = Wp + (size_t)b * k * 8;
    u32 kk = 0;
    for (; kk + 4 <= k; kk += 4) {
      __m256 x0 = _mm256_broadcast_ss(x + kk + 0);
      __m256 x1 = _mm256_broadcast_ss(x + kk + 1);
      __m256 x2 = _mm256_broadcast_ss(x + kk + 2);
      __m256 x3 = _mm256_broadcast_ss(x + kk + 3);
      a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(t + (size_t)(kk + 0) * 8), x0));
      a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(t + (size_t)(kk + 1) * 8), x1));
      a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_loadu_ps(t + (size_t)(kk + 2) * 8), x2));
      a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_loadu_ps(t + (size_t)(kk + 3) * 8), x3));
    }
    for (; kk < k; kk++) {
      __m256 p = _mm256_mul_ps(_mm256_loadu_ps(t + (size_t)kk * 8), _mm256_broadcast_ss(x + kk));
      switch (kk & 3) {
        case 0: a0 = _mm256_add_ps(a0, p); break;
        case 1: a1 = _mm256_add_ps(a1, p); break;
        case 2: a2 = _mm256_add_ps(a2, p); break;
        default: a3 = _mm256_add_ps(a3, p); break;
      }
    }
    // t8_comb applies the rotation registers have after k steps; the scalar path adds
    // ((a0+a1)+(a2+a3)) of the rotated ones, so rotate first, the same way t8_comb does.
    u32 rot = k & 3;
    float s0 = ((float*)&a0)[0], s1 = ((float*)&a1)[0], s2 = ((float*)&a2)[0], s3 = ((float*)&a3)[0];
    // per lane: the rotation is the same for all 8 lanes, so apply it with shuffles
    __m256 r0 = a0, r1 = a1, r2 = a2, r3 = a3;
    switch (rot) {
      case 1: r0 = a1; r1 = a2; r2 = a3; r3 = a0; break;
      case 2: r0 = a2; r1 = a3; r2 = a0; r3 = a1; break;
      case 3: r0 = a3; r1 = a0; r2 = a1; r3 = a2; break;
      default: break;
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(r0, r1), _mm256_add_ps(r2, r3));
    _mm256_storeu_ps(y + b * 8, s);
  }
}

// every output cell, scalar, for the cells the tile does not reach and for a host without AVX2
static void gemv_tail(u32 m, u32 k, const float* Wp, const float* x, float* y, u32 from) {
  for (u32 o = from; o < m; o++) {
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    for (u32 kk = 0; kk < k; kk++) {
      float p = Wp[((size_t)(o / 8) * k + kk) * 8 + (o % 8)] * x[kk];
      switch (kk & 3) {
        case 0: q0 += p; break;
        case 1: q1 += p; break;
        case 2: q2 += p; break;
        default: q3 += p; break;
      }
    }
    y[o] = gemv_comb(k & 3, q0, q1, q2, q3);
  }
}

static void gemv_call(IoWork* w) {
  u32 m = (u32)w->size;
  u32 k = (u32)w->word;
  const float* W = (const float*)w->data;
  const float* x = (const float*)w->text;
  float* y = (float*)w->made;
  if (__builtin_cpu_supports("avx2")) {
    gemv_avx(m, k, W, x, y);
    gemv_tail(m, k, W, x, y, (m / 8) * 8);
  } else {
    gemv_tail(m, k, W, x, y, 0);
  }
}

static Term gemv_pack(Env e, IoWork* w) {
  return w->item;
}

Term gemv_run(Env e, Term* f, IoWork* w) {
  Term wm = f[2], wx = f[3], wy = f[4];
  w->size = (u32)f[0];
  w->word = (u32)f[1];
  if (term_tag(wm) != TAG_BUF || term_tag(wx) != TAG_BUF || term_tag(wy) != TAG_BUF) {
    return io_fail(e, EINVAL, NULL);
  }
  w->data = (char*)blk_ptr(e.mem, blk_loc(e.mem, wm), 0);
  w->text = (char*)blk_ptr(e.mem, blk_loc(e.mem, wx), 0);
  w->made = (intptr_t)blk_ptr(e.mem, blk_loc(e.mem, wy), 0);
  w->item = io_tup(e, wm, io_tup(e, wx, wy));
  return io_work(w, gemv_call, gemv_pack);
}

// pack: Wp[b][kk][l] = W[b*8 + l][kk] for the 8-wide tiles, and the spare rows as they are
static void pack_call(IoWork* w) {
  u32 m = (u32)w->size;
  u32 k = (u32)w->word;
  const float* W = (const float*)w->data;
  float* Wp = (float*)w->text;
  u32 nb = m / 8;
  for (u32 b = 0; b < nb; b++)
    for (u32 kk = 0; kk < k; kk++)
      for (u32 l = 0; l < 8; l++)
        Wp[((size_t)b * k + kk) * 8 + l] = W[((size_t)(b * 8 + l)) * k + kk];
  for (u32 o = nb * 8; o < m; o++)
    for (u32 kk = 0; kk < k; kk++)
      Wp[((size_t)(o / 8) * k + kk) * 8 + (o % 8)] = W[(size_t)o * k + kk];
}

Term pack_run(Env e, Term* f, IoWork* w) {
  Term wm = f[2], wp = f[3];
  w->size = (u32)f[0];
  w->word = (u32)f[1];
  if (term_tag(wm) != TAG_BUF || term_tag(wp) != TAG_BUF) {
    return io_fail(e, EINVAL, NULL);
  }
  w->data = (char*)blk_ptr(e.mem, blk_loc(e.mem, wm), 0);
  w->text = (char*)blk_ptr(e.mem, blk_loc(e.mem, wp), 0);
  w->item = wp;
  return io_work(w, pack_call, gemv_pack);
}

static void __attribute__((constructor)) gemv_use(void) {
  io_eff(CID(gemv), gemv_run);
  io_eff(CID(pack), pack_run);
}
