// gemv in the JS lane: the same four rotating sums, scalar. Array<F32> is a JS array of numbers.
function gemv(m, k, W, x, y) {
  for (let o = 0; o < m; o++) {
    let s = [0, 0, 0, 0];
    for (let kk = 0; kk < k; kk++) {
      s[kk & 3] += W[o * k + kk] * x[kk];
    }
    const rot = k & 3;
    const r = [s[rot & 3], s[(1 + rot) & 3], s[(2 + rot) & 3], s[(3 + rot) & 3]];
    y[o] = (r[0] + r[1]) + (r[2] + r[3]);
  }
  return io_tup(W, io_tup(x, y));
}
