// the JS lane: Array<F32> is a JS array of numbers. pack writes the 8-wide tile order.
function pack(m, k, W, Wp) {
  for (let b = 0; b < Math.floor(m / 8); b++) {
    for (let kk = 0; kk < k; kk++) {
      for (let l = 0; l < 8; l++) {
        Wp[(b * k + kk) * 8 + l] = W[(b * 8 + l) * k + kk];
      }
    }
  }
  for (let o = Math.floor(m / 8) * 8; o < m; o++) {
    for (let kk = 0; kk < k; kk++) {
      Wp[(Math.floor(o / 8) * k + kk) * 8 + (o % 8)] = W[o * k + kk];
    }
  }
  return Wp;
}

// gemv in the JS lane: the same four rotating sums, scalar, over the packed weights.
function gemv(m, k, W, x, y) {
  for (let o = 0; o < m; o++) {
    let s = [0, 0, 0, 0];
    for (let kk = 0; kk < k; kk++) {
      // JS numbers are doubles: each F32 op is rounded to F32 by hand, as the C lane's floats are
      s[kk & 3] = Math.fround(s[kk & 3] + Math.fround(W[Math.floor(o / 8) * k * 8 + kk * 8 + (o % 8)] * x[kk]));
    }
    const rot = k & 3;
    const r = [s[rot & 3], s[(1 + rot) & 3], s[(2 + rot) & 3], s[(3 + rot) & 3]];
    y[o] = Math.fround(Math.fround(r[0] + r[1]) + Math.fround(r[2] + r[3]));
  }
  return io_tup(W, io_tup(x, y));
}

io_eff(CID(pack), pack);
io_eff(CID(gemv), gemv);
