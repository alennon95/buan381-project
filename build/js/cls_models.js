/* =====================================================================
   MODEL ENGINE — classification (binary output, 1 = dropout)
   All four candidates use the same seven inputs (the "signal").
   ===================================================================== */

/* ---------- Standard normal pdf and cdf ----------
   Φ(x) by its power series 0.5 + φ(x)·Σ x^(2n+1)/(1·3·5···(2n+1)) for |x| < 7
   (accurate to about 1e-15), and by the continued fraction for the tail beyond. */
const SQRT2PI = Math.sqrt(2 * Math.PI);
function normPdf(x) { return Math.exp(-0.5 * x * x) / SQRT2PI; }
function normCdf(x) {
  if (Math.abs(x) < 7) {
    let term = x, sum = x;
    for (let n = 1; n < 500; n++) { term *= x * x / (2 * n + 1); sum += term; if (Math.abs(term) < 1e-17 * Math.abs(sum)) break; }
    return 0.5 + normPdf(x) * sum;
  }
  const z = Math.abs(x); let f = z;   /* Mills ratio by continued fraction (Lentz) */
  for (let k = 60; k >= 1; k--) f = z + k / f;
  const tail = normPdf(z) / f;
  return x > 0 ? 1 - tail : tail;
}

/* ---------- Linear probability model (least squares on the 0/1 output) ---------- */
function fitLPM(X, y) {
  const beta = lstsq(X.map(r => [1, ...r]), y);
  return { kind: 'lpm', beta, nParams: beta.length, prob: r => beta[0] + dot(beta.slice(1), r) };
}

/* ---------- Logit and probit by iteratively reweighted least squares (Fisher scoring) ----------
   Each iteration solves a weighted least-squares problem with working response z and
   weights w, then updates β. Stops when no coefficient changes by more than 1e-10
   (relative), and reports the number of iterations. */
function fitGLM(X, y, link, init) {
  /* `init` (optional) is a starting β; cross-validation folds start from the full-training
     estimate, which reaches the same answer in fewer iterations. */
  const n = X.length, A = X.map(r => [1, ...r]), p = A[0].length;
  let beta = init ? init.slice() : new Array(p).fill(0), iter = 0, converged = false;
  for (iter = 1; iter <= 100; iter++) {
    /* weighted normal equations (A'WA) β = A'Wz, accumulated directly (p is small) */
    const M = Array.from({ length: p }, () => new Array(p).fill(0)), c = new Array(p).fill(0);
    for (let i = 0; i < n; i++) {
      const a = A[i]; let eta = 0; for (let j = 0; j < p; j++) eta += a[j] * beta[j];
      let mu, dmu;
      if (link === 'logit') { mu = 1 / (1 + Math.exp(-eta)); dmu = mu * (1 - mu); }
      else { mu = normCdf(eta); dmu = normPdf(eta); }
      mu = Math.min(Math.max(mu, 1e-15), 1 - 1e-15);
      const w = dmu * dmu / (mu * (1 - mu)), z = eta + (y[i] - mu) / dmu;
      for (let j = 0; j < p; j++) { const wa = w * a[j]; c[j] += wa * z; for (let k = j; k < p; k++) M[j][k] += wa * a[k]; }
    }
    for (let j = 0; j < p; j++) for (let k = 0; k < j; k++) M[j][k] = M[k][j];
    const nb = solveSmall(M, c);
    const change = Math.max(...nb.map((b, j) => Math.abs(b - beta[j]) / (Math.abs(b) + 1e-8)));
    beta = nb;
    if (change < 1e-10) { converged = true; break; }
  }
  const F = link === 'logit' ? (e => 1 / (1 + Math.exp(-e))) : normCdf;
  return { kind: link, beta, iterations: iter, converged, nParams: p, prob: r => F(beta[0] + dot(beta.slice(1), r)) };
}

/* ---------- k-nearest neighbors ----------
   Inputs are standardized with the mean and SD of the fitting rows. The predicted
   probability of dropout is the share of dropouts among the k fitting rows closest
   in Euclidean distance. Squared distances are rounded to 10 decimal places, and ties
   go to the fitting row that comes first in the data, so every language gives the
   same neighbors. Only the nearest `maxK` neighbors are kept (enough for tuning). */
function fitKNN(X, y, k, maxK) {
  const S = standardizeCols(X), n = S.Z.length, p = S.Z[0].length, K = Math.min(n, maxK || k);
  const Z = new Float64Array(n * p); S.Z.forEach((r, i) => r.forEach((v, j) => { Z[i * p + j] = v; }));
  const q = new Float64Array(p), bd = new Float64Array(K + 1), bi = new Int32Array(K + 1);
  const neighbors = r => {
    for (let j = 0; j < p; j++) q[j] = (r[j] - S.mu[j]) / S.sd[j];
    let len = 0;                                /* the K best so far, sorted by (distance, row) */
    for (let i = 0; i < n; i++) {
      let s = 0; const o = i * p; for (let j = 0; j < p; j++) { const t = Z[o + j] - q[j]; s += t * t; }
      if (len === K && s > bd[K - 1] + 1e-9) continue;   /* clearly farther: skip without rounding */
      s = Math.round(s * 1e10) / 1e10;
      if (len === K && s >= bd[K - 1]) continue;   /* equal distance: the earlier row is already kept */
      let pos = len; while (pos > 0 && bd[pos - 1] > s) { bd[pos] = bd[pos - 1]; bi[pos] = bi[pos - 1]; pos--; }
      bd[pos] = s; bi[pos] = i; if (len < K) len++;
    }
    return Array.from(bi.subarray(0, len));
  };
  const probFromNb = (nb, kk) => { let s = 0; for (let t = 0; t < kk; t++) s += y[nb[t]]; return s / kk; };
  return { kind: 'knn', k, mu: S.mu, sd: S.sd, nParams: `k = ${k}`, neighbors, probFromNb, prob: r => probFromNb(neighbors(r), k) };
}

/* ---------- Metrics ---------- */
function confusion(y, p, thr = 0.5) {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < y.length; i++) { const c = p[i] >= thr ? 1 : 0; if (c === 1 && y[i] === 1) tp++; else if (c === 0 && y[i] === 0) tn++; else if (c === 1) fp++; else fn++; }
  return { tp, tn, fp, fn, acc: (tp + tn) / y.length, sens: tp / (tp + fn), spec: tn / (tn + fp) };
}
/* AUC = probability a random dropout gets a higher score than a random non-dropout (ties count 1/2). */
function auc(y, p) {
  const idx = p.map((v, i) => i).sort((a, b) => p[a] - p[b]);
  let rankSum = 0, i = 0, n1 = 0;
  while (i < idx.length) {
    let j = i; while (j + 1 < idx.length && p[idx[j + 1]] === p[idx[i]]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) if (y[idx[k]] === 1) { rankSum += avg; n1++; }
    i = j + 1;
  }
  const n0 = y.length - n1;
  return (rankSum - n1 * (n1 + 1) / 2) / (n1 * n0);
}
/* ROC curve: (false positive rate, true positive rate) at every distinct threshold, from (0,0) to (1,1). */
function rocCurve(y, p) {
  const n1 = y.reduce((s, v) => s + v, 0), n0 = y.length - n1;
  const order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]);
  const pts = [[0, 0]]; let tp = 0, fp = 0, i = 0;
  while (i < order.length) {
    const t = p[order[i]];
    while (i < order.length && p[order[i]] === t) { if (y[order[i]] === 1) tp++; else fp++; i++; }
    pts.push([fp / n0, tp / n1]);
  }
  return pts;
}
