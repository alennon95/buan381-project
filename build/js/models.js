/* =====================================================================
   MODEL ENGINE — regression
   Every model is estimated here, in the browser, from the training rows.
   ===================================================================== */

/* ---------- Least squares by Householder QR ----------
   Solves min ||y - X b||^2. X is an array of rows (n x p). QR is used instead
   of inverting X'X because polynomial columns are nearly collinear. */
function lstsq(X, y) {
  const n = X.length, p = X[0].length;
  const A = X.map(r => r.slice()), b = y.slice();
  for (let k = 0; k < p; k++) {
    let norm = 0;
    for (let i = k; i < n; i++) norm += A[i][k] * A[i][k];
    norm = Math.sqrt(norm);
    if (norm === 0) continue;
    const alpha = A[k][k] > 0 ? -norm : norm;
    const v = new Float64Array(n);
    v[k] = A[k][k] - alpha;
    for (let i = k + 1; i < n; i++) v[i] = A[i][k];
    let vv = 0; for (let i = k; i < n; i++) vv += v[i] * v[i];
    if (vv === 0) continue;
    for (let j = k; j < p; j++) {
      let s = 0; for (let i = k; i < n; i++) s += v[i] * A[i][j];
      s = 2 * s / vv;
      for (let i = k; i < n; i++) A[i][j] -= s * v[i];
    }
    let s = 0; for (let i = k; i < n; i++) s += v[i] * b[i];
    s = 2 * s / vv;
    for (let i = k; i < n; i++) b[i] -= s * v[i];
  }
  const beta = new Array(p).fill(0);
  for (let k = p - 1; k >= 0; k--) {
    let s = b[k];
    for (let j = k + 1; j < p; j++) s -= A[k][j] * beta[j];
    beta[k] = s / A[k][k];
  }
  beta.R = A.slice(0, p).map(r => r.slice(0, p));   /* upper-triangular R, kept for leverages */
  return beta;
}

/* Leverage h_ii = x_i' (X'X)^-1 x_i = ||R^-T x_i||^2, from the QR factor R. Used for the
   exact leave-one-out shortcut of a least-squares model: e_(-i) = e_i / (1 - h_ii). */
function leverage(R, xrow) {
  const p = R.length, w = new Array(p);
  for (let i = 0; i < p; i++) { let s = xrow[i]; for (let k = 0; k < i; k++) s -= R[k][i] * w[k]; w[i] = s / R[i][i]; }
  return dot(w, w);
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function rmse(y, yhat) { let s = 0; for (let i = 0; i < y.length; i++) s += (y[i] - yhat[i]) ** 2; return Math.sqrt(s / y.length); }

/* Quantile, R "type 7" / numpy "linear" definition, so R and Python give identical knots */
function quantile7(sortedV, q) {
  const h = (sortedV.length - 1) * q, lo = Math.floor(h);
  return lo + 1 < sortedV.length ? sortedV[lo] + (h - lo) * (sortedV[lo + 1] - sortedV[lo]) : sortedV[lo];
}

/* ---------- Model: polynomial of degree d in one input ----------
   The input is standardized with the training mean and SD (z = (x - mean)/sd)
   before taking powers, which keeps the columns well scaled. Predictions are
   identical to using raw x; only the meaning of the coefficients changes. */
function fitPoly(xTr, yTr, d) {
  const mu = mean(xTr), s = sd(xTr);
  const feats = x => { const z = (x - mu) / s, r = [1]; for (let k = 1; k <= d; k++) r.push(z ** k); return r; };
  const beta = lstsq(xTr.map(feats), yTr);
  return { kind: 'poly', d, mu, s, beta, feats, nParams: d + 1, predict: x => dot(feats(x), beta) };
}

/* ---------- Model: natural cubic regression spline in one input ----------
   Boundary knots at the training min and max; m interior knots at evenly
   spaced quantiles (j/(m+1), j = 1..m) of the training x. Basis from Hastie,
   Tibshirani & Friedman (ESL eq. 5.4–5.5): N1 = 1, N2 = x,
   N(k+2) = d_k(x) - d_(K-1)(x),  d_k(x) = [(x - ξ_k)^3_+ - (x - ξ_K)^3_+] / (ξ_K - ξ_k),
   where ξ_1..ξ_K are all K = m + 2 knots. The curve is cubic between knots and
   a straight line beyond the boundary knots. Parameters: m + 2. */
function nsKnots(xTr, m) {
  const sv = xTr.slice().sort((a, b) => a - b);
  const interior = []; for (let j = 1; j <= m; j++) interior.push(quantile7(sv, j / (m + 1)));
  return { interior, boundary: [sv[0], sv[sv.length - 1]] };
}
function nsBasis(x, knots) {
  const xi = [knots.boundary[0], ...knots.interior, knots.boundary[1]], K = xi.length;
  const c3 = t => (t > 0 ? t * t * t : 0);
  const dk = k => (c3(x - xi[k]) - c3(x - xi[K - 1])) / (xi[K - 1] - xi[k]);
  const r = [1, x], dK1 = dk(K - 2);
  for (let k = 0; k < K - 2; k++) r.push(dk(k) - dK1);
  return r;
}
function fitSpline(xTr, yTr, m) {
  const knots = nsKnots(xTr, m);
  const beta = lstsq(xTr.map(x => nsBasis(x, knots)), yTr);
  return { kind: 'spline', m, knots, beta, feats: x => nsBasis(x, knots), nParams: m + 2, predict: x => dot(nsBasis(x, knots), beta) };
}

/* ---------- Model: linear regression on several inputs (no transformations) ---------- */
function fitLinear(Xtr, yTr) {
  const beta = lstsq(Xtr.map(r => [1, ...r]), yTr);
  return { kind: 'linear', beta, feats: r => [1, ...r], nParams: beta.length, predict: r => beta[0] + dot(beta.slice(1), r) };
}

/* ---------- Model: regression tree (CART) ----------
   Greedy binary splits that minimize the sum of squared errors (SSE).
   At each node, for each input in order, rows are sorted by that input and
   every cut between two different consecutive values is tried; the threshold
   is the midpoint, and rows with x <= threshold go left. A split is kept only
   if it lowers SSE and leaves at least `minLeaf` rows on each side. Ties go to
   the first input, then the lowest threshold. A leaf predicts the mean output
   of its training rows. Stops at `maxDepth`. */
function fitTree(Xtr, yTr, maxDepth, minLeaf = 5) {
  const p = Xtr[0].length;
  let nLeaves = 0;
  function build(idx, depth) {
    const n = idx.length;
    let sy = 0; for (const i of idx) sy += yTr[i];
    const m = sy / n;
    let sse = 0; for (const i of idx) sse += (yTr[i] - m) ** 2;
    const leaf = { leaf: true, value: m, n, sse };
    if (depth >= maxDepth || n < 2 * minLeaf || sse <= 1e-12) { nLeaves++; return leaf; }
    let best = { sse: sse - 1e-9 * (1 + sse), j: -1, t: 0 };
    for (let j = 0; j < p; j++) {
      const ord = idx.slice().sort((a, b) => Xtr[a][j] - Xtr[b][j] || a - b);
      let sl = 0, sl2 = 0, sr = 0, sr2 = 0;
      for (const i of ord) { const d = yTr[i] - m; sr += d; sr2 += d * d; }
      for (let k = 0; k < n - 1; k++) {
        const d = yTr[ord[k]] - m; sl += d; sl2 += d * d; sr -= d; sr2 -= d * d;
        const nl = k + 1, nr = n - nl;
        if (nl < minLeaf || nr < minLeaf) continue;
        const xa = Xtr[ord[k]][j], xb = Xtr[ord[k + 1]][j];
        if (xa === xb) continue;
        const s = (sl2 - sl * sl / nl) + (sr2 - sr * sr / nr);
        if (s < best.sse) best = { sse: s, j, t: (xa + xb) / 2 };
      }
    }
    if (best.j < 0) { nLeaves++; return leaf; }
    const L = [], R = [];
    for (const i of idx) (Xtr[i][best.j] <= best.t ? L : R).push(i);
    return { leaf: false, j: best.j, t: best.t, n, value: m, sse, left: build(L, depth + 1), right: build(R, depth + 1) };
  }
  const root = build([...Array(Xtr.length).keys()], 0);
  const predict = r => { let nd = root; while (!nd.leaf) nd = r[nd.j] <= nd.t ? nd.left : nd.right; return nd.value; };
  return { kind: 'tree', root, maxDepth, minLeaf, nLeaves, nParams: nLeaves, predict };
}

/* ---------- Cross-validation ----------
   `fitFn(trainIdx)` returns a model; `predOne(model, i)` predicts row i.
   For each fold k: fit on the other folds, compute RMSE on fold k.
   The CV error is the average of the K fold RMSEs (course definition). */
function crossValidate(trainRows, fold, K, fitFn, predOne, yOf) {
  const errs = [];
  for (let k = 1; k <= K; k++) {
    const fitIdx = [], valIdx = [];
    trainRows.forEach((r, i) => (fold[i] === k ? valIdx : fitIdx).push(r));
    if (!valIdx.length) continue;
    const mdl = fitFn(fitIdx);
    errs.push(rmse(valIdx.map(yOf), valIdx.map(i => predOne(mdl, i))));
  }
  return mean(errs);
}

/* Exact leave-one-out CV for a least-squares model fit on all training rows:
   each left-out error is e_i / (1 - h_ii). With K = n each "fold" has one row,
   so its RMSE is |e_(-i)| and the CV error (average of fold RMSEs) is their mean. */
function looLeastSquares(model, rowsIdx, xOf, yOf) {
  let s = 0;
  for (const i of rowsIdx) {
    const f = model.feats(xOf(i)), e = yOf(i) - dot(f, model.beta), h = leverage(model.beta.R, f);
    s += Math.abs(e / (1 - h));
  }
  return s / rowsIdx.length;
}

