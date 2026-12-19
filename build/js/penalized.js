/* =====================================================================
   PENALIZED LEAST SQUARES — ridge and lasso
   Cost:  C_λ(β) = (1/n) Σ (y_i − β0 − Σ_j β_j x_ij)²  +  λ · P(β)
          ridge: P(β) = Σ_j β_j²        lasso: P(β) = Σ_j |β_j|
   The features are standardized with the mean and SD of the rows being fit
   (training rows, or the fitting folds inside cross-validation). The intercept
   β0 is not penalized; with standardized features it equals the mean of y.
   At λ = 0 both give ordinary least squares.
   ===================================================================== */

/* Solve a small symmetric positive-definite system M x = c (Gaussian elimination with pivoting). */
function solveSmall(M, c) {
  const p = c.length, A = M.map((r, i) => [...r, c[i]]);
  for (let k = 0; k < p; k++) {
    let piv = k; for (let i = k + 1; i < p; i++) if (Math.abs(A[i][k]) > Math.abs(A[piv][k])) piv = i;
    [A[k], A[piv]] = [A[piv], A[k]];
    for (let i = k + 1; i < p; i++) { const f = A[i][k] / A[k][k]; for (let j = k; j <= p; j++) A[i][j] -= f * A[k][j]; }
  }
  const x = new Array(p).fill(0);
  for (let k = p - 1; k >= 0; k--) { let s = A[k][p]; for (let j = k + 1; j < p; j++) s -= A[k][j] * x[j]; x[k] = s / A[k][k]; }
  return x;
}

/* Standardize a feature matrix F (rows) with its own column means and SDs (n − 1). */
function standardizeCols(F) {
  const n = F.length, p = F[0].length, mu = new Array(p).fill(0), sdv = new Array(p).fill(0);
  for (const r of F) for (let j = 0; j < p; j++) mu[j] += r[j] / n;
  for (const r of F) for (let j = 0; j < p; j++) sdv[j] += (r[j] - mu[j]) ** 2;
  for (let j = 0; j < p; j++) sdv[j] = Math.sqrt(sdv[j] / (n - 1));
  return { mu, sd: sdv, Z: F.map(r => r.map((v, j) => (v - mu[j]) / sdv[j])) };
}

/* Gram matrix A = Z'Z/n and c = Z'(y − ȳ)/n */
function gram(Z, yc) {
  const n = Z.length, p = Z[0].length, A = Array.from({ length: p }, () => new Array(p).fill(0)), c = new Array(p).fill(0);
  for (let i = 0; i < n; i++) { const z = Z[i]; for (let a = 0; a < p; a++) { c[a] += z[a] * yc[i] / n; for (let b = a; b < p; b++) A[a][b] += z[a] * z[b] / n; } }
  for (let a = 0; a < p; a++) for (let b = 0; b < a; b++) A[a][b] = A[b][a];
  return { A, c };
}

/* Ridge: minimize β'Aβ − 2c'β + λβ'β  →  (A + λI) β = c */
function ridgeSolve(G, lam) { return solveSmall(G.A.map((r, i) => r.map((v, j) => v + (i === j ? lam : 0))), G.c); }

/* Lasso by cyclic coordinate descent on β'Aβ − 2c'β + λ Σ|β_j|:
   β_j ← S(c_j − Σ_{k≠j} A_jk β_k, λ/2) / A_jj,  S(u, t) = sign(u)·max(|u| − t, 0).
   Stops when no coefficient moves by more than 1e-12, or after 100,000 sweeps. */
function lassoSolve(G, lam, init) {
  const p = G.c.length, b = init ? init.slice() : new Array(p).fill(0);
  for (let sweep = 0; sweep < 100000; sweep++) {
    let maxd = 0;
    for (let j = 0; j < p; j++) {
      let u = G.c[j]; for (let k = 0; k < p; k++) if (k !== j) u -= G.A[j][k] * b[k];
      const nb = Math.sign(u) * Math.max(Math.abs(u) - lam / 2, 0) / G.A[j][j];
      maxd = Math.max(maxd, Math.abs(nb - b[j])); b[j] = nb;
    }
    if (maxd < 1e-12) break;
  }
  return b;
}

/* Prepare once per set of rows (standardization and Gram matrix do not depend on λ),
   then solve for any λ. Returns standardized coefficients, original-scale
   coefficients and a predictor. */
function preparePenalized(F, y) {
  const S = standardizeCols(F), yb = mean(y), yc = y.map(v => v - yb);
  return { S, yb, G: gram(S.Z, yc) };
}
function solvePenalized(P, method, lam, init) {
  const { S, yb, G } = P;
  const bs = lam === 0 ? solveSmall(G.A, G.c) : (method === 'ridge' ? ridgeSolve(G, lam) : lassoSolve(G, lam, init));
  const bo = bs.map((b, j) => b / S.sd[j]), b0 = yb - bo.reduce((s, b, j) => s + b * S.mu[j], 0);
  return { bs, orig: [b0, ...bo], G, mu: S.mu, sd: S.sd, ybar: yb, predict: f => b0 + dot(bo, f) };
}
function fitPenalized(F, y, method, lam, init) { return solvePenalized(preparePenalized(F, y), method, lam, init); }

/* λ grids: 0, then 40 values evenly spaced on a log scale.
   Ridge: 1e-4 to 100. Lasso: 1e-4·λmax to λmax, where λmax = 2·max|c_j| sets every coefficient to 0. */
function lambdaGrid(method, G) {
  const lo = method === 'ridge' ? 1e-4 : 1e-4 * 2 * Math.max(...G.c.map(Math.abs));
  const hi = method === 'ridge' ? 100 : 2 * Math.max(...G.c.map(Math.abs));
  const g = [0]; for (let k = 0; k < 40; k++) g.push(lo * Math.pow(hi / lo, k / 39));
  return g;
}

/* =====================================================================
   PENALIZED LOGIT — cross-entropy plus a ridge or lasso penalty
   Cost:  C_λ(β) = −(1/n) Σ [y log p + (1 − y) log(1 − p)]  +  λ · P(β),
          p = θ(β0 + Σ_j β_j z_j),  features z standardized with the fitting rows,
          intercept β0 not penalized.
   Solved by Newton's method (IRLS): each step minimizes the quadratic
   (1/2n) Σ w_i (u_i − β0 − z_i'β)² + λ P(β), with weights w = p(1 − p) and
   working response u = η + (y − p)/w. Ridge solves that step exactly; lasso
   uses coordinate descent with soft-thresholding at λ. Stops when no
   coefficient changes by more than 1e-10.
   ===================================================================== */
function prepareLogit(F, y) { const S = standardizeCols(F); return { S, y, n: y.length, p: F[0].length }; }

function solvePenLogit(P, method, lam, init) {
  const { S, y, n, p } = P, Z = S.Z;
  let b0 = init ? init[0] : Math.log(mean(y) / (1 - mean(y))), b = init ? init.slice(1) : new Array(p).fill(0);
  let iters = 0;
  for (iters = 1; iters <= 200; iters++) {
    const w = new Array(n), u = new Array(n);
    for (let i = 0; i < n; i++) {
      const eta = b0 + dot(Z[i], b), pi = 1 / (1 + Math.exp(-eta)), wi = Math.max(pi * (1 - pi), 1e-10);
      w[i] = wi; u[i] = eta + (y[i] - pi) / wi;
    }
    let nb0, nb;
    if (method === 'ridge' || lam === 0) {
      /* (1/n) X'WX β + 2λ D β = (1/n) X'Wu, X = [1, Z], D = diag(0, 1, ..., 1) */
      const q = p + 1, M = Array.from({ length: q }, () => new Array(q).fill(0)), c = new Array(q).fill(0);
      for (let i = 0; i < n; i++) { const x = [1, ...Z[i]]; for (let a = 0; a < q; a++) { c[a] += w[i] * x[a] * u[i] / n; for (let d = a; d < q; d++) M[a][d] += w[i] * x[a] * x[d] / n; } }
      for (let a = 0; a < q; a++) for (let d = 0; d < a; d++) M[a][d] = M[d][a];
      if (method === 'ridge') for (let a = 1; a < q; a++) M[a][a] += 2 * lam;
      const s = solveSmall(M, c); nb0 = s[0]; nb = s.slice(1);
    } else {
      nb0 = b0; nb = b.slice();
      const sw = w.reduce((s, v) => s + v, 0), aj = new Array(p).fill(0);
      for (let j = 0; j < p; j++) for (let i = 0; i < n; i++) aj[j] += w[i] * Z[i][j] * Z[i][j] / n;
      const r = u.map((ui, i) => ui - nb0 - dot(Z[i], nb));       /* current residuals */
      for (let sweep = 0; sweep < 100000; sweep++) {
        let maxd = 0;
        let s0 = 0; for (let i = 0; i < n; i++) s0 += w[i] * r[i];
        const d0 = s0 / sw; nb0 += d0; for (let i = 0; i < n; i++) r[i] -= d0; maxd = Math.abs(d0);
        for (let j = 0; j < p; j++) {
          let rho = 0; for (let i = 0; i < n; i++) rho += w[i] * Z[i][j] * (r[i] + Z[i][j] * nb[j]) / n;
          const v = Math.sign(rho) * Math.max(Math.abs(rho) - lam, 0) / aj[j], dlt = v - nb[j];
          if (dlt !== 0) { for (let i = 0; i < n; i++) r[i] -= Z[i][j] * dlt; nb[j] = v; }
          maxd = Math.max(maxd, Math.abs(dlt));
        }
        if (maxd < 1e-13) break;
      }
    }
    const change = Math.max(Math.abs(nb0 - b0), ...nb.map((v, j) => Math.abs(v - b[j])));
    b0 = nb0; b = nb;
    if (change < 1e-10) break;
  }
  const bo = b.map((v, j) => v / S.sd[j]), c0 = b0 - bo.reduce((s, v, j) => s + v * S.mu[j], 0);
  return { bs: b, b0, orig: [c0, ...bo], iterations: iters, mu: S.mu, sd: S.sd, prob: f => 1 / (1 + Math.exp(-(c0 + dot(bo, f)))) };
}

/* λ grid for the penalized logit: 0, then 40 log-spaced values.
   Ridge: 1e-4 to 10. Lasso: 1e-4·λmax to λmax = max_j |(1/n) Σ z_ij (y_i − ȳ)|, which sets every coefficient to 0. */
function logitLambdaGrid(method, P) {
  const yb = mean(P.y);
  const lmax = Math.max(...Array.from({ length: P.p }, (_, j) => Math.abs(P.S.Z.reduce((s, z, i) => s + z[j] * (P.y[i] - yb), 0) / P.n)));
  const lo = method === 'ridge' ? 1e-4 : 1e-4 * lmax, hi = method === 'ridge' ? 10 : lmax;
  const g = [0]; for (let k = 0; k < 40; k++) g.push(lo * Math.pow(hi / lo, k / 39));
  return g;
}
