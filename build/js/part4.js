/* =====================================================================
   PART 4 — Regression: tune or regularize each model
   - Optimal polynomial and linear multivariate: ridge and lasso, λ tuned by CV.
   - Spline: number of bend points (knots), 1 to 10, tuned by CV.
   - Regression tree: maximum depth, 1 to 10, tuned by CV.
   Uses the Part 3 partition and folds (5 folds if Part 3 is on leave-one-out).
   The holdout rows are never used to tune; they only report before and after.
   ===================================================================== */
const P4_DEFAULTS = { model: 'poly', method: 'ridge', idx: { poly: 0, linear: 0, spline: 3, tree: 4 } };
const P4 = { model: P4_DEFAULTS.model, method: P4_DEFAULTS.method, idx: Object.assign({}, P4_DEFAULTS.idx), prev: null };
let REG_TUNE = null;
const KNOT_GRID = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], DEPTH_GRID = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const COEF_COLORS = ['#56B4E9', '#E69F00', '#009E73', '#F0E442', '#CC79A7', '#D55E00'];
const COEF_DASH = [null, '8 4', '2 3', '10 3 2 3', '4 4', '1 3', '14 4'];

function tuneFolds() {
  const { train, fold, Keff, seed } = REG_SPLIT;
  return Keff === train.length ? { fold: assignFolds(train, 5, seed), K: 5, note: true } : { fold, K: Keff, note: false };
}

/* Features for the two penalized models */
function penFeatures(model) {
  if (model === 'poly') {
    const d = REG_FIT.optDeg, p = REG_FIT.res[`deg${d}`].model;   /* z uses the Part 3 training mean and SD */
    return { f: i => { const z = (rx(i) - p.mu) / p.s, r = []; for (let k = 1; k <= d; k++) r.push(z ** k); return r; },
             names: Array.from({ length: d }, (_, k) => (k === 0 ? 'x' : `x^${k + 1}`)), d };
  }
  return { f: rX, names: ['income', 'some_college', 'uninsured', 'unemployment', 'rural'] };
}

/* CV error of a fitting function, on the tuning folds */
function cvOn(TF, fitIdx2model, predict) {
  const { train } = REG_SPLIT, errs = [];
  for (let k = 1; k <= TF.K; k++) {
    const fi = [], vi = []; train.forEach((r, i) => (TF.fold[i] === k ? vi : fi).push(r));
    const m = fitIdx2model(fi); errs.push(rmse(vi.map(ry), vi.map(i => predict(m, i))));
  }
  return mean(errs);
}

function tunePenalized(model, method, TF) {
  const { train, hold } = REG_SPLIT, PF = penFeatures(model);
  const Ftr = train.map(PF.f), ytr = train.map(ry), Fho = hold.map(PF.f), yho = hold.map(ry);
  const Pall = preparePenalized(Ftr, ytr), grid = lambdaGrid(method, Pall.G);
  const fits = [], ins = [], ho = [];
  let prev = null;
  for (const lam of grid) {                     /* full training partition, warm starts along the grid */
    const m = solvePenalized(Pall, method, lam, prev); prev = m.bs; fits.push(m);
    ins.push(rmse(ytr, Ftr.map(f => m.predict(f)))); ho.push(rmse(yho, Fho.map(f => m.predict(f))));
  }
  /* cross-validation: for each fold, prepare once, then walk the λ grid with warm starts */
  const foldErr = grid.map(() => []);
  for (let k = 1; k <= TF.K; k++) {
    const fi = [], vi = []; train.forEach((r, i) => (TF.fold[i] === k ? vi : fi).push(r));
    const P = preparePenalized(fi.map(PF.f), fi.map(ry)), Fv = vi.map(PF.f), yv = vi.map(ry);
    let pv = null;
    grid.forEach((lam, g) => { const m = solvePenalized(P, method, lam, pv); pv = m.bs; foldErr[g].push(rmse(yv, Fv.map(f => m.predict(f)))); });
  }
  const cv = foldErr.map(mean), best = cv.indexOf(Math.min(...cv));
  return { kind: 'pen', model, method, grid, fits, ins, ho, cv, best, names: PF.names, feat: PF.f };
}

function tuneSetting(model, TF) {
  const { train, hold } = REG_SPLIT, grid = model === 'spline' ? KNOT_GRID : DEPTH_GRID;
  const fitOn = (idx, v) => model === 'spline' ? fitSpline(idx.map(rx), idx.map(ry), v) : fitTree(idx.map(rX), idx.map(ry), v, REG_SETTINGS.minLeaf);
  const pr = (m, i) => model === 'spline' ? m.predict(rx(i)) : m.predict(rX(i));
  const fits = [], ins = [], ho = [], cv = [];
  for (const v of grid) {
    const m = fitOn(train, v); fits.push(m);
    ins.push(rmse(train.map(ry), train.map(i => pr(m, i))));
    ho.push(rmse(hold.map(ry), hold.map(i => pr(m, i))));
    cv.push(cvOn(TF, idx => fitOn(idx, v), pr));
  }
  const best = cv.indexOf(Math.min(...cv));
  return { kind: 'set', model, grid, fits, ins, ho, cv, best, pr };
}

function refitTuning() {
  if (!REG_FIT || REG_FIT.res.tree.cv == null) return;   /* wait for Part 3 (and any tree LOO) */
  /* Part 4 depends on the partition, the folds and the optimal degree, not on the Part 3 knot slider */
  const key = [REG_SPLIT.seed, REG_SPLIT.share, REG_SPLIT.method, REG_SPLIT.Keff, REG_FIT.optDeg].join('|');
  if (REG_TUNE && REG_TUNE.key === key) return;
  const TF = tuneFolds();
  REG_TUNE = {
    key, TF, optDeg: REG_FIT.optDeg,
    poly: { ridge: tunePenalized('poly', 'ridge', TF), lasso: tunePenalized('poly', 'lasso', TF) },
    linear: { ridge: tunePenalized('linear', 'ridge', TF), lasso: tunePenalized('linear', 'lasso', TF) },
    spline: tuneSetting('spline', TF), tree: tuneSetting('tree', TF),
  };
  P4.prev = null; P4.cur = null; renderPart4All(); logTuning(); renderKnotMeter();
}

const curTune = () => (P4.model === 'poly' || P4.model === 'linear') ? REG_TUNE[P4.model][P4.method] : REG_TUNE[P4.model];
const fmtLam = l => (l === 0 ? '0' : l >= 0.01 && l < 1000 ? fmt(l, l < 1 ? 4 : 2) : l.toExponential(2));
const settingLabel = (T, k) => T.kind === 'pen' ? `λ = ${fmtLam(T.grid[k])}` : (T.model === 'spline' ? `${T.grid[k]} bend point${T.grid[k] > 1 ? 's' : ''} (knots)` : `max depth ${T.grid[k]}`);

/* ---------- Controls and the main panel ---------- */
function syncP4Controls() {
  const T = curTune(), slider = document.getElementById('p4-slider');
  document.getElementById('p4-model').value = P4.model;
  document.getElementById('p4-method-wrap').hidden = T.kind !== 'pen';
  document.querySelectorAll('input[name="p4-method"]').forEach(el => { el.checked = el.value === P4.method; });
  slider.min = 0; slider.max = T.grid.length - 1; slider.value = T.kind === 'pen' ? P4.idx[P4.model] : T.grid.indexOf(P4.idx[P4.model]);
  document.getElementById('p4-slider-label').textContent = T.kind === 'pen' ? 'Penalty λ' : (T.model === 'spline' ? 'Number of bend points (knots)' : 'Maximum tree depth');
}
const curK = () => { const T = curTune(); return T.kind === 'pen' ? P4.idx[P4.model] : T.grid.indexOf(P4.idx[P4.model]); };

function renderP4Main() {
  const T = curTune(), k = curK();
  document.getElementById('p4-rule').innerHTML = '<strong>Rule:</strong> ' + (T.kind === 'pen'
    ? `the λ with the lowest cross-validated error, out of 41 values (0, then 40 evenly spaced on a log scale).${P4.method === 'lasso' ? ' Each lasso fit is found by coordinate descent, which stops when no coefficient moves by more than 10<sup>−12</sup>.' : ' Each ridge fit has one exact solution.'}`
    : T.model === 'spline' ? 'the number of bend points (1 to 10) with the lowest cross-validated error.'
    : 'the maximum depth (1 to 10) with the lowest cross-validated error. Inside each tree, a group stops splitting at the maximum depth, when it has fewer than 10 counties (each side of a cut needs at least 5), or when no cut lowers the squared error.');
  document.getElementById('p4-slider-out').textContent = T.kind === 'pen' ? fmtLam(T.grid[k]) : String(T.grid[k]);
  /* error against the tuning value: in-sample blue, cross-validated red */
  const xs = T.grid.map((_, i) => i);
  const ticks = T.kind === 'pen' ? [0, 10, 20, 30, 40] : xs;
  linePlot(document.getElementById('p4-err-fig'), [
    { name: 'Expected in-sample error', color: COLORS.train, pts: xs.map(i => [i, T.ins[i]]), markers: T.kind !== 'pen', shape: 'dot' },
    { name: 'Cross-validated error', color: COLORS.hold, pts: xs.map(i => [i, T.cv[i]]), markers: T.kind !== 'pen', dash: '7 4', shape: 'square' },
  ], { xDomain: [-0.5, T.grid.length - 0.5], xTicks: ticks, xFormat: t => T.kind === 'pen' ? fmtLam(T.grid[t]) : String(T.grid[t]),
       xLabel: T.kind === 'pen' ? 'λ (log scale after 0)' : (T.model === 'spline' ? 'Bend points (knots)' : 'Maximum depth'),
       yLabel: 'RMSE (years)', width: 460, height: 340, margin: { left: 56 },
       vlines: (shown('p4') ? [{ x: T.best, color: COLORS.ink }] : []).concat([{ x: k, color: '#7B8CA3' }]), ariaLabel: 'Error against the tuning value' });
  document.getElementById('p4-err-legend').innerHTML = legendHTML([
    { label: 'Expected in-sample error (solid)', color: COLORS.train, shape: 'line', mark: T.kind !== 'pen' ? 'dot' : null }, { label: 'Cross-validated error (dashed)', color: COLORS.hold, shape: 'line', dash: '7 4', mark: T.kind !== 'pen' ? 'square' : null },
    ].concat(shown('p4') ? [{ label: `Tuned: ${settingLabel(T, T.best)}`, color: COLORS.ink, shape: 'line', dash: '4 3' }] : []).concat([{ label: 'Your setting', color: '#7B8CA3', shape: 'line', dash: '4 3' }]));

  if (k !== P4.cur) { P4.prev = P4.cur; P4.cur = k; }   /* compare with the last different setting */
  stopMeter(document.getElementById('p4-stop'), { ins: T.ins, cv: T.cv, ho: T.ho }, k, T.best, P4.prev, v => fmt(v, 4), i => settingLabel(T, i),
    { hidden: !shown('p4'), touched: P4.touched, highlight: REVEAL.p4, live: 'p4-cv-live' });
  /* coefficient paths (penalized models only) */
  const pathBox = document.getElementById('p4-path-wrap');
  pathBox.hidden = T.kind !== 'pen';
  if (T.kind === 'pen') {
    linePlot(document.getElementById('p4-path-fig'), T.names.map((nm, j) => ({ name: nm, color: COEF_COLORS[j % 6], dash: COEF_DASH[j % 7], pts: xs.map(i => [i, T.fits[i].bs[j]]), markers: false })),
      { xDomain: [-0.5, T.grid.length - 0.5], xTicks: ticks, xFormat: t => fmtLam(T.grid[t]), xLabel: 'λ (log scale after 0)', yLabel: 'Standardized coefficient',
        width: 460, height: 340, margin: { left: 56 }, vlines: (shown('p4') ? [{ x: T.best, color: COLORS.ink }] : []).concat([{ x: k, color: '#7B8CA3' }]), ariaLabel: 'Coefficient paths' });
    document.getElementById('p4-path-legend').innerHTML = legendHTML(T.names.map((nm, j) => ({ label: nm, color: COEF_COLORS[j % 6], shape: 'line', dash: COEF_DASH[j % 7] })));
  }

  /* model view at the current setting */
  const { train, hold } = REG_SPLIT, fig = document.getElementById('p4-view-fig');
  const pred = i => T.kind === 'pen' ? T.fits[k].predict(T.feat(i)) : T.pr(T.fits[k], i);
  const pred0 = i => T.kind === 'pen' ? T.fits[0].predict(T.feat(i)) : T.pr(T.fits[T.grid.indexOf(P4_DEFAULTS.idx[T.model])], i);
  if (P4.model === 'poly' || P4.model === 'spline') {
    const xsAll = REG.map(r => r.income_k), x0 = Math.min(...xsAll), x1 = Math.max(...xsAll);
    const g = Array.from({ length: 241 }, (_, t) => x0 + (x1 - x0) * t / 240);
    const curve = (fit) => g.map(x => {
      if (T.kind === 'pen') { const p = REG_FIT.res[`deg${REG_TUNE.optDeg}`].model, z = (x - p.mu) / p.s, f = []; for (let q = 1; q <= REG_TUNE.optDeg; q++) f.push(z ** q); return [x, fit.predict(f)]; }
      return [x, fit.predict(x)];
    });
    const base = T.kind === 'pen' ? T.fits[0] : T.fits[T.grid.indexOf(P4_DEFAULTS.idx.spline)];
    scatterPlot(fig, { points: [
        ...train.map(i => ({ x: rx(i), y: ry(i), color: COLORS.train, shape: 'dot' })),
        ...hold.map(i => ({ x: rx(i), y: ry(i), color: COLORS.hold, shape: 'triangle' }))],
      lines: [{ pts: curve(base), color: COLORS.ink, width: 2, dash: '6 4' }, { pts: curve(T.fits[k]), color: CURVE_COLORS.spline, width: 3 }],
      vlines: T.model === 'spline' ? T.fits[k].knots.interior.map(v => ({ x: v, color: CURVE_COLORS.spline, dash: '3 4' })) : [],
      r: 2.1, opacity: 0.3, xLabel: 'Median household income ($ thousands)', yLabel: 'Life expectancy (years)', ariaLabel: 'Fitted curve at the current setting' });
    document.getElementById('p4-view-legend').innerHTML = legendHTML([{ label: 'Training', color: COLORS.train }, { label: 'Holdout counties', color: COLORS.hold, shape: 'triangle' },
      { label: T.kind === 'pen' ? 'Unregularized (λ = 0)' : 'Part 3 default (3 knots)', color: COLORS.ink, shape: 'line', dash: '6 4' }, { label: `Current: ${settingLabel(T, k)}`, color: CURVE_COLORS.spline, shape: 'line' }]);
  } else {
    const lo = 52, hi = 96;
    scatterPlot(fig, { points: [
        ...train.map(i => ({ x: ry(i), y: pred(i), color: COLORS.train, shape: 'dot' })),
        ...hold.map(i => ({ x: ry(i), y: pred(i), color: COLORS.hold, shape: 'triangle' }))],
      xDomain: [lo, hi], yDomain: [lo, hi], lines: [{ pts: [[lo, lo], [hi, hi]], color: COLORS.ink, width: 1.5, dash: '5 4' }],
      r: 2.2, opacity: 0.4, xLabel: 'Actual life expectancy (years)', yLabel: 'Predicted (years)', ariaLabel: 'Predicted against actual at the current setting' });
    document.getElementById('p4-view-legend').innerHTML = legendHTML([{ label: 'Training', color: COLORS.train }, { label: 'Holdout counties', color: COLORS.hold, shape: 'triangle' }]);
  }

  /* numbers at the current setting */
  let html = `<table class="data"><thead><tr><th>Setting</th><th>Expected in-sample error</th><th>Cross-validated error</th><th>Holdout error</th></tr></thead><tbody>
    <tr><td>Your setting: ${settingLabel(T, k)}</td><td class="num">${fmt(T.ins[k], 4)}</td><td class="num">${fmt(T.cv[k], 4)}</td><td class="num">${fmt(T.ho[k], 4)}</td></tr>
    ${shown('p4') ? `<tr class="selected"><td>Tuned by CV: ${settingLabel(T, T.best)}</td><td class="num">${fmt(T.ins[T.best], 4)}</td><td class="num${REVEAL.p4 ? ' look-here' : ''}">${fmt(T.cv[T.best], 4)}</td><td class="num">${fmt(T.ho[T.best], 4)}</td></tr>` : ''}
    </tbody></table>`;
  if (T.kind === 'pen') {
    const part3 = P4.model === 'poly' ? REG_FIT.res[`deg${REG_TUNE.optDeg}`].model.beta : REG_FIT.res.linear.model.beta;
    const f0 = T.fits[0].orig, maxdiff = Math.max(...f0.map((v, j) => Math.abs(v - part3[j])));
    html += `<p class="caption">Coefficients at your setting. Standardized: the penalty acts on these, after each input is scaled by its training mean and SD. Original scale: the same model in the units of Part 2${P4.model === 'poly' ? ' (powers of x)' : ''}.</p>
      <div class="table-wrap"><table class="data"><thead><tr><th>Term</th><th>Standardized</th><th>Original scale</th><th>Part 3 (λ = 0)</th></tr></thead><tbody>
      <tr><td>Intercept (not penalized)</td><td class="num">${fmt(T.fits[k].ybar, 4)}</td><td class="num">${fmt(T.fits[k].orig[0], 4)}</td><td class="num">${fmt(part3[0], 4)}</td></tr>
      ${T.names.map((nm, j) => `<tr><td>${nm}</td><td class="num">${Math.abs(T.fits[k].bs[j]) < 1e-12 ? '<strong>0 (removed)</strong>' : fmt(T.fits[k].bs[j], 4)}</td><td class="num">${fmt(T.fits[k].orig[j + 1], 4)}</td><td class="num">${fmt(part3[j + 1], 4)}</td></tr>`).join('')}
      </tbody></table></div>
      <p class="caption">Check: at λ = 0 the coefficients equal the Part 3 least-squares coefficients (largest difference ${maxdiff.toExponential(1)}).</p>`;
  }
  if (REG_TUNE.TF.note) html += `<p class="caption">Part 3 is set to leave-one-out, which is too slow for tuning; tuning here uses 5 folds from the same seed.</p>`;
  document.getElementById('p4-now').innerHTML = html;
  renderConstraintMap();
}

/* ---------- Constraint region on the parameter-space map (optimal polynomial) ---------- */
function renderConstraintMap() {
  const box = document.getElementById('p4-map-panel');
  const show = P4.model === 'poly';
  box.hidden = !show; if (!show) return;
  const T = REG_TUNE.poly[P4.method], k = P4.idx.poly, fit = T.fits[k], d = REG_TUNE.optDeg, info = document.getElementById('p4-map-info');
  if (d < 2) { document.getElementById('p4-map-fig').innerHTML = ''; info.textContent = 'The optimal polynomial has degree 1, so only one coefficient is penalized and there is no two-coefficient map to draw. The constraint is the interval |β1| ≤ t.'; return; }
  const A = fit.G.A, c = fit.G.c, bhat = T.fits[0].bs, bl = fit.bs;
  /* slice over the first two standardized coefficients, others held at their regularized values */
  const S = [0, 1], R = Array.from({ length: d }, (_, j) => j).filter(j => j > 1);
  const ASS = [[A[0][0], A[0][1]], [A[1][0], A[1][1]]];
  const rhs = S.map(a => c[a] - R.reduce((s, r) => s + A[a][r] * bl[r], 0));
  const center = solveSmall(ASS, rhs);
  const sliceCost = b => { let s = 0; for (let a = 0; a < 2; a++) for (let q = 0; q < 2; q++) s += (b[a] - center[a]) * ASS[a][q] * (b[q] - center[q]); return s; };
  const pt = [bl[0], bl[1]];
  const t = P4.method === 'ridge' ? Math.hypot(pt[0], pt[1]) : Math.abs(pt[0]) + Math.abs(pt[1]);
  const span = Math.max(Math.abs(center[0]), Math.abs(center[1]), 0.5) * 1.35;
  const f = chartFrame({ xDomain: [-span, span], yDomain: [-span, span], width: 520, height: 500, margin: { left: 60 }, xLabel: 'β1 (coefficient on x)', yLabel: 'β2 (coefficient on x²)', ariaLabel: 'Constraint region on the parameter map',
    hover: (x, y) => { const pen = P4.method === 'ridge' ? x * x + y * y : Math.abs(x) + Math.abs(y); return [`β1 = ${fmt(x, 3)}, β2 = ${fmt(y, 3)}`, `Error above the least-squares fit: ${fmt(sliceCost([x, y]), 4)}`, `Penalty size ${P4.method === 'ridge' ? 'β1² + β2²' : '|β1| + |β2|'} = ${fmt(pen, 3)}`, pen <= (P4.method === 'ridge' ? t * t : t) + 1e-12 ? 'Inside the allowed region' : 'Outside the allowed region']; } });
  const tr = ASS[0][0] + ASS[1][1], det = ASS[0][0] * ASS[1][1] - ASS[0][1] * ASS[1][0];
  const l1 = tr / 2 + Math.sqrt(Math.max(0, tr * tr / 4 - det)), l2 = tr / 2 - Math.sqrt(Math.max(0, tr * tr / 4 - det));
  const v1 = Math.abs(ASS[0][1]) > 1e-12 ? [l1 - ASS[1][1], ASS[0][1]] : [1, 0], nv = Math.hypot(...v1), u1 = [v1[0] / nv, v1[1] / nv], u2 = [-u1[1], u1[0]];
  const ell = delta => { let p = ''; for (let s = 0; s <= 120; s++) { const th = 2 * Math.PI * s / 120, a = Math.sqrt(delta / l1), b = Math.sqrt(delta / Math.max(l2, 1e-12));
    const x = center[0] + a * Math.cos(th) * u1[0] + b * Math.sin(th) * u2[0], y = center[1] + a * Math.cos(th) * u1[1] + b * Math.sin(th) * u2[1]; p += `${s ? 'L' : 'M'}${f.X(x).toFixed(1)},${f.Y(y).toFixed(1)}`; } return p + 'Z'; };
  const corner = Math.max(sliceCost([-span, -span]), sliceCost([span, span]), sliceCost([-span, span]), sliceCost([span, -span]));
  let body = `<defs><clipPath id="p4-clip"><rect x="${f.m.left}" y="${f.m.top}" width="${f.W - f.m.left - f.m.right}" height="${f.H - f.m.top - f.m.bottom}"/></clipPath></defs><g clip-path="url(#p4-clip)">`;
  for (let q = 1; q <= 10; q++) body += `<path d="${ell(corner * (q / 10) ** 2)}" fill="none" stroke="#33445A"/>`;
  const touch = sliceCost(pt);
  if (touch > 1e-14) body += `<path d="${ell(touch)}" fill="none" stroke="#9FB0C2" stroke-width="2"/>`;
  if (t > 1e-12) {
    body += P4.method === 'ridge'
      ? `<circle cx="${f.X(0)}" cy="${f.Y(0)}" r="${f.X(t) - f.X(0)}" fill="#E69F00" fill-opacity="0.12" stroke="#E69F00" stroke-width="2"/>`
      : `<path d="M${f.X(t)},${f.Y(0)}L${f.X(0)},${f.Y(t)}L${f.X(-t)},${f.Y(0)}L${f.X(0)},${f.Y(-t)}Z" fill="#E69F00" fill-opacity="0.12" stroke="#E69F00" stroke-width="2"/>`;
  }
  body += `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.m.top}" y2="${f.H - f.m.bottom}" stroke="#5B6E85" stroke-dasharray="2 3"/><line x1="${f.m.left}" x2="${f.W - f.m.right}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="#5B6E85" stroke-dasharray="2 3"/></g>`;
  body += `<path d="M${f.X(center[0]) - 7},${f.Y(center[1])}L${f.X(center[0]) + 7},${f.Y(center[1])}M${f.X(center[0])},${f.Y(center[1]) - 7}L${f.X(center[0])},${f.Y(center[1]) + 7}" stroke="${COLORS.ink}" stroke-width="2.5"/>`;
  body += `<circle cx="${f.X(pt[0])}" cy="${f.Y(pt[1])}" r="6" fill="#E69F00" stroke="#131C26" stroke-width="1.5"/>`;
  document.getElementById('p4-map-fig').innerHTML = f.open + f.axes + body + f.close;
  info.innerHTML = `${P4.method === 'ridge' ? 'Ridge confines (β1, β2) to a <strong>circle</strong>' : 'Lasso confines (β1, β2) to a <strong>diamond</strong>'} around zero (orange region, size t = ${fmt(t, 4)} at ${settingLabel(T, k)}). ` +
    `The cross is the unregularized solution${d > 2 ? ` for β1 and β2 with the other coefficient${d > 3 ? 's' : ''} held at ${d > 3 ? 'their' : 'its'} regularized value${d > 3 ? 's' : ''}` : ''}; the orange dot is the regularized solution, where the cost's level curves (dark ring) first touch the region. ` +
    `Raise λ and the region shrinks, pulling the dot from the cross toward zero.${P4.method === 'lasso' ? ' Because the diamond has corners on the axes, the dot often lands on a corner, which sets one coefficient exactly to zero.' : ''}`;
}

/* ---------- Summary table ---------- */
function renderP4Summary() {
  if (!shown('p4')) { document.getElementById('p4-summary').innerHTML = '<p class="muted">The tuned value for every model, and whether tuning helped, appear here after you press <strong>Show me the answer</strong> in the panel above.</p>'; return; }
  const R = REG_TUNE, d = R.optDeg, r3 = REG_FIT.res;
  const rows = [];
  const pen = (m, label, before) => ['ridge', 'lasso'].forEach(meth => {
    const T = R[m][meth]; rows.push({ model: `${label}`, what: `${meth === 'ridge' ? 'Ridge' : 'Lasso'} penalty λ`, val: fmtLam(T.grid[T.best]), before, after: T.ho[T.best], cvAfter: T.cv[T.best] });
  });
  pen('poly', `Optimal polynomial (degree ${d})`, r3[`deg${d}`].ho);
  rows.push({ model: 'Spline', what: 'Number of bend points (knots)', val: String(R.spline.grid[R.spline.best]), before: R.spline.ho[R.spline.grid.indexOf(3)], after: R.spline.ho[R.spline.best], cvAfter: R.spline.cv[R.spline.best] });
  pen('linear', 'Linear multivariate', r3.linear.ho);
  rows.push({ model: 'Regression tree', what: 'Maximum depth', val: String(R.tree.grid[R.tree.best]), before: r3.tree.ho, after: R.tree.ho[R.tree.best], cvAfter: R.tree.cv[R.tree.best] });
  const imp = rw => { const dlt = rw.after - rw.before; return Math.abs(dlt) < 5e-5 ? 'No change' : dlt < 0 ? `Yes (${fmt(dlt, 4)})` : `No (+${fmt(dlt, 4)})`; };
  /* ranking before (Part 3 CV) and after (best tuned CV per model) */
  const before = [[`deg${d}`, `Polynomial (deg ${d})`], ['spline', 'Spline'], ['linear', 'Linear multivariate'], ['tree', 'Regression tree']].map(([id, nm]) => ({ nm, cv: r3[id].cv })).sort((a, b) => a.cv - b.cv);
  const after = [
    { nm: `Polynomial (deg ${d})`, cv: Math.min(R.poly.ridge.cv[R.poly.ridge.best], R.poly.lasso.cv[R.poly.lasso.best]) },
    { nm: 'Spline', cv: R.spline.cv[R.spline.best] },
    { nm: 'Linear multivariate', cv: Math.min(R.linear.ridge.cv[R.linear.ridge.best], R.linear.lasso.cv[R.linear.lasso.best]) },
    { nm: 'Regression tree', cv: R.tree.cv[R.tree.best] }].sort((a, b) => a.cv - b.cv);
  const changed = before.map(x => x.nm).join() !== after.map(x => x.nm).join();
  document.getElementById('p4-summary').innerHTML = `<div class="table-wrap"><table class="data">
    <thead><tr><th>Model</th><th>What was tuned or regularized</th><th>Tuned value</th><th>Holdout error before</th><th>Holdout error after</th><th>Improved?</th></tr></thead>
    <tbody>${rows.map(rw => `<tr><td>${rw.model}</td><td>${rw.what}</td><td class="num">${rw.val}</td><td class="num">${fmt(rw.before, 4)}</td><td class="num">${fmt(rw.after, 4)}</td><td>${imp(rw)}</td></tr>`).join('')}</tbody></table></div>
    <p class="caption">"Before" is the Part 3 model: λ = 0, 3 bend points, or depth 4. "After" is the model refit on all training rows at the value with the lowest cross-validated error. Errors are holdout RMSE in years. A tuned λ of 0 means the penalty did not help, which is a legitimate finding.</p>
    <p><strong>Ranking by cross-validated error, ${changed ? 'changed' : 'unchanged'} by tuning.</strong> Part 3: ${before.map((x, i) => `${i + 1}. ${x.nm} (${fmt(x.cv, 4)})`).join(', ')}. After tuning: ${after.map((x, i) => `${i + 1}. ${x.nm} (${fmt(x.cv, 4)})`).join(', ')}.</p>`;
}

function logTuning() {
  const R = REG_TUNE;
  console.log(`Part 4 tuning (folds: K = ${R.TF.K}${R.TF.note ? ', 5-fold fallback' : ''}):`);
  for (const m of ['poly', 'linear']) for (const meth of ['ridge', 'lasso']) { const T = R[m][meth]; console.log(`  ${m} ${meth}: tuned λ = ${T.grid[T.best]}, CV ${T.cv[T.best].toFixed(6)}, holdout before ${T.ho[0].toFixed(6)}, after ${T.ho[T.best].toFixed(6)}; standardized coefs at tuned λ`, T.fits[T.best].bs.map(v => +v.toFixed(6))); }
  for (const m of ['spline', 'tree']) { const T = R[m]; console.log(`  ${m}: tuned ${m === 'spline' ? 'knots' : 'depth'} = ${T.grid[T.best]}, CV ${T.cv[T.best].toFixed(6)}, holdout after ${T.ho[T.best].toFixed(6)}; CV by setting`, T.cv.map(v => +v.toFixed(6))); }
}

function renderPart4All() { syncP4Controls(); renderP4Main(); renderP4Summary(); }

function renderPart4() {
  document.getElementById('p4-model').addEventListener('change', e => { P4.model = e.target.value; P4.prev = null; P4.cur = null; P4.touched = false; syncP4Controls(); renderP4Main(); });
  document.querySelectorAll('input[name="p4-method"]').forEach(el => el.addEventListener('change', () => { if (el.checked) { P4.method = el.value; syncP4Controls(); renderP4Main(); } }));
  document.getElementById('p4-slider').addEventListener('input', e => {
    const T = curTune(), i = +e.target.value; P4.idx[P4.model] = T.kind === 'pen' ? i : T.grid[i]; P4.touched = true; renderP4Main();
  });
  document.getElementById('p4-restore').addEventListener('click', e => {
    e.preventDefault(); P4.model = P4_DEFAULTS.model; P4.method = P4_DEFAULTS.method; P4.idx = Object.assign({}, P4_DEFAULTS.idx); syncP4Controls(); renderP4Main();
  });
  document.addEventListener('reg-fit-changed', () => setTimeout(refitTuning, 0));   /* let Part 3 redraw first */
  refitTuning();
}
