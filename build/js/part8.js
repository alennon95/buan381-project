/* =====================================================================
   PART 8 — Classification: tune or regularize each model
   - M1 LPM: ridge and lasso on the squared error, λ tuned by CV.
   - M2 Logit: ridge and lasso added to the cross-entropy, λ tuned by CV.
   - M3 Probit: not applicable (see the summary table).
   - M4 kNN: number of neighbors k (1, 3, ..., 51), tuned by CV.
   Selection: highest cross-validated accuracy; ties go to the higher
   cross-validated AUC, then to more regularization. Uses the Part 7 folds.
   Runs in small batches after the page loads so the page stays responsive.
   ===================================================================== */
const K_GRID = Array.from({ length: 26 }, (_, i) => 2 * i + 1);
const P8_DEFAULTS = { model: 'lpm', method: 'ridge', idx: { lpm: 0, logit: 0, knn: KNN_DEFAULT } };
const P8 = { model: P8_DEFAULTS.model, method: P8_DEFAULTS.method, idx: Object.assign({}, P8_DEFAULTS.idx), prev: null };
let CLS_TUNE = null, P8_TOKEN = 0;

function pickBest(cvAcc, cvAuc) {
  let b = 0;
  for (let i = 1; i < cvAcc.length; i++) {
    if (cvAcc[i] > cvAcc[b] + 1e-12) b = i;
    else if (Math.abs(cvAcc[i] - cvAcc[b]) <= 1e-12 && cvAuc[i] >= cvAuc[b] - 1e-12) b = i;   /* tie: higher AUC, then more regularization */
  }
  return b;
}

/* One penalized model: full-training path plus CV, built as a list of small jobs */
function penJobs(model, method, out) {
  const { train, hold, fold, Keff } = CLS_SPLIT, Xtr = CLS_FIT.Xtr, ytr = CLS_FIT.ytr, Xho = CLS_FIT.Xho, yho = CLS_FIT.yho;
  const isLogit = model === 'logit';
  const prep = (X, y) => isLogit ? prepareLogit(X, y) : preparePenalized(X, y);
  const solve = (P, lam, init) => isLogit ? solvePenLogit(P, method, lam, init) : solvePenalized(P, method, lam, init);
  const probOf = (m, f) => isLogit ? m.prob(f) : m.predict(f);
  const Pall = prep(Xtr, ytr), grid = isLogit ? logitLambdaGrid(method, Pall) : lambdaGrid(method, Pall.G);
  const T = { kind: 'pen', model, method, grid, fits: [], ins: [], ho: [], insAuc: [], hoAuc: [], pHo: [], cvAccF: grid.map(() => []), cvAucF: grid.map(() => []),
    names: ['age', 'admission_grade', 'prev_grade', 'scholarship', 'male', 'displaced', 'daytime'] };
  out[model] = out[model] || {}; out[model][method] = T;
  const jobs = [];
  jobs.push(() => {
    let prev = null;
    for (const lam of grid) {
      const m = solve(Pall, lam, prev); prev = isLogit ? [m.b0, ...m.bs] : m.bs; T.fits.push(m);
      const pt = Xtr.map(f => probOf(m, f)), ph = Xho.map(f => probOf(m, f));
      T.ins.push(confusion(ytr, pt).acc); T.insAuc.push(auc(ytr, pt)); T.ho.push(confusion(yho, ph).acc); T.hoAuc.push(auc(yho, ph)); T.pHo.push(ph);
    }
  });
  for (let k = 1; k <= Keff; k++) jobs.push(() => {
    const fi = [], vi = []; train.forEach((r, i) => (fold[i] === k ? vi : fi).push(r));
    const P = prep(fi.map(cX), fi.map(cy)), Fv = vi.map(cX), yv = vi.map(cy);
    let prev = null;
    grid.forEach((lam, g) => {
      const m = solve(P, lam, prev); prev = isLogit ? [m.b0, ...m.bs] : m.bs;
      const pv = Fv.map(f => probOf(m, f)); T.cvAccF[g].push(confusion(yv, pv).acc); T.cvAucF[g].push(auc(yv, pv));
    });
  });
  jobs.push(() => { T.cv = T.cvAccF.map(mean); T.cvAuc = T.cvAucF.map(mean); T.best = pickBest(T.cv, T.cvAuc); });
  return jobs;
}

function knnTune() {
  const T = { kind: 'set', model: 'knn', grid: K_GRID, ins: [], ho: [], insAuc: [], hoAuc: [], cv: [], cvAuc: [], pHo: [] };
  for (const k of K_GRID) {
    const s = CLS_FIT.knnScores(k);
    T.ins.push(s.ins.acc); T.insAuc.push(s.ins.auc); T.ho.push(s.ho.acc); T.hoAuc.push(s.ho.auc); T.cv.push(s.cvAcc); T.cvAuc.push(s.cvAuc); T.pHo.push(s.pHo);
  }
  T.best = pickBest(T.cv, T.cvAuc);
  return T;
}

function refitClsTuning() {
  if (!CLS_FIT) return;
  const token = ++P8_TOKEN, out = {};
  const jobs = [...penJobs('lpm', 'ridge', out), ...penJobs('lpm', 'lasso', out), ...penJobs('logit', 'ridge', out), ...penJobs('logit', 'lasso', out)];
  CLS_TUNE = null;
  document.getElementById('p8-status').textContent = 'Tuning the models…';
  let j = 0;
  const step = () => {
    if (token !== P8_TOKEN) return;
    jobs[j++]();
    document.getElementById('p8-status').textContent = `Tuning the models… ${Math.round(100 * j / jobs.length)}%`;
    if (j < jobs.length) { setTimeout(step, 0); return; }
    out.knn = knnTune();
    CLS_TUNE = out;
    document.getElementById('p8-status').textContent = '';
    renderP8All(); logClsTuning();
  };
  setTimeout(step, 0);
}

const curT8 = () => P8.model === 'knn' ? CLS_TUNE.knn : CLS_TUNE[P8.model][P8.method];
const curK8 = () => { const T = curT8(); return T.kind === 'pen' ? P8.idx[P8.model] : T.grid.indexOf(P8.idx.knn); };
const label8 = (T, k) => T.kind === 'pen' ? `λ = ${fmtLam(T.grid[k])}` : `k = ${T.grid[k]}`;

function syncP8() {
  const T = curT8(), s = document.getElementById('p8-slider');
  document.getElementById('p8-model').value = P8.model;
  document.getElementById('p8-method-wrap').hidden = T.kind !== 'pen';
  document.querySelectorAll('input[name="p8-method"]').forEach(el => { el.checked = el.value === P8.method; });
  s.min = 0; s.max = T.grid.length - 1; s.value = curK8();
  document.getElementById('p8-slider-label').textContent = T.kind === 'pen' ? 'Penalty λ' : 'Number of neighbors k';
}

function renderP8Main() {
  const T = curT8(), k = curK8(), xs = T.grid.map((_, i) => i);
  document.getElementById('p8-rule').innerHTML = '<strong>Rule:</strong> ' + (T.kind === 'pen'
    ? `the λ with the highest cross-validated accuracy, out of 41 values (0, then 40 evenly spaced on a log scale); ties go to the higher cross-validated AUC, then to the larger λ (more regularization).${P8.method === 'lasso' ? ' Each lasso fit stops when no coefficient moves by more than 10<sup>−12</sup> (LPM) or 10<sup>−10</sup> between Newton steps (logit).' : ''}`
    : 'the k with the highest cross-validated accuracy, out of k = 1, 3, 5, …, 51 (odd, so the neighbors\' vote can never tie); ties go to the higher cross-validated AUC, then to the larger k (smoother).');
  document.getElementById('p8-slider-out').textContent = T.kind === 'pen' ? fmtLam(T.grid[k]) : String(T.grid[k]);
  const ticks = T.kind === 'pen' ? [0, 10, 20, 30, 40] : [0, 5, 10, 15, 20, 25];
  const xf = t => T.kind === 'pen' ? fmtLam(T.grid[t]) : String(T.grid[t]);
  linePlot(document.getElementById('p8-err-fig'), [
    { name: 'In-sample misclassification rate', color: COLORS.train, pts: xs.map(i => [i, 1 - T.ins[i]]), markers: false },
    { name: 'Cross-validated misclassification rate', color: COLORS.hold, pts: xs.map(i => [i, 1 - T.cv[i]]), markers: false, dash: '7 4' },
  ], { xDomain: [-0.5, T.grid.length - 0.5], xTicks: ticks, xFormat: xf, xLabel: T.kind === 'pen' ? 'λ (log scale after 0)' : 'Number of neighbors k',
       yLabel: 'Misclassification rate (1 − accuracy)', yFormat: v => `${fmt(100 * v, 0)}%`, width: 460, height: 340, margin: { left: 56 },
       vlines: (shown('p8') ? [{ x: T.best, color: COLORS.ink }] : []).concat([{ x: k, color: '#7B8CA3' }]), ariaLabel: 'Misclassification rate against the tuning value' });
  document.getElementById('p8-err-legend').innerHTML = legendHTML([
    { label: 'In-sample misclassification rate (solid)', color: COLORS.train, shape: 'line' }, { label: 'Cross-validated misclassification rate (dashed)', color: COLORS.hold, shape: 'line', dash: '7 4' },
    ].concat(shown('p8') ? [{ label: `Tuned: ${label8(T, T.best)}`, color: COLORS.ink, shape: 'line', dash: '4 3' }] : []).concat([{ label: 'Your setting', color: '#7B8CA3', shape: 'line', dash: '4 3' }]));
  const err = a => a.map(v => 1 - v);
  if (k !== P8.cur) { P8.prev = P8.cur; P8.cur = k; }
  stopMeter(document.getElementById('p8-stop'), { ins: err(T.ins), cv: err(T.cv), ho: err(T.ho) }, k, T.best, P8.prev, v => `${fmt(100 * v, 2)}%`, i => label8(T, i),
    { noun: 'misclassification rate', alt: v => `<div class="alt">accuracy ${fmt(100 * (1 - v), 2)}%</div>`, hidden: !shown('p8'), touched: P8.touched, highlight: REVEAL.p8, live: 'p8-cv-live' });
  document.getElementById('p8-err-note').innerHTML = `<strong>Two ways to read the same number.</strong> The chart and the "where to stop" box show the <strong>misclassification rate</strong>, the share of students classified wrong; lower is better. The tables show <strong>accuracy</strong> = 1 − misclassification rate; higher is better. At your setting, a cross-validated misclassification rate of ${fmt(100 * (1 - T.cv[k]), 2)}% is a cross-validated accuracy of ${fmt(100 * T.cv[k], 2)}%. Both use the 50% threshold.`;
  const pw = document.getElementById('p8-path-wrap'); pw.hidden = T.kind !== 'pen';
  if (T.kind === 'pen') {
    linePlot(document.getElementById('p8-path-fig'), T.names.map((nm, j) => ({ name: nm, color: COEF_COLORS[j % 6], pts: xs.map(i => [i, T.fits[i].bs[j]]), markers: false, dash: COEF_DASH[j % 7] })),
      { xDomain: [-0.5, T.grid.length - 0.5], xTicks: ticks, xFormat: xf, xLabel: 'λ (log scale after 0)', yLabel: 'Standardized coefficient', width: 460, height: 340, margin: { left: 56 },
        vlines: (shown('p8') ? [{ x: T.best, color: COLORS.ink }] : []).concat([{ x: k, color: '#7B8CA3' }]), ariaLabel: 'Coefficient paths' });
    document.getElementById('p8-path-legend').innerHTML = legendHTML(T.names.map((nm, j) => ({ label: nm, color: COEF_COLORS[j % 6], shape: 'line', dash: COEF_DASH[j % 7] })));
  }
  /* holdout ROC at the current setting against the Part 7 model */
  const yho = CLS_FIT.yho, baseIdx = T.kind === 'pen' ? 0 : T.grid.indexOf(KNN_DEFAULT);
  const f = chartFrame({ xDomain: [0, 1], yDomain: [0, 1], width: 440, height: 420, margin: { left: 56 }, xLabel: 'False positive rate', yLabel: 'True positive rate', ariaLabel: 'Holdout ROC at the current setting' });
  const path = pts => pts.map((q, i) => `${i ? 'L' : 'M'}${f.X(q[0]).toFixed(1)},${f.Y(q[1]).toFixed(1)}`).join('');
  document.getElementById('p8-roc').innerHTML = f.open + f.axes + `<line x1="${f.X(0)}" y1="${f.Y(0)}" x2="${f.X(1)}" y2="${f.Y(1)}" stroke="#7B8CA3" stroke-dasharray="5 4"/>` +
    `<path d="${path(rocCurve(yho, T.pHo[baseIdx]))}" fill="none" stroke="${COLORS.ink}" stroke-width="2" stroke-dasharray="6 4"/>` +
    `<path d="${path(rocCurve(yho, T.pHo[k]))}" fill="none" stroke="#E69F00" stroke-width="3"/>` + f.close;
  document.getElementById('p8-roc-legend').innerHTML = legendHTML([{ label: `Part 7 model (${T.kind === 'pen' ? 'λ = 0' : `k = ${KNN_DEFAULT}`}), AUC ${fmt(T.hoAuc[baseIdx], 3)}`, color: COLORS.ink, shape: 'line', dash: '6 4' },
    { label: `Your setting (${label8(T, k)}), AUC ${fmt(T.hoAuc[k], 3)}`, color: '#E69F00', shape: 'line' }]);
  const pct = v => `${fmt(100 * v, 2)}%`;
  const row = (cls, name, i, look) => `<tr${cls ? ` class="${cls}"` : ''}><td>${name}</td><td class="num">${pct(T.ins[i])}</td><td class="num${look ? ' look-here' : ''}">${pct(T.cv[i])}</td><td class="num">${pct(T.ho[i])}</td><td class="num">${fmt(T.insAuc[i], 4)}</td><td class="num">${fmt(T.cvAuc[i], 4)}</td><td class="num">${fmt(T.hoAuc[i], 4)}</td></tr>`;
  document.getElementById('p8-scores').innerHTML = `<p class="subhead">Scores: Part 7 model vs. your setting</p><div class="table-wrap"><table class="data p8-score-table"><thead><tr><th rowspan="2">Setting</th><th colspan="3">Accuracy (higher is better)</th><th colspan="3">AUC (higher is better)</th></tr><tr><th>In-sample</th><th>Cross-validated</th><th>Holdout (report only)</th><th>In-sample</th><th>Cross-validated</th><th>Holdout (report only)</th></tr></thead><tbody>
    ${row('muted-row', `Part 7 model: ${label8(T, baseIdx)}`, baseIdx)}
    ${row('yours', `<strong>Your setting: ${label8(T, k)}</strong>`, k)}
    ${shown('p8') ? row('selected', `Tuned by CV: ${label8(T, T.best)}`, T.best, REVEAL.p8) : ''}</tbody></table></div>
    <p class="caption">Pick the setting by the <strong>cross-validated</strong> columns. Holdout is shown so you can see whether the change carried over to new students; it never chooses.</p>`;
  let html = '';
  if (T.kind === 'pen') {
    const part7 = CLS_FIT.res[P8.model].model.beta, f0 = T.fits[0].orig, maxdiff = Math.max(...f0.map((v, j) => Math.abs(v - part7[j])));
    html += `<div class="table-wrap"><table class="data"><thead><tr><th>Term</th><th>Standardized (penalized)</th><th>Original scale</th><th>Part 7 (λ = 0)</th></tr></thead><tbody>
      <tr><td>Intercept (not penalized)</td><td class="num">${fmt(P8.model === 'logit' ? T.fits[k].b0 : T.fits[k].ybar, 4)}</td><td class="num">${fmt(T.fits[k].orig[0], 4)}</td><td class="num">${fmt(part7[0], 4)}</td></tr>
      ${T.names.map((nm, j) => `<tr><td>${nm}</td><td class="num">${Math.abs(T.fits[k].bs[j]) < 1e-12 ? '<strong>0 (removed)</strong>' : fmt(T.fits[k].bs[j], 4)}</td><td class="num">${fmt(T.fits[k].orig[j + 1], 5)}</td><td class="num">${fmt(part7[j + 1], 5)}</td></tr>`).join('')}
      </tbody></table></div><p class="caption">Check: at λ = 0 the coefficients equal the Part 7 estimates (largest difference ${maxdiff.toExponential(1)}).</p>`;
  }
  document.getElementById('p8-coefs').innerHTML = html;
}

function renderP8Summary() {
  if (!shown('p8')) { document.getElementById('p8-summary').innerHTML = '<p class="muted">The tuned value for every model, whether tuning helped, and the takeaway appear here after you press <strong>Show me the answer</strong> in the panel above.</p>'; return; }
  const R = CLS_TUNE, r7 = CLS_FIT.res, pct = v => `${fmt(100 * v, 2)}%`, rows = [];
  for (const [m, nm] of [['lpm', 'M1 Linear probability'], ['logit', 'M2 Logit']]) for (const meth of ['ridge', 'lasso']) {
    const T = R[m][meth]; rows.push({ nm, what: `${meth === 'ridge' ? 'Ridge' : 'Lasso'} penalty λ`, val: fmtLam(T.grid[T.best]), a0: r7[m].ho.acc, a1: T.ho[T.best], u0: r7[m].ho.auc, u1: T.hoAuc[T.best] });
  }
  rows.push({ nm: 'M3 Probit', na: 'Not tuned: this page\'s fitting code and the replication scripts do not include a penalized probit (R\'s glmnet could fit one; scikit-learn cannot), and the probit fits almost the same S-curve as the logit, which is regularized above. The probit is left unregularized.' });
  const K = R.knn; rows.push({ nm: 'M4 k-nearest neighbors', what: 'Number of neighbors k', val: `k = ${K.grid[K.best]}`, a0: r7.knn.ho.acc, a1: K.ho[K.best], u0: r7.knn.ho.auc, u1: K.hoAuc[K.best] });
  const imp = rw => { const d = rw.a1 - rw.a0; return Math.abs(d) < 1e-9 ? 'No change' : d > 0 ? `Yes (+${fmt(100 * d, 2)} points)` : `No (${fmt(100 * d, 2)} points)`; };
  const best = (m) => m === 'probit' ? r7.probit.cvAcc : m === 'knn' ? K.cv[K.best] : Math.max(R[m].ridge.cv[R[m].ridge.best], R[m].lasso.cv[R[m].lasso.best]);
  const ids = ['lpm', 'logit', 'probit', 'knn'];
  const before = ids.slice().sort((a, b) => r7[b].cvAcc - r7[a].cvAcc), after = ids.slice().sort((a, b) => best(b) - best(a));
  const short = id => MODEL_NAMES[id].split(' ')[0];
  document.getElementById('p8-summary').innerHTML = `<div class="table-wrap"><table class="data">
    <thead><tr><th>Model</th><th>What was tuned or regularized</th><th>Tuned value</th><th>Holdout accuracy before</th><th>Holdout accuracy after</th><th>Holdout AUC before</th><th>Holdout AUC after</th><th>Improved?</th></tr></thead>
    <tbody>${rows.map(rw => rw.na ? `<tr><td>${rw.nm}</td><td colspan="7">${rw.na}</td></tr>` :
      `<tr><td>${rw.nm}</td><td>${rw.what}</td><td class="num">${rw.val}</td><td class="num">${pct(rw.a0)}</td><td class="num">${pct(rw.a1)}</td><td class="num">${fmt(rw.u0, 4)}</td><td class="num">${fmt(rw.u1, 4)}</td><td>${imp(rw)}</td></tr>`).join('')}</tbody></table></div>
    <p class="caption"><strong>Before:</strong> the Part 7 model (λ = 0, or k = ${KNN_DEFAULT}). <strong>After:</strong> refit on all training students at the value with the highest cross-validated accuracy. <strong>Improved?</strong> compares holdout accuracy; the AUC columns show whether the ranking of students improved.</p>
    <p><strong>Ranking by cross-validated accuracy, ${before.join() === after.join() ? 'unchanged' : 'changed'} by tuning.</strong> Part 7: ${before.map(short).join(' > ')}. After tuning: ${after.map(short).join(' > ')}.</p>
    ${tuningTakeaway(R, r7)}`;
}

function logClsTuning() {
  const R = CLS_TUNE;
  console.log('Part 8 tuning (classification):');
  for (const m of ['lpm', 'logit']) for (const meth of ['ridge', 'lasso']) { const T = R[m][meth]; console.log(`  ${m} ${meth}: tuned λ = ${T.grid[T.best]}, CV accuracy ${T.cv[T.best].toFixed(6)}, CV AUC ${T.cvAuc[T.best].toFixed(6)}, holdout accuracy ${T.ho[T.best].toFixed(6)}, holdout AUC ${T.hoAuc[T.best].toFixed(6)}`); }
  const K = R.knn; console.log(`  knn: tuned k = ${K.grid[K.best]}, CV accuracy ${K.cv[K.best].toFixed(6)}, holdout accuracy ${K.ho[K.best].toFixed(6)}, holdout AUC ${K.hoAuc[K.best].toFixed(6)}`);
}

function renderP8All() { syncP8(); renderP8Main(); renderP8Summary(); }

function renderPart8() {
  document.getElementById('p8-model').addEventListener('change', e => { if (!CLS_TUNE) return; P8.model = e.target.value; P8.prev = null; P8.cur = null; P8.touched = false; syncP8(); renderP8Main(); });
  document.querySelectorAll('input[name="p8-method"]').forEach(el => el.addEventListener('change', () => { if (el.checked && CLS_TUNE) { P8.method = el.value; syncP8(); renderP8Main(); } }));
  document.getElementById('p8-slider').addEventListener('input', e => { if (!CLS_TUNE) return; const T = curT8(), i = +e.target.value; P8.idx[P8.model] = T.kind === 'pen' ? i : T.grid[i]; P8.touched = true; renderP8Main(); });
  document.getElementById('p8-restore').addEventListener('click', e => { e.preventDefault(); if (!CLS_TUNE) return; Object.assign(P8, { model: P8_DEFAULTS.model, method: P8_DEFAULTS.method, idx: Object.assign({}, P8_DEFAULTS.idx) }); syncP8(); renderP8Main(); });
  document.addEventListener('cls-fit-changed', refitClsTuning);
  refitClsTuning();
}

/* Takeaway: why the penalties barely move the LPM and the logit while k matters for kNN */
function tuningTakeaway(R, r7) {
  const pts = (a, b) => 100 * (b - a), sg = v => `${v > 0 ? '+' : v < 0 ? '−' : ''}${fmt(Math.abs(v), 2)}`;
  const pen = [];
  for (const m of ['lpm', 'logit']) for (const meth of ['ridge', 'lasso']) { const T = R[m][meth]; pen.push(pts(r7[m].ho.acc, T.ho[T.best])); }
  const lo = Math.min(...pen), hi = Math.max(...pen), K = R.knn, dk = pts(r7.knn.ho.acc, K.ho[K.best]);
  const nTr = CLS_SPLIT.train.length;
  const penWord = hi <= 0.005 ? 'barely move' : lo >= -0.005 ? 'help only a little' : 'barely move';
  return `<div class="note"><strong>Takeaway</strong><ul class="note-list">
    <li><strong>Ridge and lasso ${penWord} the LPM and the logit:</strong> holdout accuracy changes by ${sg(lo)} to ${sg(hi)} points.</li>
    <li><em>Why:</em> each model has only 8 parameters fitted on ${fmtInt(nTr)} training students (about ${fmtInt(Math.round(nTr / 8))} per parameter). The estimates are already stable, so a penalty has little variance to remove and mostly adds bias. Cross-validation picks a λ near zero.</li>
    <li><strong>kNN gains from tuning:</strong> raising k from ${KNN_DEFAULT} to ${K.grid[K.best]} changes holdout accuracy by ${sg(dk)} points (${fmt(100 * r7.knn.ho.acc, 2)}% → ${fmt(100 * K.ho[K.best], 2)}%).</li>
    <li><em>Why:</em> ${KNN_DEFAULT} neighbors is a small sample that follows local noise. Averaging ${K.grid[K.best]} smooths the boundary and lowers variance.</li>
    <li><strong>Rule of thumb:</strong> tuning pays off where a model is flexible enough to overfit.</li></ul></div>`;
}
