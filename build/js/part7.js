/* =====================================================================
   PARTS 6 AND 7 — Classification: candidates, benchmark, diagnostics
   ===================================================================== */
const CLS_SPLIT = makeSplitState({ seed: 381, share: 0.70, K: 5, loo: false, method: 'exact' });
const KNN_DEFAULT = 15, KNN_MAXK = 51;
const MODEL_COLORS = { lpm: '#F0E442', logit: '#56B4E9', probit: '#CC79A7', knn: '#E6EDF3' };
const MODEL_DASH = { lpm: '2 3', logit: null, probit: '8 4', knn: '10 3 2 3' }, MODEL_SHAPE = { lpm: 'square', logit: 'dot', probit: 'triangle', knn: 'diamond' };
const MODEL_NAMES = { lpm: 'M1 Linear probability', logit: 'M2 Logit', probit: 'M3 Probit', knn: `M4 k-nearest neighbors` };
let CLS_FIT = null;

function renderPart7Partition() {
  renderPartitionPanel({ prefix: 'p7', data: CLS, state: CLS_SPLIT, event: 'cls-split-changed', unit: 'students', fileTag: 'classification',
    plot: st => {
      const pts = [
        ...st.train.map(i => ({ x: CLS[i].admission_grade, y: CLS[i].age, color: COLORS.train, shape: 'dot', title: `Student ${i + 1} · training · admission ${fmt(CLS[i].admission_grade, 1)} · age ${CLS[i].age}` })),
        ...st.hold.map(i => ({ x: CLS[i].admission_grade, y: CLS[i].age, color: COLORS.hold, shape: 'triangle', title: `Student ${i + 1} · holdout · admission ${fmt(CLS[i].admission_grade, 1)} · age ${CLS[i].age}` })),
      ];
      scatterPlot(document.getElementById('p7-part-fig'), { points: pts, xLabel: 'Admission grade (0–200)', yLabel: 'Age at enrollment (years)', r: 2.2, opacity: 0.45, ariaLabel: 'Partition of students into training and holdout' });
      document.getElementById('p7-part-legend').innerHTML = legendHTML([
        { label: `Training (${fmtInt(st.train.length)})`, color: COLORS.train }, { label: `Holdout (${fmtInt(st.hold.length)})`, color: COLORS.hold, shape: 'triangle' }]);
    } });
}

/* ---------- Fit all four models, score in-sample, by K-fold CV and on the holdout ---------- */
function refitClassification() {
  const t0 = performance.now();
  const { train, hold, fold, Keff } = CLS_SPLIT;
  const Xtr = train.map(cX), ytr = train.map(cy), Xho = hold.map(cX), yho = hold.map(cy);
  const res = {};
  const score = (y, p) => Object.assign(confusion(y, p), { auc: auc(y, p) });
  /* M1–M3 */
  const fitters = { lpm: (X, y) => fitLPM(X, y), logit: (X, y, init) => fitGLM(X, y, 'logit', init), probit: (X, y, init) => fitGLM(X, y, 'probit', init) };
  for (const id of ['lpm', 'logit', 'probit']) {
    const m = fitters[id](Xtr, ytr), pTr = Xtr.map(m.prob), pHo = Xho.map(m.prob);
    const accs = [], aucs = [];
    for (let k = 1; k <= Keff; k++) {
      const fi = [], vi = []; train.forEach((r, i) => (fold[i] === k ? vi : fi).push(r));
      const mm = fitters[id](fi.map(cX), fi.map(cy), m.beta), pv = vi.map(i => mm.prob(cX(i)));
      accs.push(confusion(vi.map(cy), pv).acc); aucs.push(auc(vi.map(cy), pv));
    }
    res[id] = { model: m, pTr, pHo, ins: score(ytr, pTr), ho: score(yho, pHo), cvAcc: mean(accs), cvAuc: mean(aucs) };
  }
  /* M4: neighbor lists are computed once (up to KNN_MAXK) and reused for any k, here and in Part 8 */
  const knn = fitKNN(Xtr, ytr, KNN_DEFAULT, KNN_MAXK);
  const nbTr = Xtr.map(knn.neighbors), nbHo = Xho.map(knn.neighbors), cvNb = [];
  for (let k = 1; k <= Keff; k++) {
    const fi = [], vi = []; train.forEach((r, i) => (fold[i] === k ? vi : fi).push(r));
    const mm = fitKNN(fi.map(cX), fi.map(cy), KNN_DEFAULT, KNN_MAXK);
    cvNb.push({ y: vi.map(cy), nb: vi.map(i => mm.neighbors(cX(i))), model: mm });
  }
  const knnScores = kk => {
    const pTr = nbTr.map(nb => knn.probFromNb(nb, kk)), pHo = nbHo.map(nb => knn.probFromNb(nb, kk));
    const accs = [], aucs = [];
    for (const f of cvNb) { const pv = f.nb.map(nb => f.model.probFromNb(nb, kk)); accs.push(confusion(f.y, pv).acc); aucs.push(auc(f.y, pv)); }
    return { pTr, pHo, ins: score(ytr, pTr), ho: score(yho, pHo), cvAcc: mean(accs), cvAuc: mean(aucs) };
  };
  res.knn = Object.assign({ model: knn }, knnScores(KNN_DEFAULT));
  /* selection: highest cross-validated accuracy (ties go to the simpler, earlier model) */
  const ids = ['lpm', 'logit', 'probit', 'knn'];
  const best = ids.reduce((a, b) => (res[b].cvAcc > res[a].cvAcc + 1e-12 ? b : a));
  const bestAuc = ids.reduce((a, b) => (res[b].cvAuc > res[a].cvAuc + 1e-12 ? b : a));
  CLS_FIT = { res, best, bestAuc, knnScores, nbTr, nbHo, cvNb, Xtr, ytr, Xho, yho };
  document.dispatchEvent(new CustomEvent('cls-fit-changed'));
  showRefit('p7-refit', `✓ Refit all 4 models on seed ${CLS_SPLIT.seed}, ${Math.round(100 * CLS_SPLIT.share)}% training (${CLS_SPLIT.method === 'coin' ? 'coin flip' : 'exact'}), K = ${CLS_SPLIT.Keff}`, t0);
}

/* ---------- Part 6: the candidate table ---------- */
function signalText(b, d = 4) {
  const nm = ['age', 'admission', 'prev_grade', 'scholarship', 'male', 'displaced', 'daytime'];
  return `${fmt(b[0], d)}` + b.slice(1).map((v, j) => `${v < 0 ? ' − ' : ' + '}${fmt(Math.abs(v), d)}·${nm[j]}`).join('');
}
function renderPart6() {
  const r = CLS_FIT.res;
  const rows = [
    { id: 'M1', name: 'Linear probability model (LPM)', eq: `p̂ = ${signalText(r.lpm.model.beta)}`, np: 8,
      why: 'The simplest benchmark: a straight-line signal read directly as a probability. Part 5 shows dropout rates differ clearly by scholarship, gender and age, so even a linear signal should beat the 67.9% baseline.' },
    { id: 'M2', name: 'Logit', eq: `p̂ = θ(s) = 1 / (1 + e<sup>−s</sup>),  s = ${signalText(r.logit.model.beta)}`, np: `8 (converged in ${r.logit.model.iterations} iterations)`,
      why: 'Probabilities must stay between 0 and 1. The logistic curve bends the same signal into that range, flattening for very young or very old students, where Part 5 shows dropout rates level off.' },
    { id: 'M3', name: 'Probit', eq: `p̂ = Φ(s),  s = ${signalText(r.probit.model.beta)}`, np: `8 (converged in ${r.probit.model.iterations} iterations)`,
      why: 'The same idea as the logit with the standard normal curve instead. Its tails are thinner, so comparing M2 and M3 shows whether the shape of the S-curve matters for these students.' },
    { id: 'M4', name: 'k-nearest neighbors', eq: `p̂ = share of dropouts among the ${KNN_DEFAULT} training students closest to this student (inputs standardized); predict dropout if p̂ ≥ 0.5`, np: `k = ${KNN_DEFAULT}`,
      why: 'The two-input scatter in Part 5 shows dropouts concentrated among older students at many admission grades, a pattern that may depend on combinations of inputs. kNN needs no equation and can follow such local patterns.' },
  ];
  document.getElementById('p6-table').innerHTML = `<div class="table-wrap"><table class="data candidates">
    <thead><tr><th>Candidate</th><th>Model</th><th>Prediction rule (estimated on the current training partition)</th><th>Parameters or tuning setting</th><th>Why it is a candidate</th></tr></thead>
    <tbody>${rows.map(o => `<tr><td>${o.id}</td><td>${o.name}</td><td class="eq">${o.eq}</td><td>${o.np}</td><td>${o.why}</td></tr>`).join('')}</tbody></table></div>
    <p class="caption">p̂ is the predicted probability of dropout; a student is classified as a dropout when p̂ ≥ 0.5. M1, M2 and M3 share one signal s: the same seven inputs, untransformed, with age in years, admission and previous grades on the 0–200 scale, and the four 0/1 indicators. θ is the logistic function and Φ the standard normal cdf. Logit and probit are estimated by iteratively reweighted least squares, run until no coefficient changes by more than 1 part in 10<sup>10</sup>.</p>`;
}

/* ---------- Part 7: benchmark table, bars, LPM range ---------- */
function renderClsBench() {
  const r = CLS_FIT.res, ids = ['lpm', 'logit', 'probit', 'knn'];
  const pct = v => `${fmt(100 * v, 2)}%`;
  /* the Part 7 "Try this" answer repeats the holdout scores it asks about, live for the current partition */
  const tryBody = document.getElementById('p7a-scores');
  if (tryBody) {
    tryBody.innerHTML = [['logit', 'M2 Logit'], ['knn', `M4 kNN (k = ${KNN_DEFAULT})`]].map(([m, nm]) => `<tr><td>${nm}</td><td>${pct(r[m].ho.acc)}</td><td>${fmt(r[m].ho.auc, 3)}</td></tr>`).join('');
    const S = CLS_SPLIT, isDef = S.seed === S.defaults.seed && S.method === S.defaults.method && S.share === S.defaults.share && S.K === S.defaults.K;
    document.getElementById('p7a-scores-note').textContent = isDef ? 'Default partition (seed 381).' : `Current partition (seed ${S.seed}); the table updates with the partition.`;
  }
  document.getElementById('p7-bench').innerHTML = `<div class="table-wrap"><table class="data">
    <thead><tr><th rowspan="2">Candidate</th><th rowspan="2">Parameters</th><th colspan="3">Accuracy at the 50% threshold</th><th colspan="3">AUC</th></tr>
    <tr><th>In-sample</th><th class="cv-col">Cross-validated<br><span class="sub">used to choose</span></th><th>Holdout</th><th>In-sample</th><th class="cv-col">Cross-validated</th><th>Holdout</th></tr></thead>
    <tbody>${ids.map(id => { const sb = shown('p7sel') && id === CLS_FIT.best; return `<tr class="${sb ? 'selected' : ''}"><td>${MODEL_NAMES[id]}${sb ? ' <span class="badge">highest CV accuracy</span>' : ''}</td>
      <td class="num">${id === 'knn' ? `k = ${KNN_DEFAULT}` : 8}</td><td class="num">${pct(r[id].ins.acc)}</td><td class="num cv-col${sb && REVEAL.p7sel ? ' look-here' : ''}">${pct(r[id].cvAcc)}</td><td class="num">${pct(r[id].ho.acc)}</td>
      <td class="num">${fmt(r[id].ins.auc, 4)}</td><td class="num cv-col">${fmt(r[id].cvAuc, 4)}</td><td class="num">${fmt(r[id].ho.auc, 4)}</td></tr>`; }).join('')}</tbody></table></div>
    <p class="caption">Cross-validated values average the ${CLS_SPLIT.Keff} fold accuracies and the ${CLS_SPLIT.Keff} fold AUCs on the training partition. Holdout values score the ${fmtInt(CLS_SPLIT.hold.length)} holdout students. Baseline: predicting "stayed" for everyone gives ${fmt(100 * (1 - mean(CLS.map(x => x.dropout))), 1)}% accuracy.</p>`;
  const b = CLS_FIT.best, ba = CLS_FIT.bestAuc;
  const aucOrder = ids.slice().sort((x, y) => r[y].cvAuc - r[x].cvAuc), accOrder = ids.slice().sort((x, y) => r[y].cvAcc - r[x].cvAcc);
  const same = aucOrder.join() === accOrder.join();
  document.getElementById('p7-select').innerHTML = !shown('p7sel')
    ? '<strong>Your turn.</strong> Which model would you choose? Compare the highlighted <em>Cross-validated</em> accuracy column (higher is better). Then press Show me the answer.'
    : `<strong>Selected: ${MODEL_NAMES[b]}</strong>, the highest cross-validated accuracy (${pct(r[b].cvAcc)}). Its reported out-of-sample estimates: holdout accuracy ${pct(r[b].ho.acc)}, holdout AUC ${fmt(r[b].ho.auc, 4)}.<br>` +
    `Ranked by cross-validated accuracy: ${accOrder.map(id => MODEL_NAMES[id].split(' ')[0]).join(' > ')}. By cross-validated AUC: ${aucOrder.map(id => MODEL_NAMES[id].split(' ')[0]).join(' > ')}. ` +
    (same ? 'The two agree.' : `They ${ba === b ? 'agree on the winner but not the full order' : 'disagree'}, because accuracy judges one cutoff (50%) while AUC judges how well the model ranks students at every cutoff.`) + selectionNote(r, b, ids);
  const accAll = ids.flatMap(id => [r[id].ins.acc, r[id].cvAcc, r[id].ho.acc]), aucAll = ids.flatMap(id => [r[id].ins.auc, r[id].cvAuc, r[id].ho.auc]);
  const series = [{ name: 'In-sample', color: COLORS.train, pattern: 'solid' }, { name: 'Cross-validated', color: '#CC79A7', pattern: 'hatch' }, { name: 'Holdout', color: COLORS.hold, pattern: 'dots' }];
  groupedBars(document.getElementById('p7-bars-acc'), ids.map(id => ({ label: MODEL_NAMES[id].split(' ')[0], values: [r[id].ins.acc, r[id].cvAcc, r[id].ho.acc] })), series,
    { yMin: Math.floor((Math.min(...accAll, 0.679) - 0.02) * 50) / 50, yLabel: 'Accuracy', yFormat: t => `${fmt(100 * t, 0)}%`, width: 460, height: 320, margin: { left: 56 }, hline: { y: 1 - mean(CLS.map(x => x.dropout)), label: 'baseline' }, valueFormat: v => fmt(100 * v, 1), labelSize: 9.5, ariaLabel: 'Accuracy by model' });
  groupedBars(document.getElementById('p7-bars-auc'), ids.map(id => ({ label: MODEL_NAMES[id].split(' ')[0], values: [r[id].ins.auc, r[id].cvAuc, r[id].ho.auc] })), series,
    { yMin: Math.floor((Math.min(...aucAll) - 0.02) * 50) / 50, yLabel: 'AUC', width: 460, height: 320, margin: { left: 56 }, valueFormat: v => fmt(v, 2), labelSize: 9.5, ariaLabel: 'AUC by model' });
  document.getElementById('p7-bars-legend').innerHTML = legendHTML(series.map(s => ({ label: `${s.name} (${{ solid: 'solid', hatch: 'striped', dots: 'dotted' }[s.pattern]})`, color: s.color, pattern: s.pattern })).concat([{ label: 'Baseline accuracy (always "stayed")', color: '#E6EDF3', shape: 'line', dash: '5 3' }]));
  /* LPM out-of-range fitted values */
  const lp = r.lpm, lowTr = lp.pTr.filter(v => v < 0).length, hiTr = lp.pTr.filter(v => v > 1).length, lowHo = lp.pHo.filter(v => v < 0).length, hiHo = lp.pHo.filter(v => v > 1).length;
  document.getElementById('p7-lpm').innerHTML = `<table class="data"><thead><tr><th>LPM fitted values</th><th>Below 0</th><th>Above 1</th><th>Range</th></tr></thead><tbody>
    <tr><td>Training (${fmtInt(lp.pTr.length)})</td><td class="num">${lowTr}</td><td class="num">${hiTr}</td><td class="num">${fmt(Math.min(...lp.pTr), 3)} to ${fmt(Math.max(...lp.pTr), 3)}</td></tr>
    <tr><td>Holdout (${fmtInt(lp.pHo.length)})</td><td class="num">${lowHo}</td><td class="num">${hiHo}</td><td class="num">${fmt(Math.min(...lp.pHo), 3)} to ${fmt(Math.max(...lp.pHo), 3)}</td></tr></tbody></table>
    <p class="caption">Counted before the 50% cutoff: a value below 0 is still classified "stayed", and above 1 "dropout".</p>
    <div class="note warn"><strong>Why this matters</strong><ul class="note-list">
    <li>M1 is a straight line, with no floor or ceiling. Its predictions run from ${fmt(Math.min(...lp.pTr), 3)} to ${fmt(Math.max(...lp.pTr), 3)} (training) and ${fmt(Math.min(...lp.pHo), 3)} to ${fmt(Math.max(...lp.pHo), 3)} (holdout).</li>
    <li>A value below 0 or above 1 cannot be a probability. The 50% cutoff still works, so accuracy barely suffers, but these numbers cannot be read as chances of dropping out.</li>
    <li>M2 Logit and M3 Probit bend the same signal through an S-curve that always stays between 0 and 1 (training ranges ${fmt(Math.min(...r.logit.pTr), 3)} to ${fmt(Math.max(...r.logit.pTr), 3)} and ${fmt(Math.min(...r.probit.pTr), 3)} to ${fmt(Math.max(...r.probit.pTr), 3)}).</li></ul></div>`;
}

/* ---------- Confusion matrix, ROC curves and threshold slider (holdout) ----------
   Layout is size-stable while the threshold moves: fixed table columns and fixed-width number
   slots (so nothing re-wraps and the chart below never shifts), and the ROC curves are drawn once
   per fit / model choice; dragging the threshold only moves the dots. */
let p7RocKey = null;
function renderDiagnostics() {
  const r = CLS_FIT.res, thr = +document.getElementById('p7-thr').value, id = document.getElementById('p7-cm-model').value;
  const pc = v => `<span class="fx">${fmt(100 * v, 2)}%</span>`, n = v => `<span class="fxn">${v}</span>`;
  document.getElementById('p7-thr-out').textContent = `${Math.round(100 * thr)}%`;
  const yho = CLS_FIT.yho, cm = confusion(yho, r[id].pHo, thr);
  document.getElementById('p7-cm').innerHTML = `<table class="data cm cm-fixed">
    <colgroup><col style="width:24%"><col style="width:30%"><col style="width:30%"><col style="width:16%"></colgroup>
    <thead><tr><th></th><th>Predicted: stayed (0)</th><th>Predicted: dropout (1)</th><th>Total</th></tr></thead><tbody>
    <tr><th>Actual: stayed (0)</th><td class="num good">TN = ${n(cm.tn)}</td><td class="num bad">FP = ${n(cm.fp)}</td><td class="num">${n(cm.tn + cm.fp)}</td></tr>
    <tr><th>Actual: dropout (1)</th><td class="num bad">FN = ${n(cm.fn)}</td><td class="num good">TP = ${n(cm.tp)}</td><td class="num">${n(cm.fn + cm.tp)}</td></tr>
    <tr><th>Total</th><td class="num">${n(cm.tn + cm.fn)}</td><td class="num">${n(cm.fp + cm.tp)}</td><td class="num">${n(yho.length)}</td></tr></tbody></table>
    <ul class="note-list metrics">
      <li><strong>Accuracy</strong> = (TN + TP) / total = ${pc(cm.acc)}: share of all students classified correctly.</li>
      <li><strong>Sensitivity</strong> = TP / (TP + FN) = ${pc(cm.sens)}: share of actual dropouts the model catches.</li>
      <li><strong>Specificity</strong> = TN / (TN + FP) = ${pc(cm.spec)}: share of students who stayed that the model correctly leaves alone.</li></ul>`;
  const ids = ['lpm', 'logit', 'probit', 'knn'];
  const f = chartFrame({ xDomain: [0, 1], yDomain: [0, 1], width: 480, height: 460, margin: { left: 56 }, xLabel: 'False positive rate (1 − specificity)', yLabel: 'True positive rate (sensitivity)', ariaLabel: 'ROC curves' });
  /* ROC curves: redrawn only when the fit or the highlighted model changes */
  const box = document.getElementById('p7-roc');
  if (p7RocKey !== CLS_FIT.res || box.dataset.model !== id || !box.querySelector('#p7-roc-dots')) {
    let body = `<line x1="${f.X(0)}" y1="${f.Y(0)}" x2="${f.X(1)}" y2="${f.Y(1)}" stroke="#7B8CA3" stroke-dasharray="5 4"/>`;
    for (const m of ids) {
      const pts = rocCurve(yho, r[m].pHo);
      body += `<path d="${pts.map((q, i) => `${i ? 'L' : 'M'}${f.X(q[0]).toFixed(1)},${f.Y(q[1]).toFixed(1)}`).join('')}" fill="none" stroke="${MODEL_COLORS[m]}" stroke-width="${m === id ? 3 : 2}" ${MODEL_DASH[m] ? `stroke-dasharray="${MODEL_DASH[m]}"` : ''}/>`;
    }
    box.innerHTML = f.open + f.axes + body + '<g id="p7-roc-dots"></g>' + f.close;
    box.dataset.model = id; p7RocKey = CLS_FIT.res;
    document.getElementById('p7-roc-legend').innerHTML = legendHTML(ids.map(m => ({ label: `${MODEL_NAMES[m].split(' ')[0]} ${MODEL_NAMES[m].split(' ').slice(1).join(' ')} (AUC ${fmt(r[m].ho.auc, 3)})`, color: MODEL_COLORS[m], shape: 'line', dash: MODEL_DASH[m], mark: MODEL_SHAPE[m] }))
      .concat([{ label: 'Random ranking (AUC 0.5)', color: '#7B8CA3', shape: 'line', dash: '5 4' }]));
  }
  /* dots at the current threshold (the highlighted model's dot drawn last, on top) */
  let dots = '';
  for (const m of ids.filter(m => m !== id).concat([id])) {
    const c = confusion(yho, r[m].pHo, thr);
    dots += marker(MODEL_SHAPE[m], f.X(1 - c.spec), f.Y(c.sens), m === id ? 7 : 5.5, MODEL_COLORS[m], 1, `${MODEL_NAMES[m]} at ${Math.round(100 * thr)}%: FPR ${fmt(1 - c.spec, 3)}, TPR ${fmt(c.sens, 3)}`, 'stroke="#131C26" stroke-width="1.5"');
  }
  box.querySelector('#p7-roc-dots').innerHTML = dots;
}

/* ---------- Decision regions on two chosen inputs ----------
   The other five inputs are held at their training medians (the 0/1 inputs at their most
   common value), so each model's rule can be drawn on a flat map. */
function marchingSquares(grid, nx, ny, X, Y, xs, ys) {
  let d = '';
  const interp = (a, b, va, vb) => a + (b - a) * (va / (va - vb));
  for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const v = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]];
    const pts = [];
    const ex = [[0, 1, xs[i], ys[j], xs[i + 1], ys[j]], [1, 2, xs[i + 1], ys[j], xs[i + 1], ys[j + 1]], [2, 3, xs[i + 1], ys[j + 1], xs[i], ys[j + 1]], [3, 0, xs[i], ys[j + 1], xs[i], ys[j]]];
    for (const [a, b, x1, y1, x2, y2] of ex) if ((v[a] < 0) !== (v[b] < 0)) { const t = v[a] / (v[a] - v[b]); pts.push([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t]); }
    for (let k = 0; k + 1 < pts.length; k += 2) d += `M${X(pts[k][0]).toFixed(1)},${Y(pts[k][1]).toFixed(1)}L${X(pts[k + 1][0]).toFixed(1)},${Y(pts[k + 1][1]).toFixed(1)}`;
  }
  return d;
}
function renderRegions() {
  const kx = document.getElementById('p7-reg-x').value, ky = document.getElementById('p7-reg-y').value, shade = document.getElementById('p7-reg-model').value;
  const { train } = CLS_SPLIT, r = CLS_FIT.res;
  const base = CLS_IN.map((k, j) => { const v = train.map(i => CLS[i][k]); return CLS_VARS.find(x => x.key === k).type === 'Numeric' ? median(v) : (mean(v) >= 0.5 ? 1 : 0); });
  const jx = CLS_IN.indexOf(kx), jy = CLS_IN.indexOf(ky);
  const vx = train.map(i => CLS[i][kx]), vy = train.map(i => CLS[i][ky]);
  const xD = padDomain(Math.min(...vx), Math.max(...vx)), yD = padDomain(Math.min(...vy), Math.max(...vy));
  const nx = 61, ny = 61, xs = Array.from({ length: nx }, (_, i) => xD[0] + (xD[1] - xD[0]) * i / (nx - 1)), ys = Array.from({ length: ny }, (_, j) => yD[0] + (yD[1] - yD[0]) * j / (ny - 1));
  const probAt = (m, x, y) => { const row = base.slice(); row[jx] = x; row[jy] = y; return r[m].model.prob(row); };
  const grids = {};
  const want = ['lpm', 'logit', 'probit', 'knn'].filter(m => m === shade || document.getElementById(`p7-reg-show-${m}`).checked);
  for (const m of want) grids[m] = ys.map(y => xs.map(x => probAt(m, x, y) - 0.5));
  const f = chartFrame({ xDomain: xD, yDomain: yD, xLabel: CLS_VARS.find(v => v.key === kx).label, yLabel: CLS_VARS.find(v => v.key === ky).label, ariaLabel: 'Decision regions',
    hover: (x, y) => { const pr = probAt(shade, x, y); return [`${MODEL_NAMES[shade]}`, `Predicted chance of dropout: ${fmt(100 * pr, 1)}%`, `Classified as: ${pr >= 0.5 ? 'dropout' : 'not dropout'}`]; } });
  let body = `<defs><clipPath id="p7-reg-clip"><rect x="${f.m.left}" y="${f.m.top}" width="${f.W - f.m.left - f.m.right}" height="${f.H - f.m.top - f.m.bottom}"/></clipPath></defs><g clip-path="url(#p7-reg-clip)">`;
  /* background: the shaded model's predicted chance of dropout, continuous. Deeper orange = more likely to drop out,
     deeper green = more likely to stay, faint near the 50% line where the model is unsure */
  const g = grids[shade], dx = (xs[1] - xs[0]) / 2, dy = (ys[1] - ys[0]) / 2;
  body += '<g shape-rendering="crispEdges">';
  const ex = Array.from({ length: nx + 1 }, (_, i) => Math.round(f.X(xs[0] - dx + 2 * dx * i))), ey = Array.from({ length: ny + 1 }, (_, j) => Math.round(f.Y(ys[0] - dy + 2 * dy * j)));
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const d = g[j][i], c = d >= 0 ? CLASS_COLORS[1] : CLASS_COLORS[0], op = Math.min(0.85, 0.06 + 1.6 * Math.abs(d));
    const x0 = ex[i], x1 = ex[i + 1], y0 = ey[j + 1], y1 = ey[j];   /* neighbouring cells share the same rounded edge: no seams, no overlap */
    body += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="${c}" fill-opacity="${op.toFixed(3)}"/>`;
  }
  body += '</g>';
  if (document.getElementById('p7-reg-show-pts').checked) {
    const order = train.slice().sort((a, b) => CLS[a].dropout - CLS[b].dropout);
    for (const i of order) body += marker(CLASS_SHAPES[CLS[i].dropout], f.X(CLS[i][kx]), f.Y(CLS[i][ky]), 2, CLASS_COLORS[CLS[i].dropout], 0.45, '', 'stroke="#0B1118" stroke-width="0.6"');
  }
  for (const m of want) if (m !== shade || document.getElementById(`p7-reg-show-${m}`).checked) body += `<path d="${marchingSquares(grids[m], nx, ny, f.X, f.Y, xs, ys)}" fill="none" stroke="${MODEL_COLORS[m]}" stroke-width="2.5" ${MODEL_DASH[m] ? `stroke-dasharray="${MODEL_DASH[m]}"` : ''}/>`;
  body += '</g>';
  document.getElementById('p7-reg-fig').innerHTML = f.open + f.axes + body + f.close;
  const held = CLS_IN.filter((k, j) => j !== jx && j !== jy).map((k, j) => `${CLS_VARS.find(v => v.key === k).label} = ${fmt(base[CLS_IN.indexOf(k)], CLS_VARS.find(v => v.key === k).type === 'Numeric' ? 1 : 0)}`).join(', ');
  const nHeld = CLS_IN.length - 2;
  const xl = CLS_VARS.find(v => v.key === kx).label.toLowerCase(), yl = CLS_VARS.find(v => v.key === ky).label.toLowerCase();
  document.getElementById('p7-reg-cap').innerHTML =
    `<strong>How to read it:</strong> every spot on the map is an imaginary student with that ${esc(xl)} and ${esc(yl)}, and typical values for everything else. The colour is ${MODEL_NAMES[shade]}'s predicted chance that this student drops out: deeper orange = more likely to drop out, deeper green = more likely to stay, faint = close to 50/50.<br>` +
    `<strong>Lines:</strong> each checked model's decision boundary, where its prediction crosses 50%. On the orange side it calls the student a dropout, on the green side it does not.<br>` +
    `<strong>The other ${nHeld} inputs are held fixed</strong> at typical training values (${esc(held)}).<br>` +
    `<strong>Why the shapes differ:</strong> M1, M2 and M3 turn the inputs into one smooth score, so their boundaries are straight lines here. kNN looks only at the ${KNN_DEFAULT} nearest students, so its boundary bends around local clusters. A missing line means that model predicts the same class everywhere on the map.`;
  const key = `<div class="reg-key"><span>Predicted chance of dropout:</span><span class="reg-key-bar"></span><span class="reg-key-ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></span></div>`;
  const pts = document.getElementById('p7-reg-show-pts').checked ? [{ label: 'Training student who stayed', color: CLASS_COLORS[0], shape: 'dot' }, { label: 'Training student who dropped out', color: CLASS_COLORS[1], shape: 'triangle' }] : [];
  const shown = ['lpm', 'logit', 'probit', 'knn'].filter(m => document.getElementById(`p7-reg-show-${m}`).checked);
  const scoreRows = ['lpm', 'logit', 'probit', 'knn'].filter(m => m === shade || shown.includes(m)).map(m => `<tr${m === shade ? ' class="shaded"' : ''}><td>${MODEL_NAMES[m]}${m === shade ? ' <span class="muted">(shaded)</span>' : ''}</td><td class="num">${fmt(100 * r[m].ho.acc, 2)}%</td><td class="num">${fmt(r[m].ho.auc, 3)}</td></tr>`).join('');
  const scores = `<table class="data mini reg-scores"><thead><tr><th>Holdout scores (models on the map)</th><th>Accuracy</th><th>AUC</th></tr></thead><tbody>${scoreRows}</tbody></table>`;
  document.getElementById('p7-reg-legend').innerHTML = key + legendHTML(shown.map(m => ({ label: `${MODEL_NAMES[m]} boundary (50%)`, color: MODEL_COLORS[m], shape: 'line', dash: MODEL_DASH[m] })).concat(pts)) + scores;
}

function logClassification() {
  const r = CLS_FIT.res;
  console.log(`Classification models at seed ${CLS_SPLIT.seed}, ${CLS_SPLIT.method} split, training share ${CLS_SPLIT.share}, K = ${CLS_SPLIT.Keff}:`);
  for (const id of ['lpm', 'logit', 'probit']) console.log(`  ${id} coefficients${r[id].model.iterations ? ` (${r[id].model.iterations} iterations)` : ''}:`, r[id].model.beta.map(b => +b.toFixed(6)));
  console.log(`  knn: k = ${KNN_DEFAULT}, standardization means`, r.knn.model.mu.map(v => +v.toFixed(6)), 'sds', r.knn.model.sd.map(v => +v.toFixed(6)));
  console.log('  model, accuracy in-sample, CV, holdout, AUC in-sample, CV, holdout, holdout TN FP FN TP');
  for (const id of ['lpm', 'logit', 'probit', 'knn']) { const v = r[id]; console.log(`  ${id}, ${v.ins.acc.toFixed(6)}, ${v.cvAcc.toFixed(6)}, ${v.ho.acc.toFixed(6)}, ${v.ins.auc.toFixed(6)}, ${v.cvAuc.toFixed(6)}, ${v.ho.auc.toFixed(6)}, ${v.ho.tn} ${v.ho.fp} ${v.ho.fn} ${v.ho.tp}`); }
}

function renderPart7() {
  const thr = document.getElementById('p7-thr'), cmSel = document.getElementById('p7-cm-model');
  thr.addEventListener('input', renderDiagnostics); cmSel.addEventListener('change', renderDiagnostics);
  document.getElementById('p7-diag-restore').addEventListener('click', e => { e.preventDefault(); thr.value = 0.5; cmSel.value = 'logit'; renderDiagnostics(); });
  const rx_ = document.getElementById('p7-reg-x'), ry_ = document.getElementById('p7-reg-y');
  const opts = CLS_NUM.map(v => `<option value="${v.key}">${esc(v.label)}</option>`).join('');
  rx_.innerHTML = opts; ry_.innerHTML = opts; rx_.value = 'admission_grade'; ry_.value = 'age';
  ['p7-reg-x', 'p7-reg-y', 'p7-reg-model', 'p7-reg-show-pts', 'p7-reg-show-lpm', 'p7-reg-show-logit', 'p7-reg-show-probit', 'p7-reg-show-knn'].forEach(id => document.getElementById(id).addEventListener('change', renderRegions));
  document.getElementById('p7-reg-restore').addEventListener('click', e => {
    e.preventDefault(); rx_.value = 'admission_grade'; ry_.value = 'age'; document.getElementById('p7-reg-model').value = 'logit';
    ['lpm', 'logit', 'probit', 'knn'].forEach(m => { document.getElementById(`p7-reg-show-${m}`).checked = m === 'logit' || m === 'probit'; }); document.getElementById('p7-reg-show-pts').checked = false; renderRegions();
  });
  document.addEventListener('cls-split-changed', refitClassification);
  document.addEventListener('cls-fit-changed', () => { renderPart6(); renderClsBench(); renderDiagnostics(); renderRegions(); logClassification(); });
  renderPart7Partition();
}

/* Why cross-validation and the holdout can point to slightly different models */
function selectionNote(r, b, ids) {
  const pct = v => `${fmt(100 * v, 2)}%`, short = id => MODEL_NAMES[id].split(' ')[0];
  const byCv = ids.slice().sort((x, y) => r[y].cvAcc - r[x].cvAcc), second = byCv[1];
  const hoAccBest = ids.reduce((a, c) => (r[c].ho.acc > r[a].ho.acc ? c : a)), hoAucBest = ids.reduce((a, c) => (r[c].ho.auc > r[a].ho.auc ? c : a));
  const gap = 100 * (r[b].cvAcc - r[second].cvAcc), oneStudent = 100 / CLS_SPLIT.hold.length;
  const cvLine = `<li>${short(b)} has the highest cross-validated accuracy: ${pct(r[b].cvAcc)} vs ${pct(r[second].cvAcc)} for ${short(second)}, a ${fmt(gap, 2)}-point gap.</li>`;
  if (hoAccBest === b && hoAucBest === b)
    return `<div class="note"><strong>Cross-validation and the holdout agree.</strong><ul class="note-list">${cvLine}<li>${short(b)} also has the highest holdout accuracy and AUC.</li></ul></div>`;
  const accTxt = `accuracy (${pct(r[hoAccBest].ho.acc)} vs ${pct(r[b].ho.acc)})`, aucTxt = `AUC (${fmt(r[hoAucBest].ho.auc, 4)} vs ${fmt(r[b].ho.auc, 4)})`;
  const hoLine = hoAccBest === hoAucBest ? `${short(hoAccBest)} has the highest ${accTxt} and ${aucTxt}.`
    : hoAccBest === b ? `${short(b)} keeps the highest accuracy, but ${short(hoAucBest)} has the highest ${aucTxt}.`
    : hoAucBest === b ? `${short(hoAccBest)} has the highest ${accTxt}; ${short(b)} keeps the highest AUC.`
    : `${short(hoAccBest)} has the highest ${accTxt}; ${short(hoAucBest)} has the highest ${aucTxt}.`;
  const other = hoAccBest !== b ? hoAccBest : hoAucBest;
  return `<div class="note"><strong>Why ${short(b)} and not ${short(other)}?</strong><ul class="note-list">${cvLine}<li>On the holdout, ${hoLine}</li>` +
    `<li>Gaps this small are noise: one student moves holdout accuracy by ${fmt(oneStudent, 2)} points.</li>` +
    `<li>The choice stays with cross-validation.</li></ul></div>`;
}
