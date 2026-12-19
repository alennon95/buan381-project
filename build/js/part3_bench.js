/* =====================================================================
   PART 3 — Regression: estimate every model, cross-validate, benchmark
   Recomputes whenever the partition, K, or the number of knots changes.
   ===================================================================== */
const REG_IN = ['income_k', 'some_college', 'uninsured', 'unemployment', 'rural'];
const REG_SETTINGS_DEFAULT = { knots: 3, depth: 4, minLeaf: 5 };
const REG_SETTINGS = Object.assign({}, REG_SETTINGS_DEFAULT);
const NEAR_TIE = 0.01;   /* a simpler degree within 1% of the lowest CV error is preferred */
const CURVE_COLORS = { deg1: '#E69F00', deg2: '#009E73', deg3: '#CC79A7', deg4: '#E6EDF3', spline: '#F0E442' };
const CURVE_DASH = { deg1: '2 3', deg2: '9 4', deg3: '4 3', deg4: '10 3 2 3', spline: null };   /* each curve has its own line style */
const ERR_COLORS = { ins: COLORS.train, cv: '#CC79A7', ho: COLORS.hold };
const ERR_STYLE = { ins: { dash: null, shape: 'dot', pattern: 'solid' }, cv: { dash: '7 4', shape: 'square', pattern: 'hatch' }, ho: { dash: '2 3', shape: 'triangle', pattern: 'dots' } };
let REG_FIT = null, LOO_TOKEN = 0;

const ry = i => REG[i].life_exp, rx = i => REG[i].income_k, rX = i => REG_IN.map(k => REG[i][k]);

/* Model definitions: how to fit on a set of row indices and how to predict one row. */
function regModelDefs() {
  const defs = [1, 2, 3, 4].map(d => ({ id: `deg${d}`, name: `Degree ${d}`, seg: 1, ls: true,
    fit: idx => fitPoly(idx.map(rx), idx.map(ry), d), pred: (m, i) => m.predict(rx(i)), xOf: rx }));
  /* ls: false for the spline because its knots are training quantiles, so leaving a row out
     moves the knots; the leave-one-out shortcut would not be exact. */
  defs.push({ id: 'spline', name: 'Spline', seg: 2, ls: false, looSync: true,
    fit: idx => fitSpline(idx.map(rx), idx.map(ry), REG_SETTINGS.knots), pred: (m, i) => m.predict(rx(i)), xOf: rx });
  defs.push({ id: 'linear', name: 'Multivariate, linear', seg: 3, ls: true,
    fit: idx => fitLinear(idx.map(rX), idx.map(ry)), pred: (m, i) => m.predict(rX(i)), xOf: rX });
  defs.push({ id: 'tree', name: 'Multivariate, regression tree', seg: 4, ls: false,
    fit: idx => fitTree(idx.map(rX), idx.map(ry), REG_SETTINGS.depth, REG_SETTINGS.minLeaf), pred: (m, i) => m.predict(rX(i)) });
  return defs;
}

function refitRegression(opts = {}) {
  const t0 = performance.now();
  const { train, hold, fold, Keff } = REG_SPLIT, loo = Keff === train.length;
  const token = ++LOO_TOKEN, res = {};
  for (const d of regModelDefs()) {
    /* only one model's setting changed (the spline's bend points): keep the others as they are */
    if (opts.only && d.id !== opts.only && REG_FIT && REG_FIT.res[d.id]) { res[d.id] = REG_FIT.res[d.id]; continue; }
    const model = d.fit(train);
    const ins = rmse(train.map(ry), train.map(i => d.pred(model, i)));
    const ho = rmse(hold.map(ry), hold.map(i => d.pred(model, i)));
    let cv;
    if (loo && d.ls) cv = looLeastSquares(model, train, d.xOf, ry);
    else if (loo && d.looSync) {                   /* spline: refit n times (fast enough to do now) */
      let s = 0;
      for (let k = 0; k < train.length; k++) { const m = d.fit(train.filter((_, j) => j !== k)); s += Math.abs(ry(train[k]) - d.pred(m, train[k])); }
      cv = s / train.length;
    }
    else if (loo) cv = null;                       /* tree LOO is computed in the background below */
    else cv = crossValidate(train, fold, Keff, d.fit, d.pred, ry);
    res[d.id] = { def: d, model, ins, cv, ho };
  }
  REG_FIT = { res, loo, token };
  selectRegression();
  document.dispatchEvent(new CustomEvent('reg-fit-changed', { detail: { only: opts.only || null } }));
  showRefit('p3-refit', `✓ Refit ${opts.only ? 'the spline' : 'all 7 models'} on seed ${REG_SPLIT.seed}, ${Math.round(100 * REG_SPLIT.share)}% training (${REG_SPLIT.method === 'coin' ? 'coin flip' : 'exact'}), ${REG_SPLIT.loo ? 'leave-one-out' : `K = ${REG_SPLIT.Keff}`}`, t0);
  if (loo) runTreeLOO(token);
}

/* Leave-one-out for the tree has no shortcut: fit n trees, in small batches so the page stays responsive. */
function runTreeLOO(token) {
  const { train } = REG_SPLIT, d = REG_FIT.res.tree.def, n = train.length;
  let i = 0, sum = 0;
  const step = () => {
    if (token !== LOO_TOKEN) return;
    const end = Math.min(n, i + 40);
    for (; i < end; i++) {
      const idx = train.filter((_, k) => k !== i), m = d.fit(idx);
      sum += Math.abs(ry(train[i]) - d.pred(m, train[i]));
    }
    REG_FIT.res.tree.progress = i / n;
    if (i < n) { renderBenchTable(); setTimeout(step, 0); }
    else { REG_FIT.res.tree.cv = sum / n; REG_FIT.res.tree.progress = null; selectRegression(); document.dispatchEvent(new CustomEvent('reg-fit-changed')); }
  };
  setTimeout(step, 0);
}

/* Selection: optimal degree by CV error (simplest degree within 1% of the minimum),
   then the overall model with the lowest CV error among the four segments. */
function selectRegression() {
  const r = REG_FIT.res, degs = [1, 2, 3, 4];
  const minCV = Math.min(...degs.map(d => r[`deg${d}`].cv));
  const lowest = degs.find(d => r[`deg${d}`].cv === minCV);
  const opt = degs.find(d => r[`deg${d}`].cv <= minCV * (1 + NEAR_TIE));
  REG_FIT.lowestDeg = lowest; REG_FIT.optDeg = opt;
  const finalists = [`deg${opt}`, 'spline', 'linear', 'tree'].filter(id => r[id].cv != null);
  REG_FIT.best = finalists.reduce((a, b) => (r[b].cv < r[a].cv ? b : a));
}

/* ---------- Benchmark table ---------- */
function renderBenchTable() {
  const r = REG_FIT.res, el = document.getElementById('p3-bench');
  const params = id => {
    const m = r[id].model;
    if (id === 'tree') return `${m.nLeaves} leaves (max depth ${m.maxDepth})`;
    if (id === 'spline') return `${m.nParams} (${m.m} interior knot${m.m > 1 ? 's' : ''})`;
    return m.nParams;
  };
  const cvCell = id => r[id].cv != null ? fmt(r[id].cv, 4)
    : `<span class="muted">computing… ${Math.round(100 * (r[id].progress || 0))}%</span>`;
  const rows = ['deg1', 'deg2', 'deg3', 'deg4', 'spline', 'linear', 'tree'].map(id => {
    const show = shown('p3sel'), isBest = id === REG_FIT.best, isOpt = id === `deg${REG_FIT.optDeg}`;
    const cls = !show ? '' : isBest ? 'selected' : (isOpt ? 'opt' : '');
    const tag = !show ? '' : isBest ? ' <span class="badge">lowest CV overall</span>' : (isOpt ? ' <span class="badge alt">optimal degree</span>' : '');
    return `<tr class="${cls}"><td>${r[id].def.name}${tag}</td><td class="num">${params(id)}</td><td class="num">${fmt(r[id].ins, 4)}</td><td class="num cv-col${REVEAL.p3sel && (isBest || isOpt) ? ' look-here' : ''}">${cvCell(id)}</td><td class="num">${fmt(r[id].ho, 4)}</td></tr>`;
  }).join('');
  el.innerHTML = `<div class="table-wrap"><table class="data">
    <thead><tr><th>Candidate</th><th>Parameters</th><th>Expected in-sample error</th><th class="cv-col">Cross-validated error<br><span class="sub">used to choose</span></th><th>Holdout error<br><span class="sub">estimate of expected out-of-sample error</span></th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <p class="caption">All errors are RMSE in years of life expectancy. <strong>Expected in-sample error</strong>: each model fit on all training counties and scored on those same counties. <strong>Cross-validated error</strong>: the average of the ${REG_FIT.loo ? 'n leave-one-out' : `K = ${REG_SPLIT.Keff} fold`} RMSEs on the training counties, a practice estimate of out-of-sample error used to <em>choose</em>. <strong>Holdout error</strong>: each model scored on the ${fmtInt(REG_SPLIT.hold.length)} holdout counties.${REG_FIT.loo ? ' <strong>Why the cross-validated column is lower with leave-one-out:</strong> each fold holds one county, so each fold\'s RMSE is just the size of that one county\'s miss, and averaging them gives the mean absolute error. RMSE weighs large misses more heavily, so it is always at least as large. Compare cross-validated errors across models at the same K, not across different K.' : ''}</p>`;
  renderMiniBench(cvCell);
}

function renderSelectionText() {
  const r = REG_FIT.res, o = REG_FIT.optDeg, lo = REG_FIT.lowestDeg;
  if (!shown('p3sel')) {
    document.getElementById('p3-select').innerHTML = '<strong>Your turn.</strong> Which polynomial degree would you pick, and which model overall? Compare the highlighted <em>Cross-validated error</em> column (lower is better). If two are nearly tied, the simpler one wins. Then press Show me the answer.';
    return;
  }
  let t = `<strong>Optimal polynomial: degree ${o}</strong> (cross-validated error ${fmt(r[`deg${o}`].cv, 4)}).`;
  if (o !== lo) t += ` Degree ${lo} has the lowest cross-validated error (${fmt(r[`deg${lo}`].cv, 4)}), but degree ${o} is within 1% of it, so the simpler model is preferred.`;
  if (r.tree.cv == null) { document.getElementById('p3-select').innerHTML = t + ' The tree\'s leave-one-out error is still computing.'; return; }
  const b = REG_FIT.best;
  t += ` <strong>Lowest cross-validated error overall: ${r[b].def.name}</strong> (${fmt(r[b].cv, 4)}). Its holdout error, ${fmt(r[b].ho, 4)} years, is the estimate of expected out-of-sample error.`;
  document.getElementById('p3-select').innerHTML = t;
}

/* ---------- Error against polynomial degree ---------- */
function renderDegreePlot() {
  const r = REG_FIT.res, pts = key => [1, 2, 3, 4].map(d => [d, r[`deg${d}`][key]]);
  linePlot(document.getElementById('p3-degree-fig'), [
    { name: 'Expected in-sample error', color: ERR_COLORS.ins, pts: pts('ins'), shape: ERR_STYLE.ins.shape },
    { name: 'Cross-validated error', color: ERR_COLORS.cv, pts: pts('cv'), dash: ERR_STYLE.cv.dash, shape: ERR_STYLE.cv.shape },
    { name: 'Holdout error', color: ERR_COLORS.ho, pts: pts('ho'), dash: ERR_STYLE.ho.dash, shape: ERR_STYLE.ho.shape },
  ], { xDomain: [0.7, 4.3], xTicks: [1, 2, 3, 4], xLabel: 'Polynomial degree', yLabel: 'RMSE (years)', vlines: shown('p3sel') ? [{ x: REG_FIT.optDeg, color: COLORS.ink }] : [], ariaLabel: 'Errors against polynomial degree', height: 340 });
  document.getElementById('p3-degree-legend').innerHTML = legendHTML([
    { label: 'Expected in-sample error', color: ERR_COLORS.ins, shape: 'line', mark: 'dot' }, { label: 'Cross-validated error', color: ERR_COLORS.cv, shape: 'line', dash: ERR_STYLE.cv.dash, mark: 'square' },
    { label: 'Holdout error', color: ERR_COLORS.ho, shape: 'line', dash: ERR_STYLE.ho.dash, mark: 'triangle' }].concat(shown('p3sel') ? [{ label: 'Optimal degree', color: COLORS.ink, shape: 'line', dash: '3 3' }] : []));
}

/* ---------- Grouped bars: optimal polynomial, spline, two multivariate models ---------- */
function groupedBars(el, groups, series, o = {}) {
  const all = groups.flatMap(g => g.values).filter(v => v != null);
  const lo = o.yMin ?? 0, hi = Math.max(...all) + (Math.max(...all) - lo) * 0.12;
  const f = chartFrame(Object.assign({ xDomain: [0, groups.length], yDomain: [lo, hi], noXAxis: true, height: 340 }, o));
  const gw = f.X(1) - f.X(0), bw = gw * 0.75 / series.length;
  let body = '', defs = '';
  groups.forEach((g, gi) => {
    const x0 = f.X(gi) + gw * 0.125;
    g.values.forEach((v, si) => {
      if (v == null) return;
      const x = x0 + si * bw;
      const p = patternFill(series[si].color, series[si].pattern, el.id); defs += p.defs;
      body += `<rect x="${x}" y="${f.Y(v)}" width="${bw - 2}" height="${f.Y(lo) - f.Y(v)}" fill="${p.fill}"><title>${esc(g.label)}, ${esc(series[si].name)}: ${fmt(v, 4)}</title></rect>`;
      body += `<text x="${x + bw / 2 - 1}" y="${f.Y(v) - 4}" text-anchor="middle" font-size="${o.labelSize || 10.5}" fill="${COLORS.ink}">${o.valueFormat ? o.valueFormat(v) : fmt(v, 3)}</text>`;
    });
    body += `<text x="${f.X(gi + 0.5)}" y="${f.H - f.m.bottom + 17}" text-anchor="middle" font-size="12.5" fill="${COLORS.ink}">${esc(g.label)}</text>`;
  });
  if (o.hline) body += `<line x1="${f.m.left}" x2="${f.W - f.m.right}" y1="${f.Y(o.hline.y)}" y2="${f.Y(o.hline.y)}" stroke="#E6EDF3" stroke-width="1.5" stroke-dasharray="5 3"/>`;
  el.innerHTML = f.open + `<defs>${[...new Set(defs.match(/<pattern[\s\S]*?<\/pattern>/g) || [])].join('')}</defs>` + f.axes + body + f.close;
}
function renderGroupedBars() {
  const r = REG_FIT.res, o = REG_FIT.optDeg;
  const ids = [[`deg${o}`, `Polynomial (deg ${o})`], ['spline', 'Spline'], ['linear', 'Linear multivariate'], ['tree', 'Regression tree']];
  const all = ids.flatMap(([id]) => [r[id].ins, r[id].cv, r[id].ho]).filter(v => v != null);
  groupedBars(document.getElementById('p3-bars-fig'), ids.map(([id, label]) => ({ label, values: [r[id].ins, r[id].cv, r[id].ho] })),
    [{ name: 'In-sample', color: ERR_COLORS.ins, pattern: 'solid' }, { name: 'Cross-validated', color: ERR_COLORS.cv, pattern: 'hatch' }, { name: 'Holdout', color: ERR_COLORS.ho, pattern: 'dots' }],
    { yMin: Math.floor((Math.min(...all) - 0.15) * 10) / 10, yLabel: 'RMSE (years)', ariaLabel: 'Errors of the four segment models' });
  document.getElementById('p3-bars-legend').innerHTML = legendHTML([
    { label: 'Expected in-sample error (solid)', color: ERR_COLORS.ins, pattern: 'solid' }, { label: 'Cross-validated error (striped)', color: ERR_COLORS.cv, pattern: 'hatch' }, { label: 'Holdout error (dotted)', color: ERR_COLORS.ho, pattern: 'dots' }]);
}

/* ---------- Fitted curves over the scatter ---------- */
function renderCurves() {
  const r = REG_FIT.res, { train, hold } = REG_SPLIT;
  const pts = [
    ...train.map(i => ({ x: rx(i), y: ry(i), color: COLORS.train, shape: 'dot', title: `${REG[i].county}, ${REG[i].state} · training · income ${fmtVal('income_k', rx(i))} · ${fmtVal('life_exp', ry(i))}` })),
    ...hold.map(i => ({ x: rx(i), y: ry(i), color: COLORS.hold, shape: 'triangle', title: `${REG[i].county}, ${REG[i].state} · holdout · income ${fmtVal('income_k', rx(i))} · ${fmtVal('life_exp', ry(i))}` })),
  ];
  const xs = REG.map(r => r.income_k), x0 = Math.min(...xs), x1 = Math.max(...xs);
  const grid = Array.from({ length: 241 }, (_, k) => x0 + (x1 - x0) * k / 240);
  const lines = [], legend = [];
  for (const id of ['deg1', 'deg2', 'deg3', 'deg4', 'spline']) {
    document.getElementById(`p3-err-${id}`).innerHTML =
      `in-sample ${fmt(r[id].ins, 3)} · <b class="cv-num">cross-validated ${fmt(r[id].cv, 3)}</b> · holdout ${fmt(r[id].ho, 3)}`;
    const cb = document.getElementById(`p3-show-${id}`);
    if (!cb.checked) continue;
    const m = r[id].model;
    lines.push({ name: r[id].def.name, pts: grid.map(x => [x, m.predict(x)]), color: CURVE_COLORS[id], dash: CURVE_DASH[id], width: id === 'spline' ? 3.2 : 2.5 });
    legend.push({ label: id === 'spline' ? `Spline (${m.m} knots)` : `Degree ${m.d}`, color: CURVE_COLORS[id], shape: 'line', dash: CURVE_DASH[id] });
  }
  const sp = r.spline.model, showSp = document.getElementById('p3-show-spline').checked;
  const vlines = showSp ? sp.knots.interior.map(k => ({ x: k, color: CURVE_COLORS.spline, dash: '3 4' })) : [];
  const xD = padDomain(x0, x1);
  scatterPlot(document.getElementById('p3-curves-fig'), { points: pts, lines, vlines, r: 2.2, opacity: 0.35, xDomain: xD,
    xLabel: 'Median household income ($ thousands)', yLabel: 'Life expectancy (years)', ariaLabel: 'Fitted curves over the data',
    slope: { unit: 'years per $1k of income', xName: 'income', yName: 'predicted life expectancy' } });
  document.getElementById('p3-curves-legend').innerHTML = legendHTML([
    { label: 'Training', color: COLORS.train }, { label: 'Holdout counties', color: COLORS.hold, shape: 'triangle' }, ...legend,
    ...(showSp ? [{ label: 'Spline knots', color: CURVE_COLORS.spline, shape: 'line', dash: '3 4' }] : [])]);
  const pct = j => Math.round(100 * (j + 1) / (sp.m + 1));
  const ord = n => n + ((n % 100 >= 11 && n % 100 <= 13) ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th'));
  document.getElementById('p3-knot-list').innerHTML =
    `<strong>Where the bend points (knots) go:</strong> at evenly spaced percentiles of training income, so each piece of the spline covers the same number of counties. ` +
    sp.knots.interior.map((k, j) => `$${fmt(k, 1)}k is the ${ord(pct(j))} percentile (${pct(j)}% of training counties earn less)`).join('; ') +
    `. With ${sp.m + 1} pieces, each covers about ${fmtInt(Math.round(REG_SPLIT.train.length / (sp.m + 1)))} training counties. The curve's two ends are fixed at the lowest and highest training incomes ($${fmt(sp.knots.boundary[0], 1)}k and $${fmt(sp.knots.boundary[1], 1)}k); beyond them the spline is a straight line.`;
}

/* ---------- Predicted against actual for the two multivariate models ---------- */
function renderPredActual() {
  const r = REG_FIT.res, { train, hold } = REG_SPLIT;
  for (const id of ['linear', 'tree']) {
    const m = r[id].model, d = r[id].def;
    const pts = [
      ...train.map(i => ({ x: ry(i), y: d.pred(m, i), color: COLORS.train, shape: 'dot', title: `${REG[i].county}, ${REG[i].state} · training · actual ${fmt(ry(i), 1)}, predicted ${fmt(d.pred(m, i), 1)}` })),
      ...hold.map(i => ({ x: ry(i), y: d.pred(m, i), color: COLORS.hold, shape: 'triangle', title: `${REG[i].county}, ${REG[i].state} · holdout · actual ${fmt(ry(i), 1)}, predicted ${fmt(d.pred(m, i), 1)}` })),
    ];
    const lo = 52, hi = 96;
    scatterPlot(document.getElementById(`p3-pa-${id}`), { points: pts, xDomain: [lo, hi], yDomain: [lo, hi], r: 2.6, opacity: 0.4, width: 440, height: 420, margin: { left: 54 },
      lines: [{ pts: [[lo, lo], [hi, hi]], color: COLORS.ink, width: 1.5, dash: '5 4' }],
      xLabel: 'Actual life expectancy (years)', yLabel: 'Predicted (years)', ariaLabel: `Predicted against actual, ${d.name}` });
  }
}

/* ---------- Console check values ---------- */
function logRegression() {
  const r = REG_FIT.res;
  console.log(`Regression models at seed ${REG_SPLIT.seed}, ${REG_SPLIT.method} split, training share ${REG_SPLIT.share}, K = ${REG_SPLIT.Keff}, knots = ${REG_SETTINGS.knots}:`);
  for (const id of ['deg1', 'deg2', 'deg3', 'deg4', 'spline', 'linear']) console.log(`  ${id} coefficients:`, r[id].model.beta.map(b => +b.toFixed(6)));
  console.log('  degree polynomials use z = (income_k - mean)/sd with training mean', +r.deg1.model.mu.toFixed(6), 'and sd', +r.deg1.model.s.toFixed(6));
  console.log('  spline interior knots:', r.spline.model.knots.interior, 'boundary knots:', r.spline.model.knots.boundary);
  console.log('  tree leaves:', r.tree.model.nLeaves, 'root split:', REG_IN[r.tree.model.root.j], '<=', r.tree.model.root.t);
  console.log('  errors (RMSE, years): model, in-sample, cross-validated, holdout');
  for (const [id, v] of Object.entries(r)) console.log(`  ${id}, ${v.ins.toFixed(6)}, ${v.cv == null ? 'NA' : v.cv.toFixed(6)}, ${v.ho.toFixed(6)}`);
}

function renderPart3Bench() {
  const knotEl = document.getElementById('p3-knots'), knotOut = document.getElementById('p3-knots-out');
  knotEl.addEventListener('input', () => { knotOut.textContent = knotEl.value; });
  knotEl.addEventListener('change', () => { if (+knotEl.value === REG_SETTINGS.knots) return; KNOT_TOUCHED = true; REG_SETTINGS.knots = +knotEl.value; refitRegression({ only: 'spline' }); renderKnotMeter(); });
  knotEl.addEventListener('input', () => knotEl.dispatchEvent(new Event('change')));
  ['deg1', 'deg2', 'deg3', 'deg4', 'spline'].forEach(id => document.getElementById(`p3-show-${id}`).addEventListener('change', renderCurves));
  document.getElementById('p3-curves-restore').addEventListener('click', e => {
    e.preventDefault(); knotEl.value = REG_SETTINGS_DEFAULT.knots; knotOut.textContent = knotEl.value;
    ['deg1', 'deg2', 'deg3', 'deg4', 'spline'].forEach(id => { document.getElementById(`p3-show-${id}`).checked = ['deg2', 'spline'].includes(id); });   /* default: the optimal polynomial and the spline; degrees 1, 3, 4 one tick away */
    if (REG_SETTINGS.knots !== REG_SETTINGS_DEFAULT.knots) { REG_SETTINGS.knots = REG_SETTINGS_DEFAULT.knots; refitRegression(); } else renderCurves();
  });
  document.addEventListener('reg-split-changed', refitRegression);
  document.addEventListener('reg-fit-changed', e => {
    const splineOnly = e.detail && e.detail.only === 'spline';   /* bend points changed: the other models did not */
    renderBenchTable(); renderSelectionText();
    if (REG_FIT.res.tree.cv != null) { renderDegreePlot(); renderGroupedBars(); logRegression(); }
    else renderDegreePlot();
    renderCurves(); if (!splineOnly) renderPredActual();
  });
  refitRegression();
}

/* "Where to stop" readout for the bend-points slider (1 to 5), using Part 4's spline tuning,
   which fits the same folds. */
let KNOT_PREV = null, KNOT_CUR = null;
function renderKnotMeter() {
  const el = document.getElementById('p3-knot-stop');
  if (!el || !REG_TUNE) return;
  const T = REG_TUNE.spline, n = 5, sl = a => a.slice(0, n);
  const cv = sl(T.cv), best = cv.indexOf(Math.min(...cv)), k = REG_SETTINGS.knots - 1;
  if (k !== KNOT_CUR) { KNOT_PREV = KNOT_CUR; KNOT_CUR = k; }
  stopMeter(el, { ins: sl(T.ins), cv, ho: sl(T.ho) }, k, best, KNOT_PREV, v => fmt(v, 4), i => `${i + 1} bend point${i ? 's' : ''}`,
    { hidden: !shown('p3knots'), touched: KNOT_TOUCHED, highlight: REVEAL.p3knots, live: 'p3-knots-cv' });
}

/* Compact live copy of the benchmark table, pinned in Part 3's side column so it
   stays in view while the partition, K or bend points change. */
function renderMiniBench(cvCell) {
  const el = document.getElementById('p3-mini'); if (!el) return;
  const r = REG_FIT.res, S = REG_SPLIT;
  const short = { deg1: 'Degree 1', deg2: 'Degree 2', deg3: 'Degree 3', deg4: 'Degree 4', spline: 'Spline', linear: 'Linear', tree: 'Tree' };
  const rows = ['deg1', 'deg2', 'deg3', 'deg4', 'spline', 'linear', 'tree'].map(id => {
    const show = shown('p3sel'), cls = !show ? '' : id === REG_FIT.best ? 'selected' : (id === `deg${REG_FIT.optDeg}` ? 'opt' : '');
    return `<tr class="${cls}"><td>${short[id]}${show && id === REG_FIT.best ? ' ★' : ''}</td><td class="num">${fmt(r[id].ins, 3)}</td><td class="num cv-col">${r[id].cv != null ? fmt(r[id].cv, 3) : '…'}</td><td class="num">${fmt(r[id].ho, 3)}</td></tr>`;
  }).join('');
  el.innerHTML = `<h3 class="exp-head">Benchmark table (live)</h3>
    <p class="mini-set">Seed ${S.seed} · ${Math.round(100 * S.share)}% training (${S.method === 'coin' ? 'coin flip' : 'exact'}) · ${S.loo ? 'leave-one-out' : `K = ${S.K}`}</p>
    <table class="data mini"><thead><tr><th>Model</th><th>In-sample</th><th class="cv-col">Cross-val.</th><th>Holdout</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="caption">${shown('p3sel') ? '★ lowest cross-validated error (selected); grey row: optimal degree. ' : 'Which row has the lowest cross-validated error? Show me the answer is under the full table. '}RMSE in years.</p>`;
}
