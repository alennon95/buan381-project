/* =====================================================================
   PART 5 — Classification: the data and its descriptive features
   ===================================================================== */
const CLS_VARS = [
  { key: 'dropout', label: 'Dropout', role: 'Output', type: 'Categorical (0/1)', units: '1 = dropped out', def: '1 if the student dropped out; 0 if they graduated or were still enrolled at the end of the normal course length' },
  { key: 'age', label: 'Age at enrollment', role: 'Input', type: 'Numeric', units: 'Years', def: 'Age when the student enrolled', d: 1 },
  { key: 'admission_grade', label: 'Admission grade', role: 'Input', type: 'Numeric', units: '0–200 scale', def: 'The admission score that got the student into the degree program, out of 200 (higher = stronger applicant). Portugal\'s national higher-education access competition ranks applicants by it; it typically combines secondary-school grades and national entrance-exam results. Known on enrollment day.', d: 1 },
  { key: 'prev_grade', label: 'Previous qualification grade', role: 'Input', type: 'Numeric', units: '0–200 scale', def: 'The final grade of the qualification the student held before enrolling (usually the secondary-school diploma), out of 200. It is the grade itself, not the admission score built partly from it.', d: 1 },
  { key: 'scholarship', label: 'Scholarship holder', role: 'Input', type: 'Categorical (0/1)', units: '1 = yes', def: 'Holds a scholarship at enrollment' },
  { key: 'male', label: 'Male', role: 'Input', type: 'Categorical (0/1)', units: '1 = male', def: 'Gender as recorded by the university (1 = male, 0 = female)' },
  { key: 'displaced', label: 'Displaced', role: 'Input', type: 'Categorical (0/1)', units: '1 = yes', def: 'Studies away from their home region' },
  { key: 'daytime', label: 'Daytime attendance', role: 'Input', type: 'Categorical (0/1)', units: '1 = daytime', def: 'Attends daytime classes (1) or evening classes (0)' },
];
const CLS_IN = CLS_VARS.filter(v => v.role === 'Input').map(v => v.key);
const CLS_NUM = CLS_VARS.filter(v => v.type === 'Numeric');
const CLASS_COLORS = { 0: '#009E73', 1: '#E69F00' }, CLASS_SHAPES = { 0: 'dot', 1: 'triangle' }, CLASS_PAT = { 0: 'solid', 1: 'hatch' }, CLASS_NAMES = { 0: 'Stayed (graduated or enrolled)', 1: 'Dropped out' };
const cy = i => CLS[i].dropout, cX = i => CLS_IN.map(k => CLS[i][k]);

function histByClass(el, key, o = {}) {
  const v0 = CLS.filter(r => r.dropout === 0).map(r => r[key]), v1 = CLS.filter(r => r.dropout === 1).map(r => r[key]);
  const all = CLS.map(r => r[key]), lo = Math.min(...all), hi = Math.max(...all), nb = o.bins || 30, w = (hi - lo) / nb;
  const share = vals => { const c = new Array(nb).fill(0); for (const v of vals) c[Math.min(nb - 1, Math.floor((v - lo) / w))]++; return c.map(x => x / vals.length); };
  const s0 = share(v0), s1 = share(v1);
  const f = chartFrame(Object.assign({ xDomain: [lo, hi], yDomain: [0, Math.max(...s0, ...s1) * 1.1] }, o, { yLabel: 'Share of the class', yFormat: t => `${fmt(100 * t, 0)}%` }));
  let body = '';
  [[s0, 0], [s1, 1]].forEach(([s, c]) => s.forEach((h, i) => {
    const xa = f.X(lo + i * w), xb = f.X(lo + (i + 1) * w);
    body += `<rect x="${xa + 0.5}" y="${f.Y(h)}" width="${Math.max(0, xb - xa - 1)}" height="${f.Y(0) - f.Y(h)}" fill="${patternFill(CLASS_COLORS[c], CLASS_PAT[c], 'p5bc').fill}" fill-opacity="${c ? 0.6 : 0.45}"><title>${CLASS_NAMES[c]}, ${fmt(lo + i * w, 1)} to ${fmt(lo + (i + 1) * w, 1)}: ${fmt(100 * h, 1)}%</title></rect>`;
  }));
  [[v0, 0], [v1, 1]].forEach(([v, c]) => { const m = mean(v); body += `<line x1="${f.X(m)}" x2="${f.X(m)}" y1="${f.m.top}" y2="${f.Y(0)}" stroke="${CLASS_COLORS[c]}" stroke-width="2.5" ${c ? 'stroke-dasharray="6 4"' : ''}/>`; });
  el.innerHTML = f.open + `<defs>${patternFill(CLASS_COLORS[1], CLASS_PAT[1], 'p5bc').defs}</defs>` + f.axes + body + f.close;
  return { m0: mean(v0), m1: mean(v1), md0: median(v0), md1: median(v1) };
}

function renderPart5() {
  const n = CLS.length, n1 = CLS.filter(r => r.dropout === 1).length, n0 = n - n1;
  document.getElementById('p5-card').innerHTML = `<dl class="card">
    <dt>Source</dt><dd>Realinho, Vieira Martins, Machado and Baptista, <em>Predict Students' Dropout and Academic Success</em>, UCI Machine Learning Repository, dataset 697 (CC BY 4.0)</dd>
    <dt>Collected</dt><dd>Compiled by the Instituto Politécnico de Portalegre (Portugal) from its internal databases under the SATDAP program; donated December 2021</dd>
    <dt>Rows</dt><dd>${fmtInt(n)} students (no missing values)</dd>
    <dt>Columns</dt><dd>${CLS_VARS.length}: 1 output and 7 inputs, all known at enrollment</dd>
    <dt>One row is</dt><dd>One student</dd>
    <dt>Removed</dt><dd>First- and second-semester course results, "Debtor" and "Tuition fees up to date": these are recorded after enrollment, so keeping them would leak the answer. Also removed: economic indicators and many-level codes (see the codebook).</dd></dl>`;
  document.getElementById('p5-vars').innerHTML = `<div class="table-wrap"><table class="data">
    <thead><tr><th>Variable</th><th>Name in data</th><th>Role</th><th>Type</th><th>Units</th><th>Definition</th></tr></thead>
    <tbody>${CLS_VARS.map(v => `<tr><td>${esc(v.label)}</td><td><code>${v.key}</code></td><td>${v.role}</td><td>${v.type}</td><td>${esc(v.units)}</td><td>${esc(v.def)}</td></tr>`).join('')}</tbody></table></div>
    <p class="caption">The four 0/1 inputs are categorical variables stored as numbers. Each has only two categories, so it enters every model as a single 0/1 indicator, which is exactly how a two-category variable is coded as indicators. Their coefficients read as "the difference between the two groups".</p>`;

  /* class balance */
  barChart(document.getElementById('p5-balance-fig'), [{ label: CLASS_NAMES[0], value: n0, color: CLASS_COLORS[0] }, { label: CLASS_NAMES[1], value: n1, color: CLASS_COLORS[1] }],
    { yLabel: 'Students', height: 300, width: 520, ariaLabel: 'Class balance' });
  document.getElementById('p5-balance').innerHTML = `<table class="data"><thead><tr><th>Class</th><th>Students</th><th>Share</th></tr></thead><tbody>
    <tr><td>Stayed (0)</td><td class="num">${fmtInt(n0)}</td><td class="num">${fmt(100 * n0 / n, 1)}%</td></tr>
    <tr><td>Dropped out (1)</td><td class="num">${fmtInt(n1)}</td><td class="num">${fmt(100 * n1 / n, 1)}%</td></tr></tbody></table>
    <p><strong>Baseline to beat:</strong> predicting "stayed" for every student is right ${fmt(100 * n0 / n, 1)}% of the time. Any model must beat ${fmt(100 * n0 / n, 1)}% accuracy to be worth using.</p>`;

  /* distribution explorer */
  const sel = document.getElementById('p5-dist-var');
  sel.innerHTML = CLS_VARS.map(v => `<option value="${v.key}">${esc(v.label)}</option>`).join(''); sel.value = 'age';
  const drawDist = () => {
    const v = CLS_VARS.find(x => x.key === sel.value), fig = document.getElementById('p5-dist-fig'), st = document.getElementById('p5-dist-stats');
    const vals = CLS.map(r => r[v.key]);
    if (v.type === 'Numeric') {
      histogram(fig, vals, { bins: 30, xLabel: `${v.label} (${v.units})`, ariaLabel: `Histogram of ${v.label}` });
      const s = summarize(vals);
      st.innerHTML = `<table class="data"><thead><tr><th>Mean</th><th>Median</th><th>Std. dev.</th><th>Minimum</th><th>Maximum</th><th>n</th></tr></thead><tbody><tr>${[s.mean, s.median, s.sd, s.min, s.max].map(x => `<td class="num">${fmt(x, 2)}</td>`).join('')}<td class="num">${fmtInt(s.n)}</td></tr></tbody></table>`;
    } else {
      const c1 = vals.filter(x => x === 1).length, c0 = vals.length - c1;
      const [l0, l1] = v.key === 'daytime' ? ['Evening (0)', 'Daytime (1)'] : v.key === 'male' ? ['Female (0)', 'Male (1)'] : v.key === 'dropout' ? ['Stayed (0)', 'Dropped out (1)'] : ['No (0)', 'Yes (1)'];
      barChart(fig, [{ label: l0, value: c0, color: '#7B8CA3' }, { label: l1, value: c1, color: '#CBD5E1' }], { yLabel: 'Students', ariaLabel: `Bar chart of ${v.label}` });
      const s = summarize(vals);
      st.innerHTML = `<table class="data"><thead><tr><th>Category</th><th>Students</th><th>Share</th></tr></thead><tbody><tr><td>${l0}</td><td class="num">${fmtInt(c0)}</td><td class="num">${fmt(100 * c0 / vals.length, 1)}%</td></tr><tr><td>${l1}</td><td class="num">${fmtInt(c1)}</td><td class="num">${fmt(100 * c1 / vals.length, 1)}%</td></tr></tbody></table>
        <p class="caption">As a 0/1 variable: mean ${fmt(s.mean, 3)} (the share of 1s), median ${fmt(s.median, 0)}, std. dev. ${fmt(s.sd, 3)}, minimum 0, maximum 1.</p>`;
    }
  };
  sel.addEventListener('change', drawDist);
  document.getElementById('p5-dist-restore').addEventListener('click', e => { e.preventDefault(); sel.value = 'age'; drawDist(); });
  drawDist();

  /* correlation matrix: output and the three numeric inputs, plus dropout rates by 0/1 input */
  const keys = ['dropout', ...CLS_NUM.map(v => v.key)];
  const cols = Object.fromEntries(keys.map(k => [k, CLS.map(r => r[k])]));
  const R = keys.map(a => keys.map(b => corr(cols[a], cols[b])));
  drawCorrMatrix(document.getElementById('p5-corr'), keys.map(k => CLS_VARS.find(v => v.key === k).label), R, {});
  const binRows = CLS_VARS.filter(v => v.type.startsWith('Categorical') && v.role === 'Input').map(v => {
    const g1 = CLS.filter(r => r[v.key] === 1), g0 = CLS.filter(r => r[v.key] === 0);
    return `<tr><td>${v.label}</td><td class="num">${fmt(100 * mean(g0.map(r => r.dropout)), 1)}%</td><td class="num">${fmt(100 * mean(g1.map(r => r.dropout)), 1)}%</td><td class="num">${fmt(corr(CLS.map(r => r[v.key]), cols.dropout), 3)}</td></tr>`;
  }).join('');
  document.getElementById('p5-binary').innerHTML = `<table class="data"><thead><tr><th>0/1 input</th><th>Dropout rate when 0</th><th>Dropout rate when 1</th><th>Correlation with dropout</th></tr></thead><tbody>${binRows}</tbody></table>`;

  /* distributions by class */
  const bsel = document.getElementById('p5-byclass-var');
  bsel.innerHTML = CLS_NUM.map(v => `<option value="${v.key}">${esc(v.label)}</option>`).join(''); bsel.value = 'age';
  const drawBy = () => {
    const v = CLS_VARS.find(x => x.key === bsel.value);
    const s = histByClass(document.getElementById('p5-byclass-fig'), v.key, { xLabel: `${v.label} (${v.units})`, ariaLabel: `${v.label} by class` });
    document.getElementById('p5-byclass-legend').innerHTML = legendHTML([{ label: `${CLASS_NAMES[0]} (solid; mean: solid line)`, color: CLASS_COLORS[0], pattern: 'solid' }, { label: `${CLASS_NAMES[1]} (striped; mean: dashed line)`, color: CLASS_COLORS[1], pattern: 'hatch' }, { label: 'Class means', color: '#CBD5E1', shape: 'line', dash: '5 3' }]);
    document.getElementById('p5-byclass-stats').innerHTML = `<table class="data"><thead><tr><th>Class</th><th>Mean</th><th>Median</th></tr></thead><tbody>
      <tr><td>${CLASS_NAMES[0]}</td><td class="num">${fmt(s.m0, 2)}</td><td class="num">${fmt(s.md0, 2)}</td></tr>
      <tr><td>${CLASS_NAMES[1]}</td><td class="num">${fmt(s.m1, 2)}</td><td class="num">${fmt(s.md1, 2)}</td></tr></tbody></table>`;
  };
  bsel.addEventListener('change', drawBy);
  document.getElementById('p5-byclass-restore').addEventListener('click', e => { e.preventDefault(); bsel.value = 'age'; drawBy(); });
  drawBy();

  /* two-input scatter colored by class */
  const xs = document.getElementById('p5-sc-x'), ys = document.getElementById('p5-sc-y');
  const opts = CLS_NUM.map(v => `<option value="${v.key}">${esc(v.label)}</option>`).join('');
  xs.innerHTML = opts; ys.innerHTML = opts; xs.value = 'admission_grade'; ys.value = 'age';
  const drawSc = () => {
    const vx = CLS_VARS.find(v => v.key === xs.value), vy = CLS_VARS.find(v => v.key === ys.value);
    const order = CLS.map((r, i) => i).sort((a, b) => CLS[a].dropout - CLS[b].dropout);   /* draw dropouts on top */
    scatterPlot(document.getElementById('p5-sc-fig'), {
      points: order.map(i => ({ x: CLS[i][vx.key], y: CLS[i][vy.key], color: CLASS_COLORS[CLS[i].dropout], shape: CLASS_SHAPES[CLS[i].dropout],
        title: `Student ${i + 1} · ${CLS[i].dropout ? 'dropped out' : 'stayed'} · ${vx.label}: ${fmt(CLS[i][vx.key], 1)} · ${vy.label}: ${fmt(CLS[i][vy.key], 1)}` })),
      r: 2.3, opacity: 0.45, xLabel: `${vx.label} (${vx.units})`, yLabel: `${vy.label} (${vy.units})`, ariaLabel: 'Two inputs colored by class' });
    document.getElementById('p5-sc-legend').innerHTML = legendHTML([{ label: CLASS_NAMES[0], color: CLASS_COLORS[0], shape: 'dot' }, { label: CLASS_NAMES[1], color: CLASS_COLORS[1], shape: 'triangle' }]);
  };
  xs.addEventListener('change', drawSc); ys.addEventListener('change', drawSc);
  document.getElementById('p5-sc-restore').addEventListener('click', e => { e.preventDefault(); xs.value = 'admission_grade'; ys.value = 'age'; drawSc(); });
  drawSc();

  console.log('Part 5 summary statistics (classification):');
  for (const v of CLS_VARS) { const s = summarize(CLS.map(r => r[v.key])); console.log(`  ${v.key}: mean ${s.mean.toFixed(6)}, median ${s.median}, sd ${s.sd.toFixed(6)}`); }
}
