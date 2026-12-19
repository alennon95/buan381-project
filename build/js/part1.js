/* =====================================================================
   PART 1 — Regression: the data and its descriptive features
   ===================================================================== */
const REG_VARS = [
  { key: 'fips', label: 'FIPS code', role: 'ID', type: 'ID', units: '—', def: '5-digit county identifier' },
  { key: 'county', label: 'County', role: 'ID', type: 'ID', units: '—', def: 'County name' },
  { key: 'state', label: 'State', role: 'ID', type: 'ID', units: '—', def: 'State postal abbreviation' },
  { key: 'region', label: 'Census region', role: 'Display only', type: 'Categorical', units: '4 levels', def: 'Northeast, Midwest, South or West; used to color plots, not a model input' },
  { key: 'life_exp', label: 'Life expectancy', role: 'Output', type: 'Numeric', units: 'Years', def: 'Average years a newborn is expected to live at current age-specific death rates', d: 2 },
  { key: 'income_k', label: 'Median household income', role: 'Input (key)', type: 'Numeric', units: '$ thousands', def: 'Income at which half of households earn more and half earn less', d: 2 },
  { key: 'some_college', label: 'Some college', role: 'Input', type: 'Numeric', units: '%', def: 'Share of adults aged 25–44 with some post-secondary education', d: 2 },
  { key: 'uninsured', label: 'Uninsured', role: 'Input', type: 'Numeric', units: '%', def: 'Share of people under 65 without health insurance', d: 2 },
  { key: 'unemployment', label: 'Unemployment rate', role: 'Input', type: 'Numeric', units: '%', def: 'Share of the civilian labor force aged 16+ that is unemployed', d: 2 },
  { key: 'rural', label: 'Rural', role: 'Input', type: 'Numeric', units: '%', def: 'Share of the population living in a rural area', d: 2 },
];
const REG_NUM = REG_VARS.filter(v => v.type === 'Numeric');
const REG_INPUTS = REG_NUM.filter(v => v.role.startsWith('Input'));
const REG_OUTPUT = 'life_exp';
const REGIONS = ['Northeast', 'Midwest', 'South', 'West'];
/* Readable value for tooltips: income as $k, proportions as percents, years with one decimal. */
function fmtVal(key, x) {
  if (key === 'income_k') return `$${fmt(x, 1)}k`;
  if (key === 'life_exp') return `${fmt(x, 1)} years`;
  return `${fmt(x, 1)}%`;
}
const varLabel = (vars, key) => { const v = vars.find(x => x.key === key); return `${v.label} (${v.units})`; };

/* Rows shown in Part 1 charts: all counties, or one Census region (exploration only; models always use all rows). */
function p1Rows() {
  const r = document.getElementById('p1-region').value;
  return r === 'All' ? REG : REG.filter(row => row.region === r);
}
function p1RegionNote() {
  const r = document.getElementById('p1-region').value;
  return r === 'All' ? `all ${fmtInt(REG.length)} counties` : `${r} only, ${fmtInt(p1Rows().length)} counties`;
}

function renderPart1() {
  /* ---- Data card ---- */
  document.getElementById('p1-card').innerHTML = `
    <dl class="card">
      <dt>Source</dt><dd>University of Wisconsin Population Health Institute, <em>County Health Rankings &amp; Roadmaps</em>, 2025 Annual Data Release (file <code>analytic_data2025_v3.csv</code>)</dd>
      <dt>Collected</dt><dd>Compiled in 2025 from federal sources: NCHS mortality files (life expectancy), Census SAIPE (income), American Community Survey 2019–2023 (some college), Census SAHIE (uninsured), BLS 2023 (unemployment), Census Bureau (% rural)</dd>
      <dt>Rows</dt><dd>${fmtInt(REG.length)} counties (after removing state and national summary rows and counties with missing values)</dd>
      <dt>Columns</dt><dd>${REG_VARS.length}: 1 output, 5 inputs, 1 display-only category, 3 identifiers</dd>
      <dt>One row is</dt><dd>One U.S. county or county-equivalent</dd>
    </dl>`;

  /* ---- Variable table ---- */
  document.getElementById('p1-vars').innerHTML = `<div class="table-wrap"><table class="data">
    <thead><tr><th>Variable</th><th>Name in data</th><th>Role</th><th>Type</th><th>Units</th><th>Definition</th></tr></thead>
    <tbody>${REG_VARS.map(v => `<tr><td>${esc(v.label)}</td><td><code>${v.key}</code></td><td>${v.role}</td><td>${v.type}</td><td>${esc(v.units)}</td><td>${esc(v.def)}</td></tr>`).join('')}</tbody>
  </table></div>`;

  /* ---- Distribution explorer ---- */
  const sel = document.getElementById('p1-dist-var'), bins = document.getElementById('p1-bins');
  sel.innerHTML = REG_VARS.filter(v => v.type !== 'ID').map(v => `<option value="${v.key}">${esc(v.label)}</option>`).join('');
  sel.value = REG_OUTPUT;
  const drawDist = () => {
    const v = REG_VARS.find(x => x.key === sel.value), fig = document.getElementById('p1-dist-fig'), st = document.getElementById('p1-dist-stats');
    document.getElementById('p1-bins-out').textContent = bins.value; bins.disabled = v.type === 'Categorical';
    if (v.type === 'Categorical') {
      const rows = p1Rows();
      const cats = REGIONS.map((r, i) => ({ label: r, value: rows.filter(row => row.region === r).length, color: COLORS.cats[i] })).filter(c => c.value > 0);
      barChart(fig, cats, { yLabel: 'Number of counties', ariaLabel: 'Bar chart of counties by region' });
      st.innerHTML = `<table class="data"><thead><tr><th>Region</th><th>Counties</th><th>Share</th></tr></thead><tbody>${cats.map(c => `<tr><td>${c.label}</td><td class="num">${fmtInt(c.value)}</td><td class="num">${fmt(100 * c.value / rows.length, 1)}%</td></tr>`).join('')}</tbody></table>`;
    } else {
      const vals = p1Rows().map(r => r[v.key]), s = summarize(vals);
      histogram(fig, vals, { bins: +bins.value, xLabel: `${v.label} (${v.units})`, ariaLabel: `Histogram of ${v.label}` });
      st.innerHTML = `<table class="data"><thead><tr><th>Mean</th><th>Median</th><th>Std. dev.</th><th>Minimum</th><th>Maximum</th><th>n</th></tr></thead>
        <tbody><tr>${[s.mean, s.median, s.sd, s.min, s.max].map(x => `<td class="num">${fmt(x, v.d)}</td>`).join('')}<td class="num">${fmtInt(s.n)}</td></tr></tbody></table>`;
    }
  };
  sel.addEventListener('change', drawDist); bins.addEventListener('input', drawDist);
  document.getElementById('p1-dist-restore').addEventListener('click', e => { e.preventDefault(); sel.value = REG_OUTPUT; bins.value = 30; drawDist(); });
  drawDist();

  /* ---- Correlation matrix ----
     The key input is chosen once, from all counties. The matrix itself redraws for the region shown. */
  const keys = REG_NUM.map(v => v.key);
  const corrMat = rows => { const c = Object.fromEntries(keys.map(k => [k, rows.map(r => r[k])])); return keys.map(a => keys.map(b => corr(c[a], c[b]))); };
  const R = corrMat(REG);
  const yIdx = keys.indexOf(REG_OUTPUT);
  let keyInput = null, best = -1;
  keys.forEach((k, i) => { if (k !== REG_OUTPUT && Math.abs(R[yIdx][i]) > best) { best = Math.abs(R[yIdx][i]); keyInput = k; } });
  window.REG_KEY_INPUT = keyInput;
  const kv = REG_VARS.find(v => v.key === keyInput);
  const drawCorr = () => {
    const Rs = corrMat(p1Rows());
    drawCorrMatrix(document.getElementById('p1-corr'), keys.map(k => REG_VARS.find(v => v.key === k).label), Rs, { highlight: [yIdx, keys.indexOf(keyInput)] });
    document.getElementById('p1-corr-n').textContent = `Showing ${p1RegionNote()}.`;
  };
  document.getElementById('p1-key').innerHTML =
    `<strong>Key input: ${esc(kv.label)}.</strong> Across all ${fmtInt(REG.length)} counties, it has the highest correlation with life expectancy in absolute value (r = ${fmt(R[yIdx][keys.indexOf(keyInput)], 3)}), so it is marked with a heavy outline in the matrix. The two bivariate segments in Part 2 (the polynomials and the spline) use this one input.`;

  /* ---- Input-versus-output scatter ---- */
  const xs = document.getElementById('p1-sc-x'), byRegion = document.getElementById('p1-sc-color');
  xs.innerHTML = REG_INPUTS.map(v => `<option value="${v.key}">${esc(v.label)}</option>`).join('');
  xs.value = keyInput;
  const drawSc = () => {
    const v = REG_VARS.find(x => x.key === xs.value), col = byRegion.checked;
    const rows = p1Rows();
    const pts = rows.map(r => ({ x: r[v.key], y: r[REG_OUTPUT],
      color: col ? COLORS.cats[REGIONS.indexOf(r.region)] : COLORS.bar, shape: col ? COLORS.catShapes[REGIONS.indexOf(r.region)] : 'dot',
      title: `${r.county}, ${r.state} (${r.region}) · ${v.label}: ${fmtVal(v.key, r[v.key])} · Life expectancy: ${fmtVal('life_exp', r.life_exp)}` }));
    scatterPlot(document.getElementById('p1-sc-fig'), { points: pts, xLabel: `${v.label} (${v.units})`, yLabel: 'Life expectancy (years)', r: 2.4, opacity: 0.5, ariaLabel: `Scatter of life expectancy against ${v.label}` });
    document.getElementById('p1-sc-legend').innerHTML = col ? legendHTML(REGIONS.map((r, i) => ({ label: r, color: COLORS.cats[i], shape: COLORS.catShapes[i] }))) : '';
    document.getElementById('p1-sc-r').textContent = `Correlation with life expectancy (${p1RegionNote()}): r = ${fmt(corr(rows.map(r => r[v.key]), rows.map(r => r.life_exp)), 3)}`;
  };
  xs.addEventListener('change', drawSc); byRegion.addEventListener('change', drawSc);
  document.getElementById('p1-sc-restore').addEventListener('click', e => { e.preventDefault(); xs.value = keyInput; byRegion.checked = false; drawSc(); });
  drawSc();
  drawCorr();

  /* ---- Region filter for the Part 1 charts ---- */
  const regSel = document.getElementById('p1-region');
  const redrawAll = () => { drawDist(); drawCorr(); drawSc(); };
  regSel.addEventListener('change', redrawAll);
  document.getElementById('p1-region-restore').addEventListener('click', e => { e.preventDefault(); regSel.value = 'All'; redrawAll(); });

  /* ---- Console check values ---- */
  console.log('Part 1 summary statistics (regression):');
  console.table(Object.fromEntries(REG_NUM.map(v => { const s = summarize(REG.map(r => r[v.key])); return [v.key, { mean: +s.mean.toFixed(6), median: +s.median.toFixed(6), sd: +s.sd.toFixed(6) }]; })));
  console.log('Key input:', keyInput, 'r =', R[yIdx][keys.indexOf(keyInput)].toFixed(6));
}

/* Correlation matrix as a colored grid with values in the cells.
   Positive = sky blue, negative = orange (Okabe-Ito; digits are printed, so colour is not the only cue). */
/* dark or light digits, whichever contrasts more with the cell */
function corrText(rgb) {
  const c = rgb.match(/\d+/g).map(v => { v = v / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
  const Lc = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  return (Lc + 0.05) / (0.0062 + 0.05) > (0.836 + 0.05) / (Lc + 0.05) ? '#0B1117' : '#E6EDF3';
}
function drawCorrMatrix(el, labels, R, o = {}) {
  const n = labels.length, cell = 74, left = 215, top = 12, W = left + n * cell + 10, H = top + n * cell + 112;
  const colorFor = r => {
    const a = Math.min(1, Math.abs(r));
    const base = r >= 0 ? [86, 180, 233] : [230, 159, 0], card = [19, 28, 38];   /* sky blue positive, orange negative */
    const mix = k => Math.round(card[k] + (base[k] - card[k]) * a);
    return `rgb(${mix(0)},${mix(1)},${mix(2)})`;
  };
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Correlation matrix" xmlns="http://www.w3.org/2000/svg">`;
  for (let i = 0; i < n; i++) {
    s += `<text x="${left - 8}" y="${top + i * cell + cell / 2 + 4}" text-anchor="end" font-size="13" fill="${COLORS.ink}">${esc(labels[i])}</text>`;
    s += `<text transform="translate(${left + i * cell + cell / 2},${top + n * cell + 10}) rotate(35)" font-size="13" fill="${COLORS.ink}">${esc(labels[i])}</text>`;
    for (let j = 0; j < n; j++) {
      const r = R[i][j], x = left + j * cell, y = top + i * cell;
      s += `<rect x="${x}" y="${y}" width="${cell - 2}" height="${cell - 2}" fill="${colorFor(r)}" rx="3"><title>${esc(labels[i])} × ${esc(labels[j])}: ${fmt(r, 3)}</title></rect>`;
      s += `<text x="${x + cell / 2 - 1}" y="${y + cell / 2 + 5}" text-anchor="middle" font-size="14" font-weight="600" fill="${corrText(colorFor(r))}">${fmt(r, 2)}</text>`;
    }
  }
  if (o.highlight) {
    const [a, b] = o.highlight;
    for (const [i, j] of [[a, b], [b, a]]) s += `<rect x="${left + j * cell - 1}" y="${top + i * cell - 1}" width="${cell}" height="${cell}" fill="none" stroke="${COLORS.ink}" stroke-width="3.5" rx="4"/>`;
  }
  el.innerHTML = s + '</svg>';
}
