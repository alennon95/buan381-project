/* =====================================================================
   SHARED TOOLS — used by every panel on the page
   ===================================================================== */

/* ---------- Seeded random numbers ----------
   mulberry32: a small, fast generator. The same seed always gives the same
   sequence, so the same seed always gives the same partition and folds. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* Fisher–Yates shuffle driven by a seeded generator. */
function shuffle(arr, rng) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = a[i]; a[i] = a[j]; a[j] = tmp;
  }
  return a;
}

/* ---------- Partition rows into training and holdout ----------
   method 'exact': shuffle row positions 0..n-1 with the seed; the first
     round(share*n) become training, so the training count is always the same.
   method 'coin': each row, in order, draws one uniform number u from the
     seeded generator and goes to training if u < share, like a weighted coin
     flip. The training share is `share` on average but varies with the seed.
   Both lists are returned sorted. */
function partitionRows(n, share, seed, method = 'exact') {
  const rng = mulberry32(seed);
  if (method === 'coin') {
    const train = [], hold = [];
    for (let i = 0; i < n; i++) (rng() < share ? train : hold).push(i);
    return { train, hold };
  }
  const perm = shuffle([...Array(n).keys()], rng);
  const nTrain = Math.round(share * n);
  const train = perm.slice(0, nTrain).sort((a, b) => a - b);
  const hold = perm.slice(nTrain).sort((a, b) => a - b);
  return { train, hold };
}

/* ---------- Assign training rows to K folds ----------
   A second generator (seed + 1) shuffles the training rows; the row in
   shuffled position p goes to fold (p mod K) + 1. Returns an array of fold
   numbers 1..K aligned with `train`. K = train.length gives leave-one-out. */
function assignFolds(train, K, seed) {
  const order = shuffle([...Array(train.length).keys()], mulberry32(seed + 1));
  const fold = new Array(train.length);
  order.forEach((pos, p) => { fold[pos] = (p % K) + 1; });
  return fold;
}

/* ---------- Standardize with training statistics only ---------- */
function trainingStats(rows, keys) {
  const s = {};
  keys.forEach(k => {
    const v = rows.map(r => r[k]);
    s[k] = { mean: mean(v), sd: sd(v) };
  });
  return s;
}
function standardize(rows, keys, stats) {
  return rows.map(r => keys.map(k => (r[k] - stats[k].mean) / stats[k].sd));
}

/* ---------- Descriptive statistics ---------- */
function mean(v) { let s = 0; for (const x of v) s += x; return s / v.length; }
function median(v) {
  const a = v.slice().sort((x, y) => x - y), m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}
function sd(v) {             /* sample standard deviation (n - 1) */
  const m = mean(v); let s = 0; for (const x of v) s += (x - m) * (x - m);
  return Math.sqrt(s / (v.length - 1));
}
function corr(a, b) {
  const ma = mean(a), mb = mean(b); let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) {
    const da = a[i] - ma, db = b[i] - mb; sab += da * db; saa += da * da; sbb += db * db;
  }
  return sab / Math.sqrt(saa * sbb);
}
function summarize(v) {
  return { n: v.length, mean: mean(v), median: median(v), sd: sd(v),
           min: Math.min(...v), max: Math.max(...v) };
}

/* ---------- Formatting ---------- */
const NUM_FORMATS = {};   /* one formatter per number of decimals: same output as toLocaleString, much faster */
function fmt(x, d = 3) {
  if (x === null || x === undefined || Number.isNaN(x)) return '—';
  const nf = NUM_FORMATS[d] || (NUM_FORMATS[d] = new Intl.NumberFormat('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }));
  return nf.format(Number(x));
}
const INT_FORMAT = new Intl.NumberFormat('en-US');
function fmtInt(x) { return INT_FORMAT.format(Number(x)); }
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

/* ---------- Download a CSV file (works offline from a local file) ---------- */
function downloadCSV(filename, header, rows) {
  const text = [header.join(','), ...rows.map(r => r.join(','))].join('\n');
  const blob = new Blob([text], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/* =====================================================================
   SVG CHART HELPERS
   Every chart is drawn as an SVG string and placed into a container.
   ===================================================================== */
const COLORS = {
  /* Okabe-Ito colour-blind-safe palette, on a dark canvas. Sky blue and vermilion are the
     project guide's "blue" and "red" (training/holdout, in-sample/cross-validated); every
     series also has its own dash pattern or marker shape, so no chart relies on colour alone. */
  train: '#56B4E9', hold: '#D55E00', ink: '#E6EDF3', muted: '#9FB0C2',
  grid: '#1E2A38', axis: '#5E7189', paper: '#131C26', accent: '#56B4E9', bar: '#7B8CA3',
  mean: '#56B4E9', median: '#E69F00',
  cats: ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#CC79A7', '#D55E00'],
  catShapes: ['dot', 'triangle', 'square', 'diamond', 'dot', 'triangle'],
};

function niceTicks(lo, hi, count = 5) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const span = hi - lo, raw = span / count, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= count + 1) || 10 * mag;
  const start = Math.ceil(lo / step - 1e-9) * step, ticks = [];
  for (let t = start; t <= hi + 1e-9 * step; t += step) ticks.push(+t.toFixed(10));
  return { ticks, step };
}
function tickLabel(t, step) {
  /* enough decimals to show the step exactly (e.g. 2.5 → 1 decimal, 0.25 → 2) */
  let d = 0; while (d < 4 && Math.abs(step * 10 ** d - Math.round(step * 10 ** d)) > 1e-9) d++;
  return fmt(t, d);
}

/* Build a frame with scales, gridlines and axes. Returns helpers and the SVG pieces. */
function chartFrame(o) {
  const W = o.width || 640, H = o.height || 400;
  const m = Object.assign({ top: 16, right: 16, bottom: 48, left: 60 }, o.margin || {});
  const [x0, x1] = o.xDomain, [y0, y1] = o.yDomain;
  const X = v => m.left + (v - x0) / (x1 - x0) * (W - m.left - m.right);
  const Y = v => H - m.bottom - (v - y0) / (y1 - y0) * (H - m.top - m.bottom);
  let g = '';
  if (!o.noXAxis) {
    const xt = o.xTicks ? { ticks: o.xTicks, step: 1 } : niceTicks(x0, x1, o.xTickCount || 6);
    for (const t of xt.ticks) {
      if (t < x0 - 1e-9 || t > x1 + 1e-9) continue;
      g += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.top}" y2="${H - m.bottom}" stroke="${COLORS.grid}"/>`;
      g += `<text x="${X(t)}" y="${H - m.bottom + 16}" text-anchor="middle" font-size="12" fill="${COLORS.muted}">${o.xFormat ? o.xFormat(t) : tickLabel(t, xt.step)}</text>`;
    }
  }
  const yt = niceTicks(y0, y1, o.yTickCount || 5);
  for (const t of yt.ticks) {
    if (t < y0 - 1e-9 || t > y1 + 1e-9) continue;
    g += `<line x1="${m.left}" x2="${W - m.right}" y1="${Y(t)}" y2="${Y(t)}" stroke="${COLORS.grid}"/>`;
    g += `<text x="${m.left - 8}" y="${Y(t) + 4}" text-anchor="end" font-size="12" fill="${COLORS.muted}">${o.yFormat ? o.yFormat(t) : tickLabel(t, yt.step)}</text>`;
  }
  g += `<line x1="${m.left}" x2="${W - m.right}" y1="${H - m.bottom}" y2="${H - m.bottom}" stroke="${COLORS.axis}"/>`;
  g += `<line x1="${m.left}" x2="${m.left}" y1="${m.top}" y2="${H - m.bottom}" stroke="${COLORS.axis}"/>`;
  if (o.xLabel) g += `<text x="${(m.left + W - m.right) / 2}" y="${H - 8}" text-anchor="middle" font-size="13" fill="${COLORS.ink}">${esc(o.xLabel)}</text>`;
  if (o.yLabel) g += `<text transform="translate(16,${(m.top + H - m.bottom) / 2}) rotate(-90)" text-anchor="middle" font-size="13" fill="${COLORS.ink}">${esc(o.yLabel)}</text>`;
  const id = registerFrame({ W, H, m, x0, x1, y0, y1, noX: !!o.noXAxis, xIndex: !!o.xTicks, xFormat: o.xFormat, yFormat: o.yFormat, hover: o.hover,
    snap: (o.snap || []).filter(sr => sr.pts && sr.pts.length > 1 && sr.pts.every((q, i) => !i || q[0] >= sr.pts[i - 1][0])), slope: o.slope || null });
  const open = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.ariaLabel || '')}" xmlns="http://www.w3.org/2000/svg" font-family="inherit" data-cf="${id}">`;
  return { W, H, m, X, Y, axes: g, open, close: '</svg>' };
}

function padDomain(lo, hi, frac = 0.04) { const p = (hi - lo || 1) * frac; return [lo - p, hi + p]; }

/* Marker shapes: dot (training), triangle (holdout), square, diamond */
function marker(shape, x, y, r, color, opacity, title, extra = '') {
  const t = title ? `<title>${esc(title)}</title>` : '';
  if (shape === 'square') { const h = r * 0.9; return `<rect x="${x - h}" y="${y - h}" width="${2 * h}" height="${2 * h}" fill="${color}" fill-opacity="${opacity}" ${extra}>${t}</rect>`; }
  if (shape === 'diamond') { const h = r * 1.3; return `<path d="M${x},${y - h}L${x + h},${y}L${x},${y + h}L${x - h},${y}Z" fill="${color}" fill-opacity="${opacity}" ${extra}>${t}</path>`; }
  if (shape === 'triangle') {
    const h = r * 1.9;
    return `<path d="M${x},${y - h * 0.6}L${x + h * 0.55},${y + h * 0.4}L${x - h * 0.55},${y + h * 0.4}Z" fill="${color}" fill-opacity="${opacity}" ${extra}>${t}</path>`;
  }
  return `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" fill-opacity="${opacity}" ${extra}>${t}</circle>`;
}
/* Fill patterns for bars, so grouped bars differ by texture as well as colour */
/* scope keeps ids unique per chart: a pattern referenced from a hidden tab would not render */
let PAT_N = 0;
function patternFill(color, kind, scope = `u${++PAT_N}`) {
  if (!kind || kind === 'solid') return { fill: color, defs: '' };
  const id = `pat-${scope}-${kind}-${color.replace('#', '')}`;
  const mark = kind === 'hatch' ? `<path d="M-1,1L1,-1M0,6L6,0M5,7L7,5" stroke="#0B1117" stroke-width="1.6" stroke-opacity="0.75"/>`
                                : `<circle cx="3" cy="3" r="1.2" fill="#0B1117" fill-opacity="0.8"/>`;
  return { fill: `url(#${id})`, defs: `<pattern id="${id}" patternUnits="userSpaceOnUse" width="6" height="6"><rect width="6" height="6" fill="${color}"/>${mark}</pattern>` };
}

/* Scatter plot. points: [{x, y, color, shape, title}]. lines: [{pts:[[x,y]...], color, width, dash}] */
function scatterPlot(el, o) {
  const xs = o.points.map(p => p.x), ys = o.points.map(p => p.y);
  const f = chartFrame(Object.assign({
    xDomain: o.xDomain || padDomain(Math.min(...xs), Math.max(...xs)),
    yDomain: o.yDomain || padDomain(Math.min(...ys), Math.max(...ys)),
    snap: (o.lines || []).filter(L => L.name).map(L => ({ name: L.name, color: L.color, pts: L.pts })),
  }, o));
  let body = '';
  for (const p of o.points) body += marker(p.shape || 'dot', f.X(p.x), f.Y(p.y), o.r || 2.6, p.color || COLORS.bar, o.opacity ?? 0.55);   /* labels come from the hover tooltip */
  for (const v of (o.vlines || [])) body += `<line x1="${f.X(v.x)}" x2="${f.X(v.x)}" y1="${f.m.top}" y2="${f.H - f.m.bottom}" stroke="${v.color}" stroke-dasharray="${v.dash || '4 3'}" stroke-width="1.5"/>`;
  const clip = `<clipPath id="clip-${el.id}"><rect x="${f.m.left}" y="${f.m.top}" width="${f.W - f.m.left - f.m.right}" height="${f.H - f.m.top - f.m.bottom}"/></clipPath>`;
  let lines = '';
  for (const L of (o.lines || [])) {
    const d = L.pts.map((q, i) => `${i ? 'L' : 'M'}${f.X(q[0]).toFixed(1)},${f.Y(q[1]).toFixed(1)}`).join('');
    lines += `<path d="${d}" fill="none" stroke="${L.color}" stroke-width="${L.width || 2.5}" ${L.dash ? `stroke-dasharray="${L.dash}"` : ''}/>`;
  }
  el.innerHTML = f.open + f.axes + `<defs>${clip}</defs>` + body + `<g clip-path="url(#clip-${el.id})">${lines}</g>`
    + `<circle class="hover-ring" r="7" fill="none" stroke="${COLORS.ink}" stroke-width="2" visibility="hidden"/>` + f.close;
  attachPointTooltip(el, o.points.map(p => ({ sx: f.X(p.x), sy: f.Y(p.y), title: p.title })).filter(p => p.title));
}

/* Hover tooltip for scatter points. Finds the point nearest the pointer (within
   about 10 px) and shows its label in a small box. Works in every browser and on
   touch screens (tap a point), unlike the browser's built-in SVG title tooltip. */
function attachPointTooltip(el, pts) {
  el._tipPts = pts;
  if (el._tipReady) return;
  el._tipReady = true;
  el.style.position = 'relative';
  const tip = document.createElement('div');
  tip.className = 'tooltip'; tip.setAttribute('role', 'status'); tip.hidden = true;
  el.appendChild(tip);
  const show = ev => {
    const svg = el.querySelector('svg'); if (!svg) return;
    const ring = svg.querySelector('.hover-ring');
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const ctm = svg.getScreenCTM(); if (!ctm) return;
    const v = pt.matrixTransform(ctm.inverse());
    const scale = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
    const maxD = 10 / scale;
    let best = null, bd = maxD * maxD;
    for (const p of el._tipPts) { const d = (p.sx - v.x) ** 2 + (p.sy - v.y) ** 2; if (d < bd) { bd = d; best = p; } }
    const locked = svg.querySelector('g.xhair > circle'); if (locked && locked.getAttribute('visibility') === 'visible') best = null;   /* reading a line: no county label */
    if (!best) { tip.hidden = true; if (ring) ring.setAttribute('visibility', 'hidden'); return; }
    if (!el.contains(tip)) el.appendChild(tip);
    tip.textContent = best.title; tip.hidden = false;
    const box = el.getBoundingClientRect(), sb = svg.getBoundingClientRect();
    let left = sb.left - box.left + best.sx * scale + 12, top = sb.top - box.top + best.sy * scale - 34;
    left = Math.min(left, box.width - tip.offsetWidth - 4); if (top < 0) top += 48;
    tip.style.left = `${Math.max(0, left)}px`; tip.style.top = `${top}px`;
    if (ring) { ring.setAttribute('cx', best.sx); ring.setAttribute('cy', best.sy); ring.setAttribute('visibility', 'visible'); }
  };
  const hide = () => { tip.hidden = true; const r = el.querySelector('.hover-ring'); if (r) r.setAttribute('visibility', 'hidden'); };
  el.addEventListener('mousemove', show);
  el.addEventListener('click', show);
  el.addEventListener('mouseleave', hide);
}

/* Histogram with mean and median lines */
function histogram(el, values, o = {}) {
  const lo = Math.min(...values), hi = Math.max(...values), nb = o.bins || 30;
  const w = (hi - lo) / nb || 1, counts = new Array(nb).fill(0);
  for (const v of values) counts[Math.min(nb - 1, Math.floor((v - lo) / w))]++;
  const f = chartFrame(Object.assign({ xDomain: [lo, hi], yDomain: [0, Math.max(...counts) * 1.08] }, o, { yLabel: o.yLabel || 'Count',
    hover: x => { const i = Math.min(nb - 1, Math.max(0, Math.floor((x - lo) / w))); return [`Bar: ${fmt(lo + i * w, 2)} to ${fmt(lo + (i + 1) * w, 2)}`, `Count: ${fmtInt(counts[i])}`]; } }));
  let body = '';
  counts.forEach((c, i) => {
    const xa = f.X(lo + i * w), xb = f.X(lo + (i + 1) * w);
    body += `<rect x="${xa + 0.5}" y="${f.Y(c)}" width="${Math.max(0, xb - xa - 1)}" height="${f.Y(0) - f.Y(c)}" fill="${o.color || COLORS.bar}" fill-opacity="0.75"><title>${fmt(lo + i * w, 2)} to ${fmt(lo + (i + 1) * w, 2)}: ${c}</title></rect>`;
  });
  const mu = mean(values), md = median(values);
  body += `<line x1="${f.X(mu)}" x2="${f.X(mu)}" y1="${f.m.top}" y2="${f.Y(0)}" stroke="${COLORS.mean}" stroke-width="2"/>`;
  body += `<line x1="${f.X(md)}" x2="${f.X(md)}" y1="${f.m.top}" y2="${f.Y(0)}" stroke="${COLORS.median}" stroke-width="2" stroke-dasharray="6 4"/>`;
  body += `<g font-size="12"><rect x="${f.W - f.m.right - 150}" y="${f.m.top + 2}" width="146" height="40" fill="${COLORS.paper}" fill-opacity="0.9"/>`
        + `<line x1="${f.W - f.m.right - 142}" x2="${f.W - f.m.right - 122}" y1="${f.m.top + 15}" y2="${f.m.top + 15}" stroke="${COLORS.mean}" stroke-width="2"/><text x="${f.W - f.m.right - 116}" y="${f.m.top + 19}" fill="${COLORS.ink}">Mean</text>`
        + `<line x1="${f.W - f.m.right - 142}" x2="${f.W - f.m.right - 122}" y1="${f.m.top + 33}" y2="${f.m.top + 33}" stroke="${COLORS.median}" stroke-width="2" stroke-dasharray="6 4"/><text x="${f.W - f.m.right - 116}" y="${f.m.top + 37}" fill="${COLORS.ink}">Median</text></g>`;
  el.innerHTML = f.open + f.axes + body + f.close;
}

/* Bar chart for categories. cats: [{label, value, color}] */
function barChart(el, cats, o = {}) {
  const W = o.width || 640, H = o.height || 360;
  const f = chartFrame(Object.assign({ xDomain: [0, cats.length], yDomain: [0, Math.max(...cats.map(c => c.value)) * 1.12], noXAxis: true }, o, { width: W, height: H }));
  const bw = (f.X(1) - f.X(0)) * 0.6;
  let body = '';
  cats.forEach((c, i) => {
    const cx = f.X(i + 0.5);
    body += `<rect x="${cx - bw / 2}" y="${f.Y(c.value)}" width="${bw}" height="${f.Y(0) - f.Y(c.value)}" fill="${c.color || COLORS.bar}"><title>${esc(c.label)}: ${fmtInt(c.value)}</title></rect>`;
    body += `<text x="${cx}" y="${f.Y(c.value) - 6}" text-anchor="middle" font-size="12" fill="${COLORS.ink}">${o.valueFormat ? o.valueFormat(c.value) : fmtInt(c.value)}</text>`;
    body += `<text x="${cx}" y="${f.H - f.m.bottom + 18}" text-anchor="middle" font-size="12" fill="${COLORS.ink}">${esc(c.label)}</text>`;
  });
  el.innerHTML = f.open + f.axes + body + f.close;
}

/* Line plot. series: [{name, color, pts:[[x,y]...], dash, markers}] */
function linePlot(el, series, o = {}) {
  const all = series.flatMap(s => s.pts);
  const f = chartFrame(Object.assign({
    xDomain: o.xDomain || padDomain(Math.min(...all.map(p => p[0])), Math.max(...all.map(p => p[0]))),
    yDomain: o.yDomain || padDomain(Math.min(...all.map(p => p[1])), Math.max(...all.map(p => p[1])), 0.08),
    snap: o.snap === false ? null : series.map(s => ({ name: s.name, color: s.color, pts: s.pts })),
  }, o));
  let body = '';
  for (const s of series) {
    const d = s.pts.map((q, i) => `${i ? 'L' : 'M'}${f.X(q[0]).toFixed(1)},${f.Y(q[1]).toFixed(1)}`).join('');
    body += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.5" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    if (s.markers !== false) for (const q of s.pts) body += marker(s.shape || 'dot', f.X(q[0]), f.Y(q[1]), s.shape === 'triangle' ? 3.6 : 3.8, s.color, 1, `${s.name}: ${fmt(q[1], 4)}`);
  }
  for (const v of (o.vlines || [])) body += `<line x1="${f.X(v.x)}" x2="${f.X(v.x)}" y1="${f.m.top}" y2="${f.H - f.m.bottom}" stroke="${v.color || COLORS.ink}" stroke-dasharray="4 3"/>`;
  el.innerHTML = f.open + f.axes + body + f.close;
}

/* Legend row in HTML. items: [{label, color, shape}] */
function legendHTML(items) {
  return '<div class="legend">' + items.map(it => {
    let sw;
    if (it.shape === 'line') sw = `<svg width="28" height="12" viewBox="0 0 28 12" aria-hidden="true"><line x1="0" x2="28" y1="6" y2="6" stroke="${it.color}" stroke-width="3" ${it.dash ? `stroke-dasharray="${it.dash}"` : ''}/>${it.mark ? marker(it.mark, 14, 6, 3.6, it.color, 1) : ''}</svg>`;
    else if (it.pattern) { const p = patternFill(it.color, it.pattern); sw = `<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><defs>${p.defs}</defs><rect x="1" y="1" width="12" height="12" fill="${p.fill}"/></svg>`; }
    else if (it.shape === 'bar') sw = `<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><rect x="1" y="1" width="12" height="12" fill="${it.color}"/></svg>`;
    else sw = `<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">${marker(it.shape || 'dot', 7, it.shape === 'triangle' ? 8 : 7, 5, it.color, 1)}</svg>`;
    return `<span class="legend-item">${sw} ${esc(it.label)}</span>`;
  }).join('') + '</div>';
}

/* ---------- Seed controls shared by every random panel ----------
   Re-partition: if "Lock seed" is unchecked, draw a fresh seed and show it;
   if checked, keep the seed in the field. Typing a seed recomputes with it. */
function newRandomSeed() { return Math.floor(Math.random() * 100000) + 1; }

/* ---------- "Where to stop" readout for a tuning slider ----------
   errs: { ins, cv, ho } arrays of errors (lower is better) over the setting grid.
   k: current index; best: index with the lowest cross-validated error; prev: previous index (or null).
   fmtE formats an error; label(i) names setting i. */
function stopMeter(el, errs, k, best, prev, fmtE, label, opts = {}) {
  const noun = opts.noun || 'error', alt = opts.alt || (() => '');
  const arrow = key => {
    if (prev == null || prev === k) return '';
    const d = errs[key][k] - errs[key][prev];
    if (Math.abs(d) < 1e-12) return ' <span class="muted">(no change)</span>';
    return d < 0 ? ` <span class="dn">↓ ${fmtE(-d)}</span>` : ` <span class="up">↑ ${fmtE(d)}</span>`;
  };
  let cls, msg;
  if (opts.hidden) {   /* guess first: no direction, only a confirmation once the reader lands on the best setting */
    if (opts.touched && k === best) { cls = 'at-best'; msg = `✓ You found it: this setting has the lowest cross-validated ${noun}.`; }
    else { cls = ''; msg = `Your goal: find the setting with the lowest cross-validated ${noun}. Move the slider and watch the highlighted number.`; }
  }
  else if (k === best) { cls = 'at-best'; msg = `✓ Stop here: this setting has the lowest cross-validated ${noun}.`; }
  else if (k < best) { cls = 'keep'; msg = `Keep going → the cross-validated ${noun} is lower further right (lowest at ${label(best)}).`; }
  else { cls = 'past'; msg = `← You went past the best. The cross-validated ${noun} is lowest further left, at ${label(best)}.`; }
  el.className = `stop-meter ${cls}`;
  if (opts.live) {   /* the deciding number, right beside the slider, so it stays in view while dragging */
    const lv = document.getElementById(opts.live);
    if (lv) { lv.className = `cv-live ${cls || 'neutral'}`; lv.textContent = `cross-validated ${fmtE(errs.cv[k])}${cls === 'at-best' ? ' ✓' : ''}`; }
  }
  el.innerHTML = `<div class="msg">${msg}</div>
    <div class="meter-tiles">
      <div class="meter-tile decide${opts.highlight ? ' look-here' : ''}"><div class="lab">Cross-validated ${noun}: decide with this one</div><div class="val">${fmtE(errs.cv[k])}${arrow('cv')}${alt(errs.cv[k])}</div></div>
      ${opts.compact ? '' : `<div class="meter-pair">
        <div class="meter-tile small"><div class="lab">In-sample</div><div class="val">${fmtE(errs.ins[k])}${arrow('ins')}</div></div>
        <div class="meter-tile small"><div class="lab">Holdout (report only)</div><div class="val">${fmtE(errs.ho[k])}${arrow('ho')}</div></div>
      </div>`}
    </div>
    ${opts.compact ? '' : `<div class="caption">${opts.hidden ? '' : `Lowest cross-validated ${noun}: ${fmtE(errs.cv[best])}. `}In-sample always improves with flexibility, so it can't tell you when to stop.</div>`}`;
}


/* ---------- Hover read-out for every chart drawn with chartFrame ----------
   A crosshair follows the mouse; the x value is shown on the bottom axis and the
   y value on the left axis. Charts that pass `hover(x, y)` also get a small box
   with extra lines, such as the cost on a parameter map. */
const CHART_FRAMES = new Map(); let CF_N = 0;
function registerFrame(fr) {
  const id = `cf${++CF_N}`; CHART_FRAMES.set(id, fr);
  if (CHART_FRAMES.size > 400) CHART_FRAMES.delete(CHART_FRAMES.keys().next().value);
  return id;
}
function hoverNum(v, lo, hi, f) {
  if (f && /%$/.test(String(f(0.5)))) return `${fmt(100 * v, 1)}%`;   /* axis shown in percent */
  const d = Math.max(0, Math.min(6, Math.ceil(-Math.log10(Math.abs(hi - lo) / 1000 || 1))));
  return fmt(v, d);
}
function setupChartHover() {
  const NS = 'http://www.w3.org/2000/svg';
  let cur = null;
  const mk = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; };
  const layer = svg => {
    let g = svg.querySelector(':scope > g.xhair'); if (g) return g;
    g = mk('g', { class: 'xhair', 'pointer-events': 'none', 'font-size': '11.5', visibility: 'hidden' }, svg);
    const line = { stroke: '#8193A8', 'stroke-width': 1, 'stroke-dasharray': '3 3', opacity: 0.7 };
    g._v = mk('line', line, g); g._h = mk('line', line, g);
    for (const k of ['_xp', '_yp']) { const p = mk('g', {}, g); p._r = mk('rect', { rx: 3, fill: '#2A3A4D' }, p); p._t = mk('text', { fill: '#E6EDF3', 'font-weight': 600 }, p); g[k] = p; }
    g._tan = mk('line', { stroke: '#E6EDF3', 'stroke-width': 1.5, 'stroke-dasharray': '5 3' }, g);
    g._dot = mk('circle', { r: 5, fill: '#131C26', 'stroke-width': 2.5 }, g);
    g._z = mk('g', {}, g); g._z._r = mk('rect', { rx: 5, fill: '#1A2532', stroke: '#3A4A5E', 'stroke-width': 1, opacity: 0.96 }, g._z); g._z._t = mk('text', { fill: '#E6EDF3' }, g._z);
    return g;
  };
  const pill = (p, text, x, y, anchor) => {
    p._t.textContent = text; p.setAttribute('visibility', 'visible');
    const w = p._t.getComputedTextLength() + 10, h = 17;
    const left = anchor === 'end' ? x - w : x - w / 2;
    p._r.setAttribute('x', left); p._r.setAttribute('y', y - h / 2); p._r.setAttribute('width', w); p._r.setAttribute('height', h);
    p._t.setAttribute('x', left + 5); p._t.setAttribute('y', y + 4);
  };
  const hide = () => { if (cur) { const g = cur.querySelector(':scope > g.xhair'); if (g) g.setAttribute('visibility', 'hidden'); } cur = null; };
  document.addEventListener('pointermove', ev => {
    const svg = ev.target.closest ? ev.target.closest('svg[data-cf]') : null;
    if (svg !== cur) hide();
    if (!svg) return;
    const fr = CHART_FRAMES.get(svg.dataset.cf); if (!fr) return;
    const ctm = svg.getScreenCTM(); if (!ctm) return;
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(ctm.inverse()), m = fr.m, L = m.left, R = fr.W - m.right, T = m.top, B = fr.H - m.bottom;
    const g = layer(svg); cur = svg;
    if (p.x < L || p.x > R || p.y < T || p.y > B) { g.setAttribute('visibility', 'hidden'); return; }
    g.setAttribute('visibility', 'visible');
    let x = fr.x0 + (p.x - L) / (R - L) * (fr.x1 - fr.x0); let y = fr.y0 + (B - p.y) / (B - T) * (fr.y1 - fr.y0);
    let px = p.x, py = p.y;
    if (fr.xIndex) { x = Math.max(Math.ceil(fr.x0), Math.min(Math.floor(fr.x1), Math.round(x))); px = L + (x - fr.x0) / (fr.x1 - fr.x0) * (R - L); }
    const toPy = v => B - (v - fr.y0) / (fr.y1 - fr.y0) * (B - T), toPx = v => L + (v - fr.x0) / (fr.x1 - fr.x0) * (R - L);
    /* lock onto the nearest line within 22 px of the pointer */
    let lock = null;
    for (const sr of fr.snap || []) {
      const P = sr.pts; if (x < P[0][0] || x > P[P.length - 1][0]) continue;
      let i = 0; while (i < P.length - 2 && P[i + 1][0] < x) i++;
      const [xa, ya] = P[i], [xb, yb] = P[i + 1], t = xb === xa ? 0 : (x - xa) / (xb - xa), yv = ya + t * (yb - ya);
      const d = Math.abs(toPy(yv) - p.y);
      if (d < 22 && (!lock || d < lock.d)) lock = { sr, yv, d, slope: xb === xa ? 0 : (yb - ya) / (xb - xa) };
    }
    if (lock) { y = lock.yv; py = toPy(y); }
    for (const [ln, a] of [[g._v, { x1: px, x2: px, y1: T, y2: B }], [g._h, { x1: L, x2: R, y1: py, y2: py }]]) for (const k in a) ln.setAttribute(k, a[k]);
    g._v.setAttribute('visibility', fr.noX ? 'hidden' : 'visible');
    if (fr.noX) g._xp.setAttribute('visibility', 'hidden');
    else pill(g._xp, fr.xIndex ? (fr.xFormat ? fr.xFormat(x) : String(x)) : hoverNum(x, fr.x0, fr.x1, fr.xFormat), Math.max(L, Math.min(R, px)), B + 10, 'middle');
    pill(g._yp, hoverNum(y, fr.y0, fr.y1, fr.yFormat), L - 2, py, 'end');
    g._dot.setAttribute('visibility', lock ? 'visible' : 'hidden'); g._tan.setAttribute('visibility', lock && fr.slope ? 'visible' : 'hidden');
    if (lock) { g._dot.setAttribute('cx', px); g._dot.setAttribute('cy', py); g._dot.setAttribute('stroke', lock.sr.color); }
    let snapLines = null;
    if (lock) {
      const xs = fr.xIndex ? (fr.xFormat ? fr.xFormat(x) : String(x)) : hoverNum(x, fr.x0, fr.x1, fr.xFormat);
      snapLines = [lock.sr.name, `${fr.slope ? fr.slope.xName : 'x'} = ${xs}, ${fr.slope ? fr.slope.yName : 'y'} = ${hoverNum(y, fr.y0, fr.y1, fr.yFormat)}`];
      if (fr.slope) {
        const b = lock.slope, a0 = y - b * x, dx = (fr.x1 - fr.x0) * 0.09;
        snapLines.push(`Slope here: ${b >= 0 ? '+' : '−'}${fmt(Math.abs(b), 3)} ${fr.slope.unit}`);
        snapLines.push(`Tangent line: ŷ = ${fmt(a0, 2)} ${b >= 0 ? '+' : '−'} ${fmt(Math.abs(b), 3)}·${fr.slope.xName}`);
        const ends = [[x - dx, y - b * dx], [x + dx, y + b * dx]];
        g._tan.setAttribute('x1', toPx(ends[0][0])); g._tan.setAttribute('y1', toPy(ends[0][1])); g._tan.setAttribute('x2', toPx(ends[1][0])); g._tan.setAttribute('y2', toPy(ends[1][1]));
      }
    }
    const lines = snapLines || (fr.hover ? fr.hover(x, y) : null);
    if (lines && lines.length) {
      const t = g._z._t; t.textContent = '';
      lines.forEach((s, i) => { const sp = mk('tspan', { x: 0, dy: i ? 15 : 0 }, t); sp.textContent = s; });
      g._z.setAttribute('visibility', 'visible');
      const bb = t.getBBox(), w = bb.width + 14, h = 15 * lines.length + 8;
      let bx = px + 14, by = py + 14; if (bx + w > R) bx = px - 14 - w; if (by + h > B) by = py - 14 - h;
      g._z._r.setAttribute('x', bx); g._z._r.setAttribute('y', by); g._z._r.setAttribute('width', w); g._z._r.setAttribute('height', h);
      t.setAttribute('transform', `translate(${bx + 7},${by + 15})`); t.querySelectorAll('tspan').forEach(sp => sp.setAttribute('x', 0));
    } else g._z.setAttribute('visibility', 'hidden');
  });
  document.addEventListener('pointerleave', hide);
}

/* "The models just re-ran" note under a partition panel, with how long it took */
function showRefit(id, text, t0) {
  const el = document.getElementById(id); if (!el) return;
  const ms = performance.now() - t0, now = new Date();
  el.textContent = `${text} · ${ms < 1000 ? `${Math.round(ms)} ms` : `${fmt(ms / 1000, 1)} s`} · at ${now.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', second: '2-digit' })}. Every chart and table below was recomputed.`;
  el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
}
