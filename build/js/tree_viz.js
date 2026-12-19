/* =====================================================================
   PART 2 — The regression tree, drawn
   - An expandable diagram, left to right: each box is a yes/no question;
     click a box to open or close the branches under it.
   - "How this cut was chosen": for the selected box, the error after cutting
     at every possible value of an input. The tree picks the lowest point.
   - "Which inputs the tree relies on": each input's share of all the error
     the tree's cuts removed.
   Everything is drawn from the tree estimated in Part 3 on the training counties.
   ===================================================================== */
const TV = { open: new Set(['']), sel: '', input: null };
const TV_NAMES = ['Income', 'Some college', 'Uninsured', 'Unemployment', 'Rural'];
const tvVal = (j, v, d = 2) => (j === 0 ? `$${fmt(v, d)}k` : `${fmt(v, d)}%`);

function tvNode(path) { let nd = REG_FIT.res.tree.model.root; for (const c of path) nd = c === 'L' ? nd.left : nd.right; return nd; }
/* training counties that reach a box: send every training county down the questions */
function tvRows(path) {
  return REG_SPLIT.train.filter(i => {
    let nd = REG_FIT.res.tree.model.root, x = rX(i);
    for (const c of path) { const goLeft = x[nd.j] <= nd.t; if ((c === 'L') !== goLeft) return false; nd = goLeft ? nd.left : nd.right; }
    return true;
  });
}

function drawTreeDiagram() {
  const root = REG_FIT.res.tree.model.root, rootMean = root.value;
  const BW = 200, BH = 50, COL = 236, ROW = 62, PAD = 10;
  /* lay out the visible boxes: leaves of the visible tree take one row each */
  const boxes = []; let row = 0;
  const place = (nd, path, depth) => {
    const open = !nd.leaf && TV.open.has(path);
    let y;
    if (open) { const a = place(nd.left, path + 'L', depth + 1), b = place(nd.right, path + 'R', depth + 1); y = (a.y + b.y) / 2; boxes.push({ nd, path, depth, y, open, kids: [a, b] }); }
    else { y = row++ * ROW; boxes.push({ nd, path, depth, y, open, kids: [] }); }
    return boxes[boxes.length - 1];
  };
  place(root, '', 0);
  const maxDepth = Math.max(...boxes.map(b => b.depth));
  const W = PAD * 2 + maxDepth * COL + BW, H = PAD * 2 + (row - 1) * ROW + BH;
  const X = b => PAD + b.depth * COL, Y = b => PAD + b.y;
  const leafFill = v => {                      /* light red below the average county, light teal above */
    const t = Math.max(-1, Math.min(1, (v - rootMean) / 5));
    return t < 0 ? `rgba(230,159,0,${(0.10 + 0.35 * -t).toFixed(2)})` : `rgba(86,180,233,${(0.10 + 0.35 * t).toFixed(2)})`;
  };
  let svg = '';
  for (const b of boxes) for (const [k, c] of b.kids.entries()) {
    const x1 = X(b) + BW, y1 = Y(b) + BH / 2, x2 = X(c), y2 = Y(c) + BH / 2, xm = (x1 + x2) / 2;
    svg += `<path d="M${x1},${y1}C${xm},${y1} ${xm},${y2} ${x2},${y2}" fill="none" stroke="#5B6E85" stroke-width="1.5"/>`;
    svg += `<text x="${xm}" y="${(y1 + y2) / 2 + (k ? 14 : -6)}" font-size="11.5" fill="${k ? '#E69F00' : '#56B4E9'}" text-anchor="middle" font-weight="700">${k ? 'no' : 'yes'}</text>`;
  }
  for (const b of boxes) {
    const nd = b.nd, sel = b.path === TV.sel, x = X(b), y = Y(b);
    const fill = nd.leaf ? leafFill(nd.value) : (b.open ? '#16202B' : '#202D3B');
    const l1 = nd.leaf ? `Predict ${fmt(nd.value, 2)} years` : `${TV_NAMES[nd.j]} ≤ ${tvVal(nd.j, nd.t)}?`;
    const l2 = nd.leaf ? `${fmtInt(nd.n)} counties · final group` : `${fmtInt(nd.n)} counties · avg ${fmt(nd.value, 2)} yrs`;
    svg += `<g class="tv-box" data-path="${b.path}" style="cursor:pointer">
      <rect x="${x}" y="${y}" width="${BW}" height="${BH}" rx="8" fill="${fill}" stroke="${sel ? '#F59E0B' : nd.leaf ? '#56677D' : '#8193A8'}" stroke-width="${sel ? 3.5 : 1.3}"/>
      <text x="${x + 10}" y="${y + 21}" font-size="13" font-weight="700" fill="#E6EDF3">${esc(l1)}</text>
      <text x="${x + 10}" y="${y + 39}" font-size="11.5" fill="#9FB0C2">${esc(l2)}</text>
      ${!nd.leaf && !b.open ? `<circle cx="${x + BW - 13}" cy="${y + 15}" r="9" fill="#14B8A6"/><text x="${x + BW - 13}" y="${y + 19.5}" font-size="14" font-weight="700" fill="#0B1117" text-anchor="middle">+</text>` : ''}
      <title>${nd.leaf ? 'A final group: every county that ends here gets this prediction.' : b.open ? 'Click to close this branch' : 'Click to open the two groups this question creates'}</title></g>`;
  }
  const el = document.getElementById('p2-tv-fig');
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${W}px" role="img" aria-label="Regression tree diagram">${svg}</svg>`;
  el.querySelectorAll('.tv-box').forEach(g => g.addEventListener('click', () => {
    const p = g.dataset.path, nd = tvNode(p);
    if (!nd.leaf) { if (TV.open.has(p)) [...TV.open].filter(q => q.startsWith(p)).forEach(q => TV.open.delete(q)); else TV.open.add(p); }
    TV.sel = p; TV.input = null; renderTreeViz();
  }));
}

/* Error after cutting the selected box's counties at every possible value of input j (at least 5 counties on each side) */
function cutCurve(rows, j) {
  const pts = rows.map(i => [rX(i)[j], ry(i)]).sort((a, b) => a[0] - b[0]), n = pts.length;
  let sl = 0, sl2 = 0, sr = 0, sr2 = 0; for (const [, y] of pts) { sr += y; sr2 += y * y; }
  const out = [];
  for (let k = 0; k < n - 1; k++) {
    const y = pts[k][1]; sl += y; sl2 += y * y; sr -= y; sr2 -= y * y;
    const nl = k + 1, nr = n - nl;
    if (nl < 5 || nr < 5 || pts[k][0] === pts[k + 1][0]) continue;
    const sse = (sl2 - sl * sl / nl) + (sr2 - sr * sr / nr);
    out.push([(pts[k][0] + pts[k + 1][0]) / 2, Math.sqrt(Math.max(sse, 0) / n)]);
  }
  return out;
}

function drawCutChart() {
  const nd = tvNode(TV.sel), info = document.getElementById('p2-tv-cutinfo'), fig = document.getElementById('p2-tv-cut'), tab = document.getElementById('p2-tv-cuttable');
  const pick = document.getElementById('p2-tv-input');
  if (nd.leaf) {
    pick.disabled = true; fig.innerHTML = ''; tab.innerHTML = '';
    info.innerHTML = `This box is a <strong>final group</strong> (${fmtInt(nd.n)} counties, average ${fmt(nd.value, 2)} years). The tree stopped cutting here because it reached the maximum depth of ${REG_FIT.res.tree.model.maxDepth}, the group was too small to split into two groups of at least 5, or no cut lowered the error. Click a question box to see how its cut was chosen.`;
    return;
  }
  pick.disabled = false;
  const j = TV.input == null ? nd.j : TV.input; pick.value = j;
  const rows = tvRows(TV.sel), before = Math.sqrt(nd.sse / nd.n);
  const curves = TV_NAMES.map((_, jj) => cutCurve(rows, jj));
  const best = curves.map(c => c.reduce((a, b) => (b[1] < a[1] ? b : a), [NaN, Infinity]));
  const c = curves[j];
  linePlot(fig, [
    { name: `Error after the cut on ${TV_NAMES[j].toLowerCase()}`, color: '#56B4E9', pts: c, markers: false },
    { name: 'No cut', color: '#5B6E85', pts: [[c[0][0], before], [c[c.length - 1][0], before]], markers: false, dash: '5 4' },
  ], { xLabel: `Cut at this value of ${TV_NAMES[j].toLowerCase()} (${j === 0 ? '$ thousands' : '%'})`, yLabel: 'Error after the cut (RMSE, years)', width: 560, height: 300,
       vlines: [{ x: best[j][0], color: '#E69F00' }] });
  document.getElementById('p2-tv-cutlegend').innerHTML = legendHTML([
    { label: 'Error if the counties are cut here', color: '#56B4E9', shape: 'line' }, { label: 'Error with no cut', color: '#5B6E85', shape: 'line', dash: '5 4' },
    { label: `Best cut on ${TV_NAMES[j].toLowerCase()}: ${tvVal(j, best[j][0])}`, color: '#E69F00', shape: 'line', dash: '4 3' }]);
  info.innerHTML = `The selected box holds <strong>${fmtInt(nd.n)}</strong> training counties with an error of <strong>${fmt(before, 3)}</strong> years before any cut. The tree tried cutting them at every value of every input (the line shows each try for ${TV_NAMES[j].toLowerCase()}), and kept the single cut with the lowest error: <strong>${TV_NAMES[nd.j].toLowerCase()} ≤ ${tvVal(nd.j, nd.t)}</strong>.`;
  tab.innerHTML = `<table class="data"><thead><tr><th>Input</th><th>Its best cut</th><th>Error after</th><th>Error removed</th></tr></thead><tbody>${
    best.map((b, jj) => `<tr${jj === nd.j ? ' class="best"' : ''}><td>${TV_NAMES[jj]}${jj === nd.j ? ' ✓ chosen' : ''}</td><td class="num">${tvVal(jj, b[0])}</td><td class="num">${fmt(b[1], 3)}</td><td class="num">${fmt(before - b[1], 3)}</td></tr>`).join('')}</tbody></table>`;
}

function drawImportance() {
  const imp = TV_NAMES.map(() => 0);
  const walk = nd => { if (nd.leaf) return; imp[nd.j] += nd.sse - nd.left.sse - nd.right.sse; walk(nd.left); walk(nd.right); };
  const root = REG_FIT.res.tree.model.root; walk(root);
  const tot = imp.reduce((s, v) => s + v, 0), rootShare = (root.sse - root.left.sse - root.right.sse) / tot;
  const order = imp.map((v, j) => j).sort((a, b) => imp[b] - imp[a]);
  document.getElementById('p2-tv-imp').innerHTML = order.map(j => `<div class="imp-row"><span class="imp-lab">${TV_NAMES[j]}</span><span class="imp-bar"><span style="width:${(100 * imp[j] / imp[order[0]]).toFixed(1)}%"></span></span><span class="imp-val">${imp[j] === 0 ? 'not used' : 100 * imp[j] / tot < 0.05 ? '&lt;0.1%' : fmt(100 * imp[j] / tot, 1) + '%'}</span></div>`).join('') +
    `<p class="caption">Share of all the error the tree's cuts removed, by the input each cut used. The first cut alone (${TV_NAMES[root.j].toLowerCase()} ≤ ${tvVal(root.j, root.t)}) removed ${fmt(100 * rootShare, 1)}% of it.</p>`;
}

function renderTreeViz() { drawTreeDiagram(); drawCutChart(); drawImportance(); }

function setupTreeViz() {
  const pick = document.getElementById('p2-tv-input');
  pick.innerHTML = TV_NAMES.map((nm, j) => `<option value="${j}">${nm}</option>`).join('');
  pick.addEventListener('change', () => { TV.input = +pick.value; drawCutChart(); });
  document.getElementById('p2-tv-expand').addEventListener('click', () => {
    const add = (nd, p) => { if (nd.leaf) return; TV.open.add(p); add(nd.left, p + 'L'); add(nd.right, p + 'R'); };
    add(REG_FIT.res.tree.model.root, ''); drawTreeDiagram();
  });
  document.getElementById('p2-tv-restore').addEventListener('click', e => { e.preventDefault(); TV.open = new Set(['']); TV.sel = ''; TV.input = null; renderTreeViz(); });
  document.addEventListener('reg-fit-changed', e => { if (e.detail && e.detail.only === 'spline') return; if (!tvNodeExists(TV.sel)) TV.sel = ''; [...TV.open].forEach(p => { if (!tvNodeExists(p)) TV.open.delete(p); }); renderTreeViz(); });
  renderTreeViz();
}
function tvNodeExists(path) { let nd = REG_FIT.res.tree.model.root; for (const c of path) { if (nd.leaf) return false; nd = c === 'L' ? nd.left : nd.right; } return true; }
