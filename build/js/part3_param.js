/* =====================================================================
   PART 3 — Parameter space search diagram (bivariate models)
   Cost C(β) = mean squared error on the training rows, with income
   standardized (z = (income − mean)/sd, training statistics). On two
   coefficients, with any others held at their estimates, C(β) is a bowl
   whose level curves are ellipses centred on the least-squares solution.
   Gradient descent: β ← β − η ∇C(β), where ∇C(β) = 2A(β − β̂) and A is the
   2×2 block of Z'Z / n for the two coefficients shown.
   ===================================================================== */
const PS_DEFAULTS = { model: 'deg1', b0: 70, b1: -2, eta: 0.1, steps: 100, tol: 0.0001, shown: 0, always: true };
const PS_RISE_LIMIT = 10;   /* stop as diverging after this many uphill steps in a row */
const PS = Object.assign({}, PS_DEFAULTS);
let PS_TIMER = null;   /* the Run animation */
let PS_PATHLEN = 0;    /* the step at which the search stops */
let PS_STOP = '';
let PS_BEST = null;    /* { best, max }: the fastest learning rate and the divergence limit for the current bowl */      /* why it stopped: 'converged', 'limit' or 'diverged' */

function paramSpaceSetup() {
  const r = REG_FIT.res, { train } = REG_SPLIT;
  const id = PS.model === 'opt' ? `deg${REG_FIT.optDeg}` : 'deg1';
  const m = r[id].model, Z = train.map(i => m.feats(rx(i))), n = Z.length, y = train.map(ry);
  /* the two coefficients drawn: (β0, β1) for degree 1; (β1, β2) for a higher-degree polynomial */
  const cols = m.d === 1 ? [0, 1] : [1, 2];
  const A = [[0, 0], [0, 0]];
  for (const z of Z) for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) A[a][b] += z[cols[a]] * z[cols[b]] / n;
  const bhat = cols.map(c => m.beta[c]);
  let sse = 0; Z.forEach((z, i) => { sse += (y[i] - dot(z, m.beta)) ** 2; });
  return { m, cols, A, bhat, cmin: sse / n, names: cols.map(c => `β${c}`) };
}

function renderParamSpace() {
  if (!REG_FIT) return;
  const S = paramSpaceSetup(), { A, bhat, cmin, names } = S;
  const cost = b => { const d = [b[0] - bhat[0], b[1] - bhat[1]]; return cmin + d[0] * (A[0][0] * d[0] + A[0][1] * d[1]) + d[1] * (A[1][0] * d[0] + A[1][1] * d[1]); };
  const grad = b => { const d = [b[0] - bhat[0], b[1] - bhat[1]]; return [2 * (A[0][0] * d[0] + A[0][1] * d[1]), 2 * (A[1][0] * d[0] + A[1][1] * d[1])]; };

  /* starting point: for the degree-1 map the reader sets (β0, β1); for the polynomial map, (β1, β2) */
  const start = [PS.b0, PS.b1];
  const full = [start.slice()];
  /* Stopping rules: (1) the slope's size |∇C| falls below the tolerance: converged;
     (2) the cost rises PS_RISE_LIMIT steps in a row: diverging; (3) the maximum number of steps. */
  let b = start.slice(), stop = 'limit', rises = 0;
  const gnorm = q => Math.hypot(...grad(q));
  for (let k = 0; k < PS.steps; k++) {
    if (gnorm(b) < PS.tol) { stop = 'converged'; break; }
    const g = grad(b), nb = [b[0] - PS.eta * g[0], b[1] - PS.eta * g[1]];
    rises = cost(nb) > cost(b) ? rises + 1 : 0;
    b = nb; full.push(b.slice());
    if (rises >= PS_RISE_LIMIT || !isFinite(b[0])) { stop = 'diverged'; break; }
  }
  if (stop === 'limit' && gnorm(b) < PS.tol) stop = 'converged';
  PS_PATHLEN = full.length - 1; PS_STOP = stop;
  if (PS.always) PS.shown = PS_PATHLEN;   /* 'Always show the answer': the full path, redrawn on every change */
  PS.shown = Math.min(PS.shown, PS_PATHLEN);
  const path = full.slice(0, PS.shown + 1), done = PS.shown >= PS_PATHLEN;

  /* view window around the solution, wide enough to show the start */
  const span = Math.min(1000, Math.max(1.5, ...path.map(q => Math.max(Math.abs(q[0] - bhat[0]), Math.abs(q[1] - bhat[1]))))) * 1.25;   /* zooms out to follow a diverging walk */
  const xD = [bhat[0] - span, bhat[0] + span], yD = [bhat[1] - span, bhat[1] + span];

  /* eigen-decomposition of the symmetric 2×2 A gives the ellipse axes */
  const tr = A[0][0] + A[1][1], det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
  const l1 = tr / 2 + Math.sqrt(Math.max(0, tr * tr / 4 - det)), l2 = tr / 2 - Math.sqrt(Math.max(0, tr * tr / 4 - det));
  /* each step multiplies the distance to the bottom by (1 − 2ηλ) along each axis of the bowl: it diverges when |1 − 2ηλ1| > 1 (η > 1/λ1), and the worst axis shrinks fastest at η = 1/(λ1 + λ2) */
  PS_BEST = { best: 1 / (l1 + l2), max: 1 / l1 };
  const v1 = Math.abs(A[0][1]) > 1e-12 ? [l1 - A[1][1], A[0][1]] : [1, 0], nv = Math.hypot(...v1), u1 = [v1[0] / nv, v1[1] / nv], u2 = [-u1[1], u1[0]];
  const f = chartFrame({ xDomain: xD, yDomain: yD, width: 560, height: 520, xLabel: names[0] + (S.cols[0] === 0 ? ' (intercept, years)' : ''), yLabel: names[1] + ' (years per SD of income' + (S.cols[1] === 2 ? ', squared term' : '') + ')', ariaLabel: 'Cost surface with gradient descent path', margin: { left: 64 },
    hover: (x, y) => [`${names[0]} = ${fmt(x, 3)}`, `${names[1]} = ${fmt(y, 3)}`, `Cost C(β) = ${fmt(cost([x, y]), 3)}`, `Above the minimum by ${fmt(cost([x, y]) - cmin, 3)}`] });
  const corner = Math.max(cost([xD[0], yD[0]]), cost([xD[1], yD[1]]), cost([xD[0], yD[1]]), cost([xD[1], yD[0]])) - cmin;
  let body = `<defs><clipPath id="ps-clip"><rect x="${f.m.left}" y="${f.m.top}" width="${f.W - f.m.left - f.m.right}" height="${f.H - f.m.top - f.m.bottom}"/></clipPath></defs><g clip-path="url(#ps-clip)">`;
  const levels = 12;
  for (let k = 1; k <= levels; k++) {
    const delta = corner * (k / levels) ** 2, a = Math.sqrt(delta / l1), c = Math.sqrt(delta / Math.max(l2, 1e-12));
    let d = '';
    for (let t = 0; t <= 120; t++) {
      const th = 2 * Math.PI * t / 120, px = bhat[0] + a * Math.cos(th) * u1[0] + c * Math.sin(th) * u2[0], py = bhat[1] + a * Math.cos(th) * u1[1] + c * Math.sin(th) * u2[1];
      d += `${t ? 'L' : 'M'}${f.X(px).toFixed(1)},${f.Y(py).toFixed(1)}`;
    }
    body += `<path d="${d}Z" fill="none" stroke="#5B6E85" stroke-width="1"><title>C(β) = ${fmt(cmin + delta, 2)}</title></path>`;
  }
  /* each step drawn on its own: orange if it went downhill, red if it landed higher on the bowl */
  const UP = '#D55E00', DOWN = '#F0E442';   /* uphill steps are also dashed */
  const upAt = i => i > 0 && cost(path[i]) > cost(path[i - 1]);
  /* the path as one line per run of same-colored steps (fast even for thousands of steps) */
  let seg = '', segUp = null;
  const flush = () => { if (seg) body += `<path d="${seg}" fill="none" stroke="${segUp ? UP : DOWN}" stroke-width="2" ${segUp ? 'stroke-dasharray="5 3"' : ''}/>`; seg = ''; };
  for (let i = 1; i < path.length; i++) {
    const u = upAt(i); if (u !== segUp) { flush(); segUp = u; }
    seg += `${seg ? '' : `M${f.X(path[i - 1][0]).toFixed(1)},${f.Y(path[i - 1][1]).toFixed(1)}`}L${f.X(path[i][0]).toFixed(1)},${f.Y(path[i][1]).toFixed(1)}`;
  }
  flush();
  path.forEach((q, i) => { if (i > 0 && path.length > 300 && i !== path.length - 1) return;   /* long searches: only the start and the end get a dot */
body += `<circle cx="${f.X(q[0])}" cy="${f.Y(q[1])}" r="${i === 0 ? 5 : 2.5}" fill="${upAt(i) ? UP : DOWN}"><title>Step ${i}: (${fmt(q[0], 3)}, ${fmt(q[1], 3)}), C = ${fmt(cost(q), 3)}${upAt(i) ? ' (uphill)' : ''}</title></circle>`; });
  /* where the search stopped */
  if (done && path.length > 1) {
    const q = path[path.length - 1], cx = f.X(q[0]), cy = f.Y(q[1]);
    if (PS_STOP === 'converged') body += `<circle cx="${cx}" cy="${cy}" r="10" fill="none" stroke="#56B4E9" stroke-width="3"/>`;
    else if (PS_STOP === 'diverged') body += `<path d="M${cx - 8},${cy - 8}L${cx + 8},${cy + 8}M${cx + 8},${cy - 8}L${cx - 8},${cy + 8}" stroke="${UP}" stroke-width="3.5"/>`;
    else body += `<rect x="${cx - 7}" y="${cy - 7}" width="14" height="14" fill="none" stroke="#9FB0C2" stroke-width="3"/>`;
  }
  body += `</g><path d="M${f.X(bhat[0]) - 7},${f.Y(bhat[1])}L${f.X(bhat[0]) + 7},${f.Y(bhat[1])}M${f.X(bhat[0])},${f.Y(bhat[1]) - 7}L${f.X(bhat[0])},${f.Y(bhat[1]) + 7}" stroke="${COLORS.ink}" stroke-width="2.5"/>`;
  document.getElementById('p3-ps-fig').innerHTML = f.open + f.axes + body + f.close;
  setBowlView({ cost, cmin, bhat, xD, yD, path, stop: PS_STOP, done, upAt, names });   /* the same search on the 3D bowl */
  /* cost trace: how far above the minimum each step is, on a log scale (each gridline is 10 times the one below) */
  const gap = path.map(q => Math.max(cost(q) - cmin, 1e-12)), lg = gap.map(v => Math.log10(v));
  const firstUp = path.findIndex((_, i) => upAt(i));
  const lgLo = Math.min(...lg), lgHi = Math.max(...lg);
  linePlot(document.getElementById('p3-ps-trace'), [
    { name: 'Cost above the minimum', color: firstUp > 0 ? UP : DOWN, dash: firstUp > 0 ? '5 3' : null, pts: lg.map((v, i) => [i, v]), markers: path.length <= 60 },
  ], { width: 560, height: 230, xDomain: [0, Math.max(1, path.length - 1)], yDomain: [Math.floor(lgLo) - 0.2, Math.ceil(lgHi) + 0.2],
       xLabel: 'Step', yLabel: 'C(β) − C(β̂)', yFormat: t => (Number.isInteger(t) ? `1e${t}` : ''), margin: { left: 64 },
       vlines: firstUp > 0 ? [{ x: firstUp, color: UP }] : [],
       hover: x => { const i = Math.max(0, Math.min(path.length - 1, Math.round(x))); return [`Step ${i}`, `Cost C(β) = ${fmt(cost(path[i]), 4)}`, `Above the minimum by ${gap[i] < 1e-3 ? gap[i].toExponential(1) : fmt(gap[i], 4)}`, upAt(i) ? 'Uphill step' : (i ? 'Downhill step' : 'Starting guess')]; } });
  document.getElementById('p3-ps-trace-note').innerHTML = path.length < 2 ? 'The cost trace fills in as the search takes steps.'
    : firstUp > 0 ? `<strong class="warn">The search started going uphill at step ${firstUp}</strong> (vermilion dashed line): from there the cost climbs instead of falling.`
    : `Every step went downhill: the cost falls steadily toward the minimum${PS_STOP === 'converged' && done ? ', and the search stopped once the slope was flat' : ''}.`;

  const last = path[path.length - 1], k = path.length - 1;
  const other = S.m.d === 1 ? '' : ` The other coefficients are held at their least-squares estimates (β0 = ${fmt(S.m.beta[0], 3)}${S.m.beta.slice(3).map((v, q) => `, β${q + 3} = ${fmt(v, 3)}`).join('')}).`;
  let stepLine;
  const slope = gnorm(last);
  if (k === 0) stepLine = `<strong>Step 0</strong>: the starting guess, ${names[0]} = ${fmt(last[0], 3)}, ${names[1]} = ${fmt(last[1], 3)}, C(β) = ${fmt(cost(last), 3)}, slope size |∇C| = ${fmt(slope, 4)}. Press Run, Step once, or Show the answer.`;
  else {
    const prev = path[k - 1], g = grad(prev);
    stepLine = `<strong>Step ${k}</strong>: ${names[0]} = ${fmt(last[0], 4)}, ${names[1]} = ${fmt(last[1], 4)}, C(β) = ${fmt(cost(last), 4)}, ${fmt(cost(last) - cmin, 4)} above the minimum. Slope size here: |∇C| = ${slope < 1e-3 ? slope.toExponential(1) : fmt(slope, 4)}.<br>` +
      `This step: the slope (gradient) at the previous point was (${fmt(g[0], 3)}, ${fmt(g[1], 3)}), so the step moved by −η × slope = (${fmt(-PS.eta * g[0], 3)}, ${fmt(-PS.eta * g[1], 3)}).`;
  }
  const tolTxt = PS.tol.toString();
  let stopLine = '';
  if (done && PS_STOP === 'converged') stopLine = `<br><strong class="ok">Stopped: converged.</strong> The slope size fell below the tolerance of ${tolTxt}, so the search is at the bottom of the bowl, the least-squares solution.`;
  else if (done && PS_STOP === 'diverged') stopLine = `<br><strong class="warn">Stopped: diverged.</strong> The cost went up ${PS_RISE_LIMIT} steps in a row: with η = ${PS.eta} each step jumps past the bottom by more than it gains, so the search will never settle. Lower the learning rate.`;
  else if (done) stopLine = `<br><strong class="warn">Stopped: hit the maximum of ${PS.steps} steps before converging.</strong> The slope size is still ${fmt(slope, 4)}, above the tolerance of ${tolTxt}. Allow more steps or use a larger learning rate.`;
  else if (k >= 1 && cost(last) > cost(path[k - 1])) stopLine = `<br><strong class="warn">Going uphill</strong>: this step landed higher on the bowl than the last one. With η = ${PS.eta} each step jumps past the bottom by more than it gains.`;
  document.getElementById('p3-ps-info').innerHTML =
    `<strong>Model:</strong> degree-${S.m.d} polynomial in x = (income − ${fmt(S.m.mu, 2)}) / ${fmt(S.m.s, 2)}. Axes: ${names[0]} and ${names[1]}.${other}<br>` +
    `<strong>Least-squares solution</strong> (cross): ${names[0]} = ${fmt(bhat[0], 4)}, ${names[1]} = ${fmt(bhat[1], 4)}, C(β̂) = ${fmt(cmin, 4)}.<br>` + stepLine + stopLine;
  document.getElementById('p3-ps-count').textContent = `Step ${k}` + (done ? ` (stopped: ${PS_STOP === 'converged' ? 'converged' : PS_STOP === 'diverged' ? 'diverged' : 'step limit'})` : '') + `. Stops when the slope size is below ${tolTxt}, after ${PS_RISE_LIMIT} uphill steps in a row, or at ${PS.steps} steps.`;
  /* the formulas, with this step's numbers plugged in */
  const d = S.m.d, sub = s => s.replace(/β(\d)/g, 'β<sub>$1</sub>');
  const costTxt = d === 1 ? 'C(β) = (1/n) Σ (y<sub>i</sub> − β<sub>0</sub> − β<sub>1</sub>x<sub>i</sub>)<sup>2</sup>'
    : `C(β) = (1/n) Σ (y<sub>i</sub> − β<sub>0</sub> − β<sub>1</sub>x<sub>i</sub> − β<sub>2</sub>x<sub>i</sub><sup>2</sup>${d > 2 ? ' − …' : ''})<sup>2</sup>`;
  const sm = v => (v !== 0 && Math.abs(v) < 5e-4 ? v.toExponential(1) : fmt(v, 3)), pair = q => `(${sm(q[0])}, ${sm(q[1])})`, nm = `(${sub(names[0])}, ${sub(names[1])})`;
  let live;
  if (k === 0) live = `Step 0: start at ${nm} = ${pair(last)}. Take a step (or show the answer) to see the rule with numbers.`;
  else { const g = grad(path[k - 1]); live = `Step ${k}: ${nm} = ${pair(path[k - 1])} − ${PS.eta} × ${pair(g)} = <strong>${pair(last)}</strong>`; }
  document.getElementById('p3-ps-formula').innerHTML =
    `<div class="f-row"><span class="f-lab">Cost being minimized</span><span>${costTxt}</span></div>` +
    `<div class="f-row"><span class="f-lab">One step of gradient descent</span><span>β<sub>new</sub> = β − η ∇C(β)  (move against the slope, scaled by the learning rate η)</span></div>` +
    `<div class="f-row live"><span class="f-lab">With your numbers</span><span>${live}</span></div>` +
    (!shown('ps') ? `<div class="f-row"><span class="f-lab">Learning rate for this bowl</span><span>Is there a best learning rate? Try a few, then press <strong>Show me the best step size</strong>.</span></div>` :
    `<div class="f-row"><span class="f-lab">Learning rate for this bowl</span><span>best η = 1/(λ<sub>1</sub> + λ<sub>2</sub>) ≈ <strong>${fmt(PS_BEST.best, 3)}</strong> (fewest steps); η above 1/λ<sub>1</sub> ≈ <strong>${fmt(PS_BEST.max, 3)}</strong> diverges. Yours: ${PS.eta}${Math.abs(PS.eta - PS_BEST.best) <= 0.0005 ? ' (the best, rounded)' : PS.eta >= PS_BEST.max ? ' (too big: diverges)' : PS.eta > PS_BEST.best ? ' (bigger than best: overshoots, then settles)' : ' (smaller than best: safe but slower)'}.</span></div>`);
  /* the status card: where the walk is, in plain words */
  const errNow = cost(last), toGo = errNow - cmin, st = document.getElementById('p3-ps-status');
  const going = k >= 1 && cost(last) > cost(path[k - 1]);
  let cls, pill, tip;
  if (done && PS_STOP === 'converged') { cls = 'ok'; pill = `✓ Reached the bottom in ${k} step${k === 1 ? '' : 's'}`; tip = 'This is the best line: no other intercept and slope has a lower error. Try a different step size and see how many steps it takes.'; }
  else if (done && PS_STOP === 'diverged') { cls = 'bad'; pill = '✕ Overshooting: the step size is too big'; tip = 'Each step jumps past the bottom and lands higher up the other side, so the walk never settles. Make the step size smaller.'; }
  else if (done) { cls = 'limit'; pill = `Ran out of steps (${k})`; tip = 'Still walking downhill, but the steps are too small to get there in time. Use a bigger step size, or allow more steps in step 3.'; }
  else if (k === 0) { cls = ''; pill = 'Ready at your starting guess'; tip = 'Press ▶ Run to watch the walk, or Step once to take one step.'; }
  else { cls = going ? 'bad' : ''; pill = going ? `Step ${k}: went uphill` : `Walking downhill… step ${k}`; tip = going ? 'That step overshot the bottom. Watch whether it settles or keeps bouncing.' : 'Each step moves against the slope. The error keeps shrinking.'; }
  st.className = `ps-status ${cls}`;
  st.innerHTML = `<span class="pill">${pill}</span><div class="nums"><div class="key"><span>Error now</span><b>${fmt(errNow, 4)}</b></div><div><span>Lowest possible</span><b>${fmt(cmin, 4)}</b></div><div><span>Still to go</span><b>${toGo < 5e-5 ? '0.0000' : fmt(toGo, 4)}</b></div></div><p class="tip">${tip}</p>`;
  document.getElementById('p3-ps-mapnote').textContent = S.m.d === 1 ? 'Each spot is one line: an intercept β0 and a slope β1.'
    : `Each spot sets ${names[0]} and ${names[1]}; the other coefficients stay at their least-squares values.`;
  document.getElementById('p3-ps-run').textContent = PS_TIMER ? '❚❚ Pause' : '▶ Run';
  document.getElementById('p3-ps-b0-label').textContent = `Starting ${names[0]}`;
  document.getElementById('p3-ps-b1-label').textContent = `Starting ${names[1]}`;
  const optOpt = document.querySelector('#p3-ps-model option[value="opt"]');
  optOpt.textContent = REG_FIT.optDeg === 1 ? 'Optimal polynomial (degree 1: same as above)' : `Optimal polynomial (degree ${REG_FIT.optDeg}), axes β1 and β2`;
}

let renderPart3ParamSync = () => {};
function renderPart3Param() {
  const ids = { model: 'p3-ps-model', b0: 'p3-ps-b0', b1: 'p3-ps-b1', eta: 'p3-ps-eta', steps: 'p3-ps-steps', tol: 'p3-ps-tol' };
  const sync = () => {
    for (const [k, id] of Object.entries(ids)) document.getElementById(id).value = PS[k];
    document.getElementById('p3-ps-eta-out').textContent = PS.eta; document.getElementById('p3-ps-steps-out').textContent = PS.steps;
    document.getElementById('p3-ps-always').checked = PS.always;
  };
  for (const [k, id] of Object.entries(ids)) {
    const el = document.getElementById(id);
    el.addEventListener('input', () => {
      PS[k] = k === 'model' ? el.value : +el.value;
      if (k === 'model') {   /* sensible starting points for each map */
        if (el.value === 'deg1') { PS.b0 = PS_DEFAULTS.b0; PS.b1 = PS_DEFAULTS.b1; }
        else { PS.b0 = 0; PS.b1 = 1; }
        sync();
      }
      document.getElementById('p3-ps-eta-out').textContent = PS.eta; document.getElementById('p3-ps-steps-out').textContent = PS.steps;
      psStop();   /* keep the same step on screen; with 'Always show the answer' the full path redraws */
      renderParamSpace();
    });
  }
  const alwaysEl = document.getElementById('p3-ps-always');
  const manual = () => { PS.always = false; alwaysEl.checked = false; };   /* Run, Step and Start over switch to watching step by step */
  alwaysEl.addEventListener('change', () => { psStop(); PS.always = alwaysEl.checked; renderParamSpace(); });
  document.getElementById('p3-ps-run').addEventListener('click', () => { if (PS_TIMER) psStop(); else { manual(); psRun(); } renderParamSpace(); });
  document.getElementById('p3-ps-step').addEventListener('click', () => { psStop(); if (PS.always) PS.shown = 0; manual(); PS.shown = Math.min(PS.shown + 1, PS_PATHLEN); renderParamSpace(); });
  document.getElementById('p3-ps-answer').addEventListener('click', () => { psStop(); PS.shown = PS_PATHLEN; renderParamSpace(); });
  document.getElementById('p3-ps-best').addEventListener('click', () => { if (!PS_BEST) return; psStop(); REVEAL.ps = true; PS.eta = +PS_BEST.best.toFixed(3); sync(); renderParamSpace(); });
  /* a random start: 2 to 6 units from the bottom of the bowl, in a random direction, so the walk is always on the map.
     Only the starting guess is random; the bowl and its bottom (least squares) do not change. */
  document.getElementById('p3-ps-random').addEventListener('click', () => {
    const { bhat } = paramSpaceSetup(), ang = Math.random() * 2 * Math.PI, rad = 2 + 4 * Math.random();
    PS.b0 = Math.round((bhat[0] + rad * Math.cos(ang)) * 10) / 10; PS.b1 = Math.round((bhat[1] + rad * Math.sin(ang)) * 10) / 10;
    psStop(); if (!PS.always) PS.shown = 0; sync(); renderParamSpace();
  });
  document.getElementById('p3-ps-reset').addEventListener('click', () => { psStop(); manual(); PS.shown = 0; renderParamSpace(); });
  document.getElementById('p3-ps-restore').addEventListener('click', e => { e.preventDefault(); psStop(); REVEAL.ps = false; Object.assign(PS, PS_DEFAULTS); sync(); renderParamSpace(); });
  document.addEventListener('reg-fit-changed', e => { if (!(e.detail && e.detail.only === 'spline')) renderParamSpace(); });
  renderPart3ParamSync = sync;
  sync(); renderParamSpace();
}

/* Run: one tick every 0.15 seconds until a stopping rule fires; long searches move several steps per tick */
function psRun() {
  PS.always = false; const a = document.getElementById('p3-ps-always'); if (a) a.checked = false;
  if (PS.shown >= PS_PATHLEN) PS.shown = 0;   /* finished: run again from the start */
  PS_TIMER = setInterval(() => {
    if (PS.shown >= PS_PATHLEN) { psStop(); renderParamSpace(); return; }
    PS.shown = Math.min(PS_PATHLEN, PS.shown + Math.max(1, Math.ceil(Math.min(PS.steps, PS_PATHLEN) / 200)));   /* long searches take bigger strides: a Run lasts about 30 s at most */
    renderParamSpace();
  }, 150);
}
function psStop() { if (PS_TIMER) { clearInterval(PS_TIMER); PS_TIMER = null; } }
