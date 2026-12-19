/* =====================================================================
   PARTITION PANEL — shared by the regression (Part 3) and classification (Part 7) tasks
   Holds a split state that later panels read; fires `cfg.event` when it changes.
   ===================================================================== */
function makeSplitState(def) {
  return Object.assign({ defaults: def }, def, { train: [], hold: [], fold: [], Keff: def.K });
}

function computeSplit(st, n, event) {
  const p = partitionRows(n, st.share, st.seed, st.method);
  st.train = p.train; st.hold = p.hold;
  st.Keff = st.loo ? p.train.length : st.K;
  st.fold = assignFolds(p.train, st.Keff, st.seed);
  document.dispatchEvent(new CustomEvent(event));
}

/* cfg: { prefix, data, state, event, unit, plot(st), fileTag, allowLOO } */
function renderPartitionPanel(cfg) {
  const st = cfg.state, P = cfg.prefix, $ = id => document.getElementById(`${P}-${id}`);
  const seedEl = $('seed'), lockEl = $('lock'), shareEl = $('share'), shareOut = $('share-out'), kEl = $('k'), looEl = $('loo');
  const methodEls = [...document.querySelectorAll(`input[name="${P}-method"]`)];
  const recompute = () => computeSplit(st, cfg.data.length, cfg.event);
  const sync = () => {
    seedEl.value = st.seed; shareEl.value = Math.round(st.share * 100); shareOut.textContent = `${Math.round(st.share * 100)}%`;
    kEl.value = st.K; kEl.disabled = !!st.loo; if (looEl) looEl.checked = !!st.loo;
    methodEls.forEach(el => { el.checked = el.value === st.method; });
  };
  const draw = () => {
    const nT = st.train.length, nH = st.hold.length, actual = 100 * nT / (nT + nH), target = 100 * st.share;
    $('counts').innerHTML =
      `Training <strong>${fmtInt(nT)}</strong> + holdout <strong>${fmtInt(nH)}</strong> = <strong>${fmtInt(nT + nH)}</strong> ${cfg.unit}` +
      (nT + nH === cfg.data.length ? ' ✓' : ' ✗ (does not match the total)') +
      ` · actual training share <strong>${fmt(actual, 1)}%</strong>` +
      (st.method === 'coin' ? ` (target ${fmt(target, 0)}%, off by ${fmt(actual - target, 1)} points)` : '') +
      ` · ${st.loo ? `leave-one-out: K = n = ${fmtInt(nT)}` : `K = ${st.K} folds of about ${fmtInt(Math.round(nT / st.K))} training rows each`}`;
    cfg.plot(st);
  };
  seedEl.addEventListener('change', () => { const s = parseInt(seedEl.value, 10); if (s > 0) { st.seed = s; recompute(); } else seedEl.value = st.seed; });
  $('repart').addEventListener('click', () => { if (!lockEl.checked) st.seed = newRandomSeed(); sync(); recompute(); });
  shareEl.addEventListener('input', () => { shareOut.textContent = `${shareEl.value}%`; });
  shareEl.addEventListener('change', () => { st.share = shareEl.value / 100; recompute(); });
  kEl.addEventListener('change', () => { const k = Math.max(2, Math.min(20, parseInt(kEl.value, 10) || 5)); st.K = k; kEl.value = k; recompute(); });
  methodEls.forEach(el => el.addEventListener('change', () => { if (el.checked) { st.method = el.value; recompute(); } }));
  if (looEl) looEl.addEventListener('change', () => { st.loo = looEl.checked; kEl.disabled = looEl.checked; recompute(); });
  $('restore').addEventListener('click', e => {
    e.preventDefault(); Object.assign(st, st.defaults); lockEl.checked = false; sync(); recompute();
  });
  $('download').addEventListener('click', () => {
    const foldOf = new Map(st.train.map((r, i) => [r, st.fold[i]]));
    const rows = cfg.data.map((r, i) => [i + 1, foldOf.has(i) ? 'train' : 'holdout', foldOf.has(i) ? foldOf.get(i) : '']);
    downloadCSV(`${cfg.fileTag}_partition_${st.method}_seed${st.seed}_train${Math.round(st.share * 100)}_K${st.Keff}.csv`, ['row', 'set', 'fold'], rows);
  });
  document.addEventListener(cfg.event, () => {
    draw();
    console.log(`${cfg.fileTag} partition (${st.method}) at seed ${st.seed}, training share ${st.share}: ${st.train.length} training rows (1-based row numbers below)`);
    console.log(JSON.stringify(st.train.map(i => i + 1)));
  });
  st.ui = { sync, recompute, lockEl };
  sync(); recompute();
}

/* ---------- Regression partition (Part 3) ---------- */
const REG_SPLIT = makeSplitState({ seed: 381, share: 0.70, K: 5, loo: false, method: 'exact' });
function renderPart3Partition() {
  renderPartitionPanel({ prefix: 'p3', data: REG, state: REG_SPLIT, event: 'reg-split-changed', unit: 'counties', fileTag: 'regression',
    plot: st => {
      const key = window.REG_KEY_INPUT, kv = REG_VARS.find(v => v.key === key);
      const pts = [
        ...st.train.map(i => ({ x: REG[i][key], y: REG[i].life_exp, color: COLORS.train, shape: 'dot', title: `${REG[i].county}, ${REG[i].state} · training · ${kv.label}: ${fmtVal(key, REG[i][key])} · Life expectancy: ${fmtVal('life_exp', REG[i].life_exp)}` })),
        ...st.hold.map(i => ({ x: REG[i][key], y: REG[i].life_exp, color: COLORS.hold, shape: 'triangle', title: `${REG[i].county}, ${REG[i].state} · holdout · ${kv.label}: ${fmtVal(key, REG[i][key])} · Life expectancy: ${fmtVal('life_exp', REG[i].life_exp)}` })),
      ];
      scatterPlot(document.getElementById('p3-part-fig'), { points: pts, xLabel: `${kv.label} (${kv.units})`, yLabel: 'Life expectancy (years)', r: 2.4, opacity: 0.5, ariaLabel: 'Partition of counties into training and holdout' });
      document.getElementById('p3-part-legend').innerHTML = legendHTML([
        { label: `Training (${fmtInt(st.train.length)})`, color: COLORS.train }, { label: `Holdout (${fmtInt(st.hold.length)})`, color: COLORS.hold, shape: 'triangle' }]);
    } });
}
