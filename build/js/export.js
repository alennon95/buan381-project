/* =====================================================================
   EXPORT — every number the page computes, for the replication scripts
   One row per number: name, value. The R and Python scripts compute the
   same names from the same rows and print value, page value and difference.
   Exports the current settings; the scripts are written for the defaults.
   ===================================================================== */
function collectPageValues() {
  const out = [], put = (name, v) => out.push([name, typeof v === 'number' ? +v.toPrecision(12) : v]);

  /* Part 1: descriptive statistics, all counties */
  const regNum = ['life_exp', ...REG_IN];
  for (const k of regNum) { const v = REG.map(r => r[k]); put(`reg_desc.${k}.mean`, mean(v)); put(`reg_desc.${k}.median`, median(v)); put(`reg_desc.${k}.sd`, sd(v)); }
  for (const k of REG_IN) put(`reg_desc.corr_life_exp.${k}`, corr(REG.map(r => r[k]), REG.map(r => r.life_exp)));

  /* Parts 2 and 3: regression models and benchmark */
  const r = REG_FIT.res;
  put('reg.n_train', REG_SPLIT.train.length); put('reg.n_hold', REG_SPLIT.hold.length);
  put('reg.poly_mean', r.deg1.model.mu); put('reg.poly_sd', r.deg1.model.s);
  for (const id of ['deg1', 'deg2', 'deg3', 'deg4', 'spline', 'linear', 'tree']) {
    const m = r[id].model;
    if (m.beta) m.beta.forEach((b, k) => put(`reg.${id}.beta${k}`, b));
    put(`reg.${id}.e_in`, r[id].ins); put(`reg.${id}.e_cv`, r[id].cv); put(`reg.${id}.e_out`, r[id].ho);
  }
  r.spline.model.knots.interior.forEach((t, j) => put(`reg.spline.knot${j + 1}`, t));
  put('reg.tree.leaves', r.tree.model.nLeaves);
  put('reg.tree.root_input', REG_IN[r.tree.model.root.j]); put('reg.tree.root_threshold', r.tree.model.root.t);
  put('reg.optimal_degree', REG_FIT.optDeg); put('reg.selected', REG_FIT.best);

  /* Part 4: tuning and regularization */
  const R = REG_TUNE;
  for (const m of ['poly', 'linear']) for (const meth of ['ridge', 'lasso']) {
    const T = R[m][meth], b = T.best, f = T.fits[b], p = `reg_tune.${m}.${meth}`;
    put(`${p}.lambda`, T.grid[b]); put(`${p}.e_in`, T.ins[b]); put(`${p}.e_cv`, T.cv[b]); put(`${p}.e_out`, T.ho[b]);
    f.bs.forEach((v, j) => put(`${p}.bstd${j + 1}`, v));
    f.orig.forEach((v, j) => put(`${p}.borig${j}`, v));
  }
  for (const m of ['spline', 'tree']) {
    const T = R[m];
    T.grid.forEach((g, i) => { put(`reg_tune.${m}.${g}.e_in`, T.ins[i]); put(`reg_tune.${m}.${g}.e_cv`, T.cv[i]); put(`reg_tune.${m}.${g}.e_out`, T.ho[i]); });
    put(`reg_tune.${m}.best`, T.grid[T.best]);
  }

  /* Part 5: descriptive statistics, all students */
  for (const k of CLS_VARS.filter(v => v.role !== 'ID').map(v => v.key)) { const v = CLS.map(r => r[k]); put(`cls_desc.${k}.mean`, mean(v)); put(`cls_desc.${k}.median`, median(v)); put(`cls_desc.${k}.sd`, sd(v)); }
  for (const k of CLS_IN) put(`cls_desc.corr_dropout.${k}`, corr(CLS.map(r => r[k]), CLS.map(r => r.dropout)));

  /* Parts 6 and 7: classification models and benchmark */
  const c = CLS_FIT.res;
  put('cls.n_train', CLS_SPLIT.train.length); put('cls.n_hold', CLS_SPLIT.hold.length);
  for (const id of ['lpm', 'logit', 'probit']) c[id].model.beta.forEach((b, k) => put(`cls.${id}.beta${k}`, b));
  for (const id of ['lpm', 'logit', 'probit', 'knn']) {
    const x = c[id];
    put(`cls.${id}.in.acc`, x.ins.acc); put(`cls.${id}.in.auc`, x.ins.auc);
    put(`cls.${id}.cv.acc`, x.cvAcc); put(`cls.${id}.cv.auc`, x.cvAuc);
    put(`cls.${id}.out.acc`, x.ho.acc); put(`cls.${id}.out.auc`, x.ho.auc);
    for (const q of ['tp', 'tn', 'fp', 'fn', 'sens', 'spec']) put(`cls.${id}.out.${q}`, x.ho[q]);
  }
  put('cls.selected', CLS_FIT.best);

  /* Part 8: tuning and regularization */
  const C = CLS_TUNE;
  for (const m of ['lpm', 'logit']) for (const meth of ['ridge', 'lasso']) {
    const T = C[m][meth], b = T.best, p = `cls_tune.${m}.${meth}`;
    put(`${p}.lambda`, T.grid[b]); put(`${p}.cv.acc`, T.cv[b]); put(`${p}.cv.auc`, T.cvAuc[b]);
    put(`${p}.out.acc`, T.ho[b]); put(`${p}.out.auc`, T.hoAuc[b]);
    T.fits[b].bs.forEach((v, j) => put(`${p}.bstd${j + 1}`, v));
  }
  const K = C.knn;
  put('cls_tune.knn.k', K.grid[K.best]); put('cls_tune.knn.cv.acc', K.cv[K.best]); put('cls_tune.knn.cv.auc', K.cvAuc[K.best]);
  put('cls_tune.knn.out.acc', K.ho[K.best]); put('cls_tune.knn.out.auc', K.hoAuc[K.best]);
  return out;
}

function setupExport() {
  document.querySelectorAll('button.dl-script').forEach(b => b.addEventListener('click', () => {
    const text = document.getElementById(b.dataset.src).textContent;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' })); a.download = b.dataset.name;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }));
  document.querySelectorAll('button.copy-script').forEach(b => b.addEventListener('click', () => {
    const text = document.getElementById(b.dataset.src).textContent, st = b.parentElement.querySelector('.copy-status');
    const done = ok => { st.textContent = ok ? 'Copied.' : 'Copy is blocked here; use Download instead.'; };
    try { navigator.clipboard.writeText(text).then(() => done(true), () => done(false)); } catch (err) { done(false); }
  }));
  const btn = document.getElementById('dl-values'), st = document.getElementById('dl-status');
  btn.addEventListener('click', () => {
    if (!REG_TUNE || !CLS_TUNE || REG_FIT.res.tree.cv == null) { st.textContent = 'Still computing; try again in a moment.'; return; }
    downloadCSV('page_values.csv', ['name', 'value'], collectPageValues());
    st.textContent = `Downloaded. Settings: regression seed ${REG_SPLIT.seed}, classification seed ${CLS_SPLIT.seed}.`;
  });
}
