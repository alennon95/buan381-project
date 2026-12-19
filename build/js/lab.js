/* =====================================================================
   GUIDED EXPERIMENTS — "Load these settings" buttons
   Each loader sets the controls an experiment needs, recomputes, and
   scrolls to the panel the experiment is about.
   ===================================================================== */
function setSel(id, value) { const el = document.getElementById(id); el.value = value; el.dispatchEvent(new Event('change')); }
function setRange(id, value) { const el = document.getElementById(id); el.value = value; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }
function setCheck(id, on) { const el = document.getElementById(id); if (el.checked !== on) { el.checked = on; el.dispatchEvent(new Event('change')); } }
function regSplit(o = {}) {
  Object.assign(REG_SPLIT, REG_SPLIT.defaults, o.split || {});
  REG_SPLIT.ui.lockEl.checked = !!o.lock;
  REG_SPLIT.ui.sync(); REG_SPLIT.ui.recompute();
}
function goTo(id) {
  const el = document.getElementById(id); if (!el) return;
  showInTabs(el);
  el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  const box = el.closest('.panel') || el;          /* flash the panel so it is clear where to look */
  box.classList.remove('flash'); void box.offsetWidth; box.classList.add('flash');
}
function p4Set(model, method, idx) {
  P4.touched = true;
  P4.model = model; if (method) P4.method = method; P4.idx[model] = idx;
  syncP4Controls(); renderP4Main();
}

const LOADERS = {
  p7a: () => { const s = document.getElementById('p7-reg-model'); s.value = s.value === 'logit' ? 'knn' : 'logit'; document.getElementById('p7-reg-show-knn').checked = true; s.dispatchEvent(new Event('change')); goTo('p7-reg-fig'); },
  p8a: () => { if (!CLS_TUNE) return; P8.touched = true; P8.model = 'knn'; P8.idx.knn = 49; syncP8(); renderP8Main(); goTo('p8-err-fig'); },
  p3d: () => {
    regSplit(); ['deg1', 'deg2', 'deg3', 'deg4'].forEach(d => setCheck(`p3-show-${d}`, false)); setCheck('p3-show-spline', true);
    setRange('p3-knots', 3); goTo('p3-curves-fig');
  },
  e13: () => { regSplit(); p4Set('tree', null, 4); goTo('p4-err-fig'); },
};

function setupLab() {
  document.querySelectorAll('button.load').forEach(b => b.addEventListener('click', () => {
    const f = LOADERS[b.dataset.load]; if (f) f();
  }));
}
