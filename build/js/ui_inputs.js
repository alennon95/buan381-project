/* =====================================================================
   SLIDERS: a typed number box beside every slider, and smoother dragging
   - Each range input gets a number box. Typing a value (Enter or leaving
     the box) moves the slider and runs the same update as dragging.
   - Sliders that pick from a list (the λ grid, depths, k) show the actual
     value in the box; a typed value snaps to the nearest value on the list.
   - While dragging, updates are drawn at most once per screen frame.
   ===================================================================== */
const SLIDER_MAPS = {
  /* index sliders: box shows the grid value; typed values snap to the nearest grid point */
  'p4-slider': () => (typeof REG_TUNE !== 'undefined' && REG_TUNE ? curTune() : null),
  'p8-slider': () => (typeof CLS_TUNE !== 'undefined' && CLS_TUNE ? curT8() : null),
};

function nearestGridIndex(grid, v, isPen) {
  if (isPen) {
    if (!(v > 0)) return 0;
    let b = 1, bd = Infinity;
    for (let i = 1; i < grid.length; i++) { const d = Math.abs(Math.log(grid[i]) - Math.log(v)); if (d < bd) { bd = d; b = i; } }
    return v < grid[1] / 2 ? 0 : b;                     /* far below the smallest positive λ: λ = 0 */
  }
  let b = 0; grid.forEach((g, i) => { if (Math.abs(g - v) < Math.abs(grid[b] - v)) b = i; });
  return b;
}

function setupNumberBoxes() {
  const boxes = [];
  document.querySelectorAll('input[type=range]').forEach(range => {
    const box = document.createElement('input');
    box.type = 'number'; box.className = 'range-num'; box.setAttribute('aria-label', `${range.id} value`);
    const map = SLIDER_MAPS[range.id];
    if (!map) { box.min = range.min; box.max = range.max; box.step = range.step || 'any'; } else box.step = 'any';
    range.insertAdjacentElement('afterend', box);
    const shown = () => {
      if (!map) return range.value;
      const T = map(); if (!T) return range.value;
      const v = T.grid[+range.value];
      return T.kind === 'pen' ? String(+v.toPrecision(3)) : String(v);
    };
    const apply = () => {
      let v = parseFloat(box.value); if (!isFinite(v)) { box.value = shown(); return; }
      if (map) { const T = map(); if (!T) return; range.value = nearestGridIndex(T.grid, v, T.kind === 'pen'); }
      else range.value = Math.min(+range.max, Math.max(+range.min, v));
      range.dispatchEvent(new Event('input', { bubbles: true }));
      range.dispatchEvent(new Event('change', { bubbles: true }));
      box.value = shown();
    };
    box.addEventListener('change', apply);
    box.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); apply(); box.blur(); } });
    box.value = shown();
    boxes.push({ range, box, shown });
  });
  /* keep each box in step with its slider, including changes made by buttons and "Show me" */
  setInterval(() => { for (const b of boxes) if (document.activeElement !== b.box) { const s = b.shown(); if (b.box.value !== s) b.box.value = s; } }, 250);

  /* draw at most once per frame while dragging: hold back extra 'input' events and replay the latest */
  const pending = new Map();
  document.addEventListener('input', e => {
    const el = e.target;
    if (!(el instanceof HTMLInputElement) || el.type !== 'range' || el._replaying) return;
    e.stopImmediatePropagation();
    if (pending.has(el)) return;
    pending.set(el, requestAnimationFrame(() => {
      pending.delete(el); el._replaying = true;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el._replaying = false;
    }));
  }, true);
}

/* Highlight the nav link of the Part currently on screen */
function setupActiveNav() {
  const links = new Map([...document.querySelectorAll('nav.parts a[href^="#part"]')].map(a => [a.getAttribute('href').slice(1), a]));
  const io = new IntersectionObserver(entries => {
    for (const en of entries) if (en.isIntersecting) { links.forEach(a => a.classList.remove('active')); const a = links.get(en.target.id); if (a) a.classList.add('active'); }
  }, { rootMargin: '-45% 0px -50% 0px' });
  document.querySelectorAll('section.part').forEach(s => io.observe(s));
}

/* ---------- Tabs inside a panel ----------
   Secondary charts sit in tabs so each exercise shows one or two visuals at a time.
   A pane that a model does not have (for example coefficient paths for a tree) is
   hidden by its own render code; its tab hides with it, and the set falls back to
   the reader's last choice if visible, otherwise the first visible pane. */
function activateTab(set, pane) {
  set.querySelectorAll(':scope > .tab-list > .tab').forEach(b => {
    const on = b.dataset.pane === pane.id;
    b.setAttribute('aria-selected', on ? 'true' : 'false'); b.tabIndex = on ? 0 : -1;
  });
  set.querySelectorAll(':scope > .tab-pane').forEach(p => p.classList.toggle('active', p === pane));
}
function setupTabs() {
  document.querySelectorAll('.tabset').forEach(set => {
    const btns = [...set.querySelectorAll(':scope > .tab-list > .tab')];
    const pane = b => document.getElementById(b.dataset.pane);
    set.dataset.pref = btns[0].dataset.pane;
    btns.forEach((b, i) => {
      b.addEventListener('click', () => { set.dataset.pref = b.dataset.pane; activateTab(set, pane(b)); });
      b.addEventListener('keydown', ev => {
        if (ev.key !== 'ArrowRight' && ev.key !== 'ArrowLeft') return;
        const vis = btns.filter(x => !x.hidden), j = vis.indexOf(b);
        const nx = vis[(j + (ev.key === 'ArrowRight' ? 1 : vis.length - 1)) % vis.length];
        nx.focus(); nx.click(); ev.preventDefault();
      });
    });
    const sync = () => {
      btns.forEach(b => { const h = pane(b).hidden; if (b.hidden !== h) b.hidden = h; });
      const pref = document.getElementById(set.dataset.pref);
      const target = pref && !pref.hidden ? pref : btns.map(pane).find(p => !p.hidden);
      const act = set.querySelector(':scope > .tab-pane.active');
      if (target && target !== act) activateTab(set, target);
    };
    /* watch only the panes themselves, so updating the tab buttons cannot re-trigger it */
    const mo = new MutationObserver(sync);
    btns.forEach(b => mo.observe(pane(b), { attributes: true, attributeFilter: ['hidden'] }));
    sync();
  });
}
/* Open every tab that contains el (used by "Show me" buttons) */
function showInTabs(el) {
  for (let p = el.closest('.tab-pane'); p; p = p.parentElement.closest('.tab-pane')) {
    const set = p.closest('.tabset'); if (p.hidden) continue;
    set.dataset.pref = p.id; activateTab(set, p);
  }
}

/* ---------- Affordances: "Interactive" badges, "Modified" flags, author-input tags ----------
   Purely visual. Defaults are read once every model has finished its first fit, so a value
   the page itself sets at start-up never counts as a change. */
function setupAffordances() {
  /* badge on every panel that holds an adjustable control */
  document.querySelectorAll('main .panel').forEach(p => {
    const h = p.querySelector(':scope > h3');
    if (h && !h.querySelector('.ia-badge') && p.querySelector('input:not([type=hidden]), select'))
      h.insertAdjacentHTML('beforeend', '<span class="ia-badge" title="This panel has controls you can change">Interactive</span>');
  });
  /* byline still shows the placeholder name */
  const by = document.getElementById('byline-name');
  if (by && /Your Name/.test(by.textContent)) by.classList.add('needs-author');

  const ctls = [...document.querySelectorAll('main input, main select')].filter(el =>
    !el.closest('.submit-check') && !el.classList.contains('range-num') && el.type !== 'hidden');
  const val = el => (el.type === 'checkbox' || el.type === 'radio') ? el.checked : el.value;
  const holder = el => el.type === 'radio' ? (el.closest('fieldset') || el.parentElement)
    : (el.closest('label') || (el.id && document.querySelector(`label[for="${el.id}"]`)) || el.parentElement);
  let defaults = null;
  const restores = [...document.querySelectorAll('a.restore')].map(a => ({ a, scope: a.closest('.controls, .filterbar-inline, .panel') }));
  const refresh = () => {
    if (!defaults) return;
    const changedHolders = new Set();
    ctls.forEach((el, i) => {
      const mod = val(el) !== defaults[i];
      if (el.type !== 'radio') el.classList.toggle('ctl-modified', mod);
      if (mod) changedHolders.add(holder(el));
    });
    ctls.forEach(el => { const h = holder(el); if (h) h.classList.toggle('is-modified', changedHolders.has(h)); });
    restores.forEach(({ a, scope }) => {
      const on = !!scope && ctls.some(el => scope.contains(el) && el.classList.contains('ctl-modified') || (el.type === 'radio' && scope.contains(el) && changedHolders.has(holder(el))));
      a.classList.toggle('is-active', on);
      a.title = on ? 'Some settings here differ from their defaults' : '';
    });
  };
  let queued = false;
  const later = () => { if (queued) return; queued = true; setTimeout(() => { queued = false; refresh(); }, 30); };
  ['input', 'change', 'click', 'keyup'].forEach(t => document.addEventListener(t, later, true));
  setInterval(refresh, 700);              /* also catches changes made by code (Restore defaults, Show me, refits) */
  const start = () => {
    if (typeof CLS_TUNE === 'undefined' || !CLS_TUNE || typeof REG_TUNE === 'undefined' || !REG_TUNE) return setTimeout(start, 250);
    setTimeout(() => { defaults = ctls.map(val); refresh(); }, 400);
  };
  start();
}
