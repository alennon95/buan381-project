/* =====================================================================
   GUESS FIRST, THEN "SHOW ME THE ANSWER"
   Each activity hides its answer (the tuned value, the selected model,
   the verdict in the "where to stop" box) until the reader asks for it.
   While hidden, the box only turns teal, "You found it", once the reader
   has moved the control and landed on the best setting themselves.
   Show me the answer jumps there, says how far the reader's last setting
   was from it, and outlines the cross-validated number that decides it.
   Reset restores the activity's defaults and hides the answer again.
   ===================================================================== */
const REVEAL = { p3sel: false, p3knots: false, p4: false, p7sel: false, p8: false, ps: false };
/* Quiz mode is off by default, so every display the project guide requires (the highlighted selected
   model, the tuned-value line, the summary tables) shows. Turning it on hides those until asked. */
let QUIZ = false;
const shown = key => !QUIZ || REVEAL[key];
let KNOT_TOUCHED = false;

const ANSWERS = {
  p3sel: {
    show: () => {
      const r = REG_FIT.res, b = REG_FIT.best, o = REG_FIT.optDeg;
      return `Answer: the optimal polynomial is degree ${o}, and the lowest cross-validated error overall belongs to the ${r[b].def.name.toLowerCase()} (${fmt(r[b].cv, 4)}). The outlined cells are the ones that decide it: the cross-validated error column, not the holdout column.`;
    },
    reset: () => document.getElementById('p3-restore').click(),
    redraw: () => { renderBenchTable(); renderSelectionText(); renderDegreePlot(); },
  },
  p3knots: {
    show: () => {
      const T = REG_TUNE.spline, cv = T.cv.slice(0, 5), best = cv.indexOf(Math.min(...cv)) + 1, prev = REG_SETTINGS.knots;
      const el = document.getElementById('p3-knots');
      if (prev !== best) { el.value = best; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }
      return `Answer: ${best} bend point${best > 1 ? 's' : ''}, with the lowest cross-validated error (${fmt(cv[best - 1], 4)}).` +
        (prev !== best ? ` Your setting, ${prev}, had ${fmt(cv[prev - 1], 4)}: ${fmt(cv[prev - 1] - cv[best - 1], 4)} higher.` : ' You were already there.');
    },
    reset: () => { KNOT_TOUCHED = false; document.getElementById('p3-curves-restore').click(); },
    redraw: () => renderKnotMeter(),
  },
  p4: {
    show: () => {
      const T = curTune(), k = curK(), b = T.best;
      P4.idx[P4.model] = T.kind === 'pen' ? b : T.grid[b]; syncP4Controls();
      return `Answer: ${settingLabel(T, b)} has the lowest cross-validated error, ${fmt(T.cv[b], 4)}.` +
        (k !== b ? ` Your setting, ${settingLabel(T, k)}, had ${fmt(T.cv[k], 4)}: ${fmt(T.cv[k] - T.cv[b], 4)} higher.` : ' You were already there.');
    },
    reset: () => { P4.touched = false; document.getElementById('p4-restore').click(); },
    redraw: () => { renderP4Main(); renderP4Summary(); },
  },
  p7sel: {
    show: () => {
      const r = CLS_FIT.res, b = CLS_FIT.best;
      return `Answer: ${MODEL_NAMES[b]}, with the highest cross-validated accuracy (${fmt(100 * r[b].cvAcc, 2)}%). The outlined cells decide it: the cross-validated accuracy column, not the holdout column.`;
    },
    reset: () => document.getElementById('p7-restore').click(),
    redraw: () => renderClsBench(),
  },
  p8: {
    show: () => {
      if (!CLS_TUNE) return 'Still computing; try again in a moment.';
      const T = curT8(), k = curK8(), b = T.best, pct = v => `${fmt(100 * v, 2)}%`;
      P8.idx[P8.model] = T.kind === 'pen' ? b : T.grid[b]; syncP8();
      return `Answer: ${label8(T, b)} has the highest cross-validated accuracy, ${pct(T.cv[b])} (misclassification rate ${pct(1 - T.cv[b])}).` +
        (k !== b ? ` Your setting, ${label8(T, k)}, had ${pct(T.cv[k])}: ${fmt(100 * (T.cv[b] - T.cv[k]), 2)} points lower.` : ' You were already there.');
    },
    reset: () => { P8.touched = false; document.getElementById('p8-restore').click(); },
    redraw: () => { if (CLS_TUNE) { renderP8Main(); renderP8Summary(); } },
  },
};

function setupReveal() {
  const quiz = document.getElementById('quiz-mode');
  quiz.checked = false;
  quiz.addEventListener('change', () => {
    QUIZ = quiz.checked;
    for (const k in REVEAL) REVEAL[k] = false;
    KNOT_TOUCHED = false; P4.touched = false; P8.touched = false;
    document.querySelectorAll('.answer-msg').forEach(m => { m.textContent = ''; });
    document.body.classList.toggle('quiz-on', QUIZ);
    for (const k in ANSWERS) ANSWERS[k].redraw();
    renderParamSpace();
  });
  document.querySelectorAll('.answer-bar').forEach(bar => {
    const key = bar.dataset.key, A = ANSWERS[key];
    bar.innerHTML = `<button type="button" class="show-answer">Show me the answer</button> <button type="button" class="secondary reset-act">Reset</button><div class="answer-msg" aria-live="polite"></div>`;
    const msg = bar.querySelector('.answer-msg');
    bar.querySelector('.show-answer').addEventListener('click', () => {
      REVEAL[key] = true; msg.textContent = A.show(); A.redraw();
    });
    bar.querySelector('.reset-act').addEventListener('click', () => {
      REVEAL[key] = false; msg.textContent = ''; A.reset(); A.redraw();
    });
  });
}

/* "Explain Like I'm Five": a fold-out, plain-language explainer under each activity panel */
function setupEli5(text) {
  const used = new Set();
  document.querySelectorAll('section.part').forEach(sec => sec.querySelectorAll('h3').forEach(h => {
    const key = `${sec.id}|${h.textContent.trim()}`;
    if (!text[key] || used.has(key)) return;
    used.add(key);
    const box = h.closest('.tab-pane') || h.closest('.panel') || h.parentElement;
    const d = document.createElement('details'); d.className = 'eli5';
    d.innerHTML = `<summary>Explain Like I'm Five</summary><p>${text[key]}</p>`;
    /* a panel whose secondary charts sit in tabs: put the panel's own explanation right under
       its own content (before the tabs), so it never stacks on the active tab's explanation */
    const tabs = box.classList.contains('panel') ? box.querySelector(':scope > .tabset') : null;
    if (tabs) box.insertBefore(d, tabs); else box.appendChild(d);
  }));
  const missing = Object.keys(text).filter(k => !used.has(k));
  if (missing.length) console.warn('ELI5 text with no matching panel:', missing);
}
