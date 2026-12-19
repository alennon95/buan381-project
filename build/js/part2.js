/* =====================================================================
   PART 2 — Regression: the model candidates
   Equations are filled with the estimates from the current training partition.
   ===================================================================== */
const sgn = (v, d = 3) => (v < 0 ? ' − ' : ' + ') + fmt(Math.abs(v), d);

function polyEquation(m) {
  const terms = m.beta.map((b, k) => k === 0 ? fmt(b, 3) : `${sgn(b)}${k === 1 ? 'x' : `x<sup>${k}</sup>`}`).join('');
  return `ŷ = ${terms}`;
}
function splineEquation(m) {
  const terms = m.beta.map((b, k) => k === 0 ? fmt(b, 3) : k === 1 ? `${sgn(b, 4)}·income` : `${sgn(b, 6)}·N<sub>${k + 1}</sub>(income)`).join('');
  return `ŷ = ${terms}`;
}
function linearEquation(m) {
  const names = ['income', 'some_college', 'uninsured', 'unemployment', 'rural'];
  return `ŷ = ${fmt(m.beta[0], 3)}` + m.beta.slice(1).map((b, k) => `${sgn(b, 4)}·${names[k]}`).join('');
}
function treeRules(node, depth = 0) {
  const names = ['income', 'some college', 'uninsured', 'unemployment', 'rural'];
  const unit = j => (j === 0 ? 'k' : '%'), pre = j => (j === 0 ? '$' : '');
  if (node.leaf) return `<li class="leaf">predict <strong>${fmt(node.value, 2)}</strong> years <span class="muted">(${node.n} training counties)</span></li>`;
  const t = `${pre(node.j)}${fmt(node.t, 2)}${unit(node.j)}`;
  return `<li>${names[node.j]} ≤ ${t}<ul>${treeRules(node.left, depth + 1)}</ul></li><li>${names[node.j]} &gt; ${t}<ul>${treeRules(node.right, depth + 1)}</ul></li>`;
}

function renderCandidates() {
  const r = REG_FIT.res, p = r.deg1.model, sp = r.spline.model, tr = r.tree.model;
  const rows = [
    ...[1, 2, 3, 4].map(d => ({ seg: d === 1 ? '1. Optimal polynomial' : '', name: `Degree ${d}`, inputs: 'Income only', eq: polyEquation(r[`deg${d}`].model), np: d + 1,
      why: d === 1 ? 'The Part 1 scatter shows life expectancy rising steeply with income below about $60k and flattening above, so a straight line may be too rigid. Degrees 2 to 4 let the curve bend, and cross-validation decides how much.' : '' })),
    { seg: '2. Spline', name: `Natural cubic spline, ${sp.m} interior knots`, inputs: 'Income only', eq: splineEquation(sp), np: sp.nParams,
      why: 'A polynomial bends everywhere at once. The scatter flattens mainly at high incomes, which a spline can fit piece by piece without disturbing the rest of the curve.' },
    { seg: '3. Linear multivariate', name: 'Linear regression, five inputs', inputs: 'All five', eq: linearEquation(r.linear.model), np: r.linear.model.nParams,
      why: 'Some college is also strongly related to life expectancy (r = 0.60), and uninsured and unemployment are moderately related (r ≈ −0.31 and −0.33). The correlation matrix shows some college and income overlap (r = 0.62), so the gain over income alone may be modest.' },
    { seg: '4. Model of my choice', name: `Regression tree (CART), max depth ${tr.maxDepth}`, inputs: 'All five', eq: `Decision rule: follow the yes/no splits below to a leaf; ŷ = average life expectancy of the training counties in that leaf`, np: `${tr.nLeaves} leaves`,
      why: 'Thresholds such as very low income or very high uninsured rates may matter more than smooth slopes. A tree finds such cutoffs, and combinations of them, on its own.' },
  ];
  document.getElementById('p2-table').innerHTML = `<div class="table-wrap"><table class="data candidates">
    <thead><tr><th>Segment</th><th>Candidate</th><th>Inputs</th><th>Equation or decision rule (estimated on the current training partition)</th><th>Parameters</th><th>Why it is a candidate</th></tr></thead>
    <tbody>${rows.map(o => `<tr><td>${o.seg}</td><td>${o.name}</td><td>${o.inputs}</td><td class="eq">${o.eq}</td><td class="num">${o.np}</td><td>${o.why}</td></tr>`).join('')}</tbody></table></div>
    <p class="caption">ŷ is predicted life expectancy in years. In the polynomials, x = (income − ${fmt(p.mu, 2)}) / ${fmt(p.s, 2)} is income in standard deviations from the training mean; this keeps the powers of income on a similar scale and does not change the predictions. In the spline, income is in $ thousands and N<sub>3</sub>(income) … N<sub>${sp.nParams}</sub>(income) are the natural cubic spline basis functions built from the knots. In the linear model, income is in $ thousands and the other inputs are in percent, so each coefficient is the change in life expectancy for one more $1,000 or one more percentage point, holding the others fixed.</p>`;
  document.getElementById('p2-tree').innerHTML = `<ul class="tree">${treeRules(tr.root)}</ul>`;
}

function renderPart2() {
  document.addEventListener('reg-fit-changed', renderCandidates);
  renderCandidates(); setupTreeViz();
}
