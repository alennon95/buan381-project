/* =====================================================================
   PART 3 — The parameter-space bowl in 3D
   The same cost surface as the contour map, drawn as a bowl you can rotate
   (drag, or the arrow keys). Height is the cost C(β) above its minimum; the
   cross marks the least-squares solution at the bottom. The gradient descent
   path, its start, its end marker (converged / diverged / step limit) and the
   uphill steps match the contour map, and Run / Step once move both together.
   Hand-drawn on a canvas with a simple rotation and projection: no libraries.
   ===================================================================== */
const BOWL = { yaw: -0.65, pitch: 0.55, view: null };
const BOWL_DEFAULT = { yaw: -0.65, pitch: 0.55 };

function setBowlView(v) { BOWL.view = v; drawBowl(); }

function drawBowl() {
  const cv = document.getElementById('p3-bowl'); if (!cv || !BOWL.view) return;
  const V = BOWL.view, dpr = window.devicePixelRatio || 1;
  const W = Math.max(280, Math.round(cv.clientWidth || 560)), H = Math.round(W * 0.66);
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = `${H}px`; }
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);

  /* world coordinates: u, v in [-1, 1] across the map's window; height h = cost above the minimum, scaled so the window's corners reach 1 */
  const cx = (V.xD[0] + V.xD[1]) / 2, hx = (V.xD[1] - V.xD[0]) / 2, cy = (V.yD[0] + V.yD[1]) / 2, hy = (V.yD[1] - V.yD[0]) / 2;
  const zTop = Math.max(...[[-1, -1], [1, 1], [-1, 1], [1, -1]].map(([a, b]) => V.cost([cx + a * hx, cy + b * hy]) - V.cmin)) || 1;
  const toW = q => [(q[0] - cx) / hx, (q[1] - cy) / hy, Math.min(1.35, (V.cost(q) - V.cmin) / zTop)];
  const cy_ = Math.cos(BOWL.yaw), sy_ = Math.sin(BOWL.yaw), ce = Math.cos(BOWL.pitch), se = Math.sin(BOWL.pitch);
  const scale = W * 0.3, ox = W / 2, oy = H * 0.62, ZS = 0.95;
  /* rotate about the vertical axis, then look down at angle `pitch`: screen up = y·sin + z·cos, depth toward the viewer = −y·cos + z·sin */
  const P = ([u, v, h]) => { const x1 = u * cy_ - v * sy_, y1 = u * sy_ + v * cy_, z = h * ZS;
    return { x: ox + x1 * scale, y: oy - (y1 * se + z * ce) * scale, d: -y1 * ce + z * se }; };

  /* axes from the corner, drawn behind the surface; their labels go on top afterwards */
  const AX = [[[-1, -1, 0], [1.15, -1, 0], V.names[0]], [[-1, -1, 0], [-1, 1.15, 0], V.names[1]], [[-1, -1, 0], [-1, -1, 1.15], 'cost']];
  ctx.strokeStyle = '#6B7F96'; ctx.lineWidth = 1.2;
  for (const [a, b] of AX) { const p1 = P(a), p2 = P(b); ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke(); }

  /* surface: a grid of small patches, drawn far to near */
  const N = 26, g = [];
  for (let i = 0; i <= N; i++) { g.push([]); for (let j = 0; j <= N; j++) { const u = -1 + 2 * i / N, v = -1 + 2 * j / N; g[i].push({ w: [u, v, Math.min(1.35, (V.cost([cx + u * hx, cy + v * hy]) - V.cmin) / zTop)] }); } }
  for (const row of g) for (const c of row) c.p = P(c.w);
  const quads = [];
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const q = [g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j + 1]];
    quads.push({ q, d: q.reduce((s, c) => s + c.p.d, 0) / 4, h: q.reduce((s, c) => s + c.w[2], 0) / 4 });
  }
  quads.sort((a, b) => a.d - b.d);
  const lo = [45, 212, 191], hi = [30, 45, 62];   /* bright bottom fading to the dark canvas at the rim */
  for (const Q of quads) {
    const t = Math.min(1, Math.sqrt(Q.h)), col = lo.map((c, k) => Math.round(c + (hi[k] - c) * t));
    ctx.beginPath(); Q.q.forEach((c, k) => (k ? ctx.lineTo(c.p.x, c.p.y) : ctx.moveTo(c.p.x, c.p.y))); ctx.closePath();
    ctx.fillStyle = `rgba(${col.join(',')},0.92)`; ctx.fill();
    ctx.strokeStyle = 'rgba(0,0,0,0.30)'; ctx.lineWidth = 0.7; ctx.stroke();
  }

  ctx.fillStyle = '#E6EDF3'; ctx.font = '12px system-ui, sans-serif';
  for (const [, b, label] of AX) { const p2 = P(b); ctx.fillText(label, p2.x + 4, p2.y + 4); }

  /* least-squares solution at the bottom */
  const b0 = P(toW(V.bhat)); ctx.strokeStyle = '#E6EDF3'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(b0.x - 7, b0.y); ctx.lineTo(b0.x + 7, b0.y); ctx.moveTo(b0.x, b0.y - 7); ctx.lineTo(b0.x, b0.y + 7); ctx.stroke();

  /* the gradient descent path, drawn on top: yellow solid downhill, vermilion dashed uphill */
  const pts = V.path.map(q => P(toW(q).map((c, k) => (k === 2 ? c + 0.012 : c))));
  ctx.lineWidth = 2.5;
  for (let i = 1; i < pts.length; i++) {
    ctx.strokeStyle = V.upAt(i) ? '#D55E00' : '#F0E442'; ctx.setLineDash(V.upAt(i) ? [5, 3] : []);
    ctx.beginPath(); ctx.moveTo(pts[i - 1].x, pts[i - 1].y); ctx.lineTo(pts[i].x, pts[i].y); ctx.stroke();
  }
  ctx.setLineDash([]);
  if (pts.length <= 300) pts.forEach((p, i) => { if (!i) return; ctx.fillStyle = V.upAt(i) ? '#D55E00' : '#F0E442'; ctx.beginPath(); ctx.arc(p.x, p.y, 2.4, 0, 2 * Math.PI); ctx.fill(); });
  const s = pts[0]; ctx.fillStyle = '#F0E442'; ctx.strokeStyle = '#131C26'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(s.x, s.y, 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  if (V.done && pts.length > 1) {
    const e = pts[pts.length - 1]; ctx.lineWidth = 3;
    if (V.stop === 'converged') { ctx.strokeStyle = '#56B4E9'; ctx.beginPath(); ctx.arc(e.x, e.y, 10, 0, 2 * Math.PI); ctx.stroke(); }
    else if (V.stop === 'diverged') { ctx.strokeStyle = '#D55E00'; ctx.beginPath(); ctx.moveTo(e.x - 8, e.y - 8); ctx.lineTo(e.x + 8, e.y + 8); ctx.moveTo(e.x + 8, e.y - 8); ctx.lineTo(e.x - 8, e.y + 8); ctx.stroke(); }
    else { ctx.strokeStyle = '#9FB0C2'; ctx.strokeRect(e.x - 7, e.y - 7, 14, 14); }
  }
}

function setupBowl() {
  const cv = document.getElementById('p3-bowl'); if (!cv) return;
  let drag = null;
  cv.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, yaw: BOWL.yaw, pitch: BOWL.pitch }; cv.setPointerCapture(e.pointerId); cv.classList.add('dragging'); });
  cv.addEventListener('pointermove', e => {
    if (!drag) return;
    BOWL.yaw = drag.yaw + (e.clientX - drag.x) * 0.01;
    BOWL.pitch = Math.max(0.12, Math.min(1.5, drag.pitch - (e.clientY - drag.y) * 0.01));
    drawBowl();
  });
  const end = () => { drag = null; cv.classList.remove('dragging'); };
  cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
  cv.addEventListener('keydown', e => {
    const step = 0.08, k = e.key;
    if (k === 'ArrowLeft') BOWL.yaw -= step; else if (k === 'ArrowRight') BOWL.yaw += step;
    else if (k === 'ArrowUp') BOWL.pitch = Math.min(1.5, BOWL.pitch + step); else if (k === 'ArrowDown') BOWL.pitch = Math.max(0.12, BOWL.pitch - step);
    else return;
    e.preventDefault(); drawBowl();
  });
  document.getElementById('p3-bowl-reset').addEventListener('click', () => { Object.assign(BOWL, BOWL_DEFAULT); drawBowl(); });
  document.getElementById('p3-bowl-top').addEventListener('click', () => { BOWL.yaw = 0; BOWL.pitch = 1.5; drawBowl(); });
  window.addEventListener('resize', drawBowl);
}
