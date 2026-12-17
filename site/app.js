// ropt playground: thin UI over the raw wasm ABI exported by crates/ropt-web.
const $ = (id) => document.getElementById(id);
const TERMINATION = ['running', 'gradient tolerance', 'step tolerance', 'cost tolerance',
  'no progress', 'iteration limit', 'numerical error'];
const fmt = (v, d = 4) => (Number.isFinite(v) ? (Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0)
  ? v.toExponential(d - 1) : v.toPrecision(d)) : '–');

let wasm;
const mem = () => wasm.memory.buffer;
function f64s(ptr, n) { return new Float64Array(mem(), ptr, n); }
function u32s(ptr, n) { return new Uint32Array(mem(), ptr, n); }
function lastError() {
  return new TextDecoder().decode(new Uint8Array(mem(), wasm.ropt_error_ptr(), wasm.ropt_error_len()));
}
function withString(text, fn) {
  const bytes = new TextEncoder().encode(text);
  const ptr = wasm.ropt_alloc(bytes.length);
  new Uint8Array(mem(), ptr, bytes.length).set(bytes);
  try { return fn(ptr, bytes.length); } finally { wasm.ropt_free(ptr, bytes.length); }
}

// ---------------------------------------------------------------- canvas utils
function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

function drawChart(canvas, values, flags, label) {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#8b949e'; ctx.font = '11px system-ui';
  ctx.fillText(label, 10, 15);
  const pts = values.map((v) => Math.log10(Math.max(v, 1e-30))).filter(Number.isFinite);
  if (pts.length < 1) return;
  let lo = Math.min(...pts), hi = Math.max(...pts);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const pad = { l: 46, r: 12, t: 22, b: 16 };
  const X = (i) => pad.l + (values.length <= 1 ? 0 : i / (values.length - 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (hi - v) / (hi - lo) * (h - pad.t - pad.b);
  ctx.strokeStyle = '#30363d'; ctx.lineWidth = 1; ctx.fillStyle = '#8b949e';
  for (let k = Math.ceil(lo); k <= Math.floor(hi); k += Math.max(1, Math.ceil((hi - lo) / 4))) {
    ctx.beginPath(); ctx.moveTo(pad.l, Y(k)); ctx.lineTo(w - pad.r, Y(k)); ctx.stroke();
    ctx.fillText(`1e${k}`, 8, Y(k) + 4);
  }
  ctx.strokeStyle = '#f0883e'; ctx.lineWidth = 2; ctx.beginPath();
  values.forEach((v, i) => { const y = Y(Math.log10(Math.max(v, 1e-30))); i ? ctx.lineTo(X(i), y) : ctx.moveTo(X(i), y); });
  ctx.stroke();
  values.forEach((v, i) => {
    ctx.fillStyle = flags && !flags[i] ? '#ff6b6b' : '#f0883e';
    ctx.beginPath(); ctx.arc(X(i), Y(Math.log10(Math.max(v, 1e-30))), flags && !flags[i] ? 3.5 : 2.2, 0, 7); ctx.fill();
  });
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === t));
  document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === t.dataset.tab));
  requestAnimationFrame(() => {
    if (t.dataset.tab === 'slam') { drawGraph(); drawPgChart(); } else if (t.dataset.tab === 'fn') { drawFunction(); if (fn.trace.length) updateFnStats(); } else { loadBench(); }
  });
}));

// ================================================================= pose graph
const pg = {
  sourceText: null, worldSeed: 1, poses: null, truth: null, edges: null, n: 0,
  view: { cx: 0, cy: 0, scale: 1 }, autoFit: true, running: false, done: false,
  costs: [], accepted: [], busy: false,
};
const pgCanvas = $('pg-canvas');

function bindRange(id, digits = 3) {
  const el = $(id), out = $(`${id}-out`);
  const show = () => { out.textContent = String(Number(Number(el.value).toFixed(digits))); };
  el.addEventListener('input', show); show();
  return el;
}
bindRange('n', 0); bindRange('sr'); bindRange('lc', 2); bindRange('it'); bindRange('ir');

function showError(msg) { const e = $('pg-error'); e.hidden = !msg; e.textContent = msg || ''; }

async function loadSource() {
  const ds = $('dataset').value;
  $('synth-opts').hidden = ds !== 'synthetic';
  if (ds === 'synthetic') { pg.sourceText = null; return; }
  if (ds === 'upload') return; // handled by the file input
  $('s-status').textContent = 'downloading…';
  const res = await fetch(`data/${ds}`);
  if (!res.ok) throw new Error(`failed to fetch ${ds}: ${res.status}`);
  pg.sourceText = await res.text();
}

function prepare() {
  stopRun();
  showError('');
  const ds = $('dataset').value;
  let ok;
  if (ds === 'synthetic') {
    ok = wasm.pg_generate(+$('n').value, 0.05 * (+$('sr').value / 0.03), +$('sr').value, +$('lc').value, pg.worldSeed);
  } else {
    if (pg.sourceText == null) { $('s-status').textContent = 'choose a file'; return; }
    ok = withString(pg.sourceText, (p, l) => wasm.pg_parse(p, l));
  }
  if (ok < 0) { showError(lastError()); return; }
  const mode = +$('init').value;
  wasm.pg_reseed(mode, +$('it').value, +$('ir').value, pg.worldSeed * 7919 + 13);
  const huber = +$('loss').value;
  const t0 = performance.now();
  if (wasm.pg_start(+$('solver').value, huber) < 0) { showError(lastError()); pg.n = 0; drawGraph(); return; }
  pg.n = wasm.pg_pose_count();
  const ne = wasm.pg_edge_count();
  pg.edges = u32s(wasm.pg_edges_ptr(), ne * 3).slice();
  const tp = wasm.pg_truth_ptr();
  pg.truth = tp ? f64s(tp, pg.n * 3).slice() : null;
  pg.poses = f64s(wasm.pg_poses_ptr(), pg.n * 3).slice();
  pg.done = false;
  const c0 = wasm.pg_initial_cost();
  pg.costs = [c0]; pg.accepted = [true];
  $('truth-key').hidden = !pg.truth;
  $('s-it').textContent = '0'; $('s-cost').textContent = fmt(c0);
  $('s-damp').textContent = '–'; $('s-gain').textContent = '–'; $('s-acc').textContent = '–';
  $('s-ms').textContent = `${(performance.now() - t0).toFixed(0)} ms setup`;
  let closures = 0; for (let i = 2; i < pg.edges.length; i += 3) closures += pg.edges[i];
  $('s-status').textContent = `${pg.n} poses · ${ne} edges (${closures} loops)`;
  pg.autoFit = true; fitView(true);
  drawGraph(); drawPgChart();
}

function stepOnce() {
  if (!pg.n || pg.done) return false;
  const t0 = performance.now();
  const r = wasm.pg_step();
  const ms = performance.now() - t0;
  if (r < 0) { showError(lastError()); pg.done = true; stopRun(); return false; }
  const s = f64s(wasm.pg_step_ptr(), 11);
  const [it, cost, , acc, damp, gain, , , lin, done, term] = s;
  pg.poses = f64s(wasm.pg_poses_ptr(), pg.n * 3).slice();
  pg.costs.push(cost); pg.accepted.push(!!acc);
  $('s-it').textContent = String(it);
  $('s-cost').textContent = fmt(cost);
  $('s-damp').textContent = fmt(damp, 3);
  $('s-gain').textContent = fmt(gain, 3);
  $('s-acc').textContent = acc ? 'accepted' : 'rejected';
  $('s-acc').style.color = acc ? '' : 'var(--bad)';
  $('s-ms').textContent = `${ms.toFixed(1)} ms${lin ? ` · ${lin} CG` : ''}`;
  if (done) {
    pg.done = true;
    $('s-status').textContent = `converged: ${TERMINATION[term] || term} · cost ${fmt(pg.costs[0])} → ${fmt(cost)}`;
  } else {
    $('s-status').textContent = 'optimizing…';
  }
  drawGraph(); drawPgChart();
  return !done;
}

function stopRun() { pg.running = false; $('run').textContent = '▶ Optimize'; }
async function run() {
  if (pg.running) { stopRun(); return; }
  if (pg.done) prepare();
  pg.running = true; $('run').textContent = '⏸ Pause';
  while (pg.running) {
    await new Promise((r) => setTimeout(r, $('slow').checked ? 450 : 16));
    if (!pg.running) break;
    if (!stepOnce()) break;
  }
  stopRun();
}

function bounds(arr) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < arr.length; i += 3) {
    x0 = Math.min(x0, arr[i]); x1 = Math.max(x1, arr[i]);
    y0 = Math.min(y0, arr[i + 1]); y1 = Math.max(y1, arr[i + 1]);
  }
  return { x0, x1, y0, y1 };
}
function fitView(snap) {
  if (!pg.poses || !pg.n) return;
  const r = pgCanvas.getBoundingClientRect();
  const b = bounds(pg.poses);
  const w = Math.max(b.x1 - b.x0, 1e-6), h = Math.max(b.y1 - b.y0, 1e-6);
  const target = { cx: (b.x0 + b.x1) / 2, cy: (b.y0 + b.y1) / 2,
    scale: 0.86 * Math.min(r.width / w, r.height / h) };
  const k = snap ? 1 : 0.35;
  pg.view.cx += (target.cx - pg.view.cx) * k;
  pg.view.cy += (target.cy - pg.view.cy) * k;
  pg.view.scale *= Math.pow(target.scale / pg.view.scale, k);
}

function drawGraph() {
  const { ctx, w, h } = fitCanvas(pgCanvas);
  ctx.clearRect(0, 0, w, h);
  if (!pg.n) return;
  if (pg.autoFit) fitView(false);
  const { cx, cy, scale } = pg.view;
  const X = (x) => w / 2 + (x - cx) * scale, Y = (y) => h / 2 - (y - cy) * scale;
  const P = pg.poses, E = pg.edges;
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  if (pg.truth) {
    ctx.strokeStyle = 'rgba(63,185,80,0.35)'; ctx.lineWidth = 3; ctx.beginPath();
    for (let i = 0; i < pg.n; i++) { const x = X(pg.truth[3 * i]), y = Y(pg.truth[3 * i + 1]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(247,120,186,0.55)'; ctx.lineWidth = 1.2; ctx.beginPath();
  for (let k = 0; k < E.length; k += 3) {
    if (!E[k + 2]) continue;
    const a = E[k], b = E[k + 1];
    ctx.moveTo(X(P[3 * a]), Y(P[3 * a + 1])); ctx.lineTo(X(P[3 * b]), Y(P[3 * b + 1]));
  }
  ctx.stroke();
  ctx.strokeStyle = '#58a6ff'; ctx.lineWidth = 1.6; ctx.beginPath();
  for (let k = 0; k < E.length; k += 3) {
    if (E[k + 2]) continue;
    const a = E[k], b = E[k + 1];
    ctx.moveTo(X(P[3 * a]), Y(P[3 * a + 1])); ctx.lineTo(X(P[3 * b]), Y(P[3 * b + 1]));
  }
  ctx.stroke();
  if (pg.n <= 300) {
    const len = 7;
    ctx.strokeStyle = '#e6edf3'; ctx.lineWidth = 1.2; ctx.beginPath();
    for (let i = 0; i < pg.n; i++) {
      const x = X(P[3 * i]), y = Y(P[3 * i + 1]), t = P[3 * i + 2];
      ctx.moveTo(x, y); ctx.lineTo(x + len * Math.cos(t), y - len * Math.sin(t));
    }
    ctx.stroke();
  }
  ctx.fillStyle = '#f0883e';
  ctx.beginPath(); ctx.arc(X(P[0]), Y(P[1]), 5, 0, 7); ctx.fill();
}
function drawPgChart() { drawChart($('pg-chart'), pg.costs, pg.accepted, 'cost ½‖r‖² per LM trial (log scale) · red = rejected trial'); }

// pan / zoom
let drag = null;
pgCanvas.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY }; pgCanvas.setPointerCapture(e.pointerId); });
pgCanvas.addEventListener('pointermove', (e) => {
  if (!drag) return;
  pg.autoFit = false;
  pg.view.cx -= (e.clientX - drag.x) / pg.view.scale;
  pg.view.cy += (e.clientY - drag.y) / pg.view.scale;
  drag = { x: e.clientX, y: e.clientY }; drawGraph();
});
pgCanvas.addEventListener('pointerup', () => { drag = null; });
pgCanvas.addEventListener('wheel', (e) => {
  e.preventDefault(); pg.autoFit = false;
  const r = pgCanvas.getBoundingClientRect();
  const mx = e.clientX - r.left - r.width / 2, my = e.clientY - r.top - r.height / 2;
  const wx = pg.view.cx + mx / pg.view.scale, wy = pg.view.cy - my / pg.view.scale;
  pg.view.scale *= Math.exp(-e.deltaY * 0.0015);
  pg.view.cx = wx - mx / pg.view.scale; pg.view.cy = wy + my / pg.view.scale;
  drawGraph();
}, { passive: false });
pgCanvas.addEventListener('dblclick', () => { pg.autoFit = true; fitView(true); drawGraph(); });

$('dataset').addEventListener('change', async () => {
  if ($('dataset').value === 'upload') { $('synth-opts').hidden = true; $('upload').click(); return; }
  try { await loadSource(); prepare(); } catch (e) { showError(String(e)); }
});
$('upload').addEventListener('change', async () => {
  const f = $('upload').files[0];
  if (!f) return;
  pg.sourceText = await f.text();
  $('init').value = '0';
  prepare();
});
$('new-world').addEventListener('click', () => { pg.worldSeed += 1; prepare(); });
['n', 'sr', 'lc'].forEach((id) => $(id).addEventListener('change', prepare));
['init', 'it', 'ir', 'solver', 'loss'].forEach((id) => $(id).addEventListener('change', prepare));
$('run').addEventListener('click', run);
$('step').addEventListener('click', () => { stopRun(); if (pg.done) prepare(); else stepOnce(); });
$('reset').addEventListener('click', prepare);

// ================================================================= 2D functions
const FUNCS = [
  { name: 'Rosenbrock', box: [-2, 2, -1, 3], start: [-1.2, 1], minima: [[1, 1]],
    r: 'r₁ = 10 (y − x²)\nr₂ = 1 − x' },
  { name: 'Himmelblau', box: [-5.5, 5.5, -5.5, 5.5], start: [0, 0],
    minima: [[3, 2], [-2.805118, 3.131312], [-3.779310, -3.283186], [3.584428, -1.848126]],
    r: 'r₁ = x² + y − 11\nr₂ = x + y² − 7' },
  { name: 'Beale', box: [-4.5, 4.5, -4.5, 4.5], start: [1, 1], minima: [[3, 0.5]],
    r: 'r₁ = 1.5 − x + xy\nr₂ = 2.25 − x + xy²\nr₃ = 2.625 − x + xy³' },
  { name: 'Freudenstein–Roth', box: [-6, 22, -3, 7], start: [0.5, -2], minima: [[5, 4]],
    local: [[11.4128, -0.896805]],
    r: 'r₁ = −13 + x + ((5 − y) y − 2) y\nr₂ = −29 + x + ((y + 1) y − 14) y' },
];
const fn = { problem: 0, heat: null, heatKey: '', trace: [], shown: 0, anim: 0, term: 0 };
const fnCanvas = $('fn-canvas');

function heatmap(problem, w, h) {
  const key = `${problem}:${w}x${h}`;
  if (fn.heatKey === key) return fn.heat;
  const [x0, x1, y0, y1] = FUNCS[problem].box;
  const nx = Math.min(480, Math.max(40, Math.round(w / 2))), ny = Math.min(480, Math.max(40, Math.round(h / 2)));
  const g = f64s(wasm.fn_grid(problem, x0, x1, y0, y1, nx, ny), nx * ny).slice();
  let lo = Infinity, hi = -Infinity;
  for (const v of g) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  lo = Math.max(lo, hi - 14);
  const off = new OffscreenCanvas(nx, ny); const octx = off.getContext('2d');
  const img = octx.createImageData(nx, ny);
  for (let i = 0; i < g.length; i++) {
    const t = Math.min(1, Math.max(0, (g[i] - lo) / (hi - lo)));
    const band = (Math.floor(t * 24) % 2) ? 0.9 : 1;
    const [r, gg, b] = colormap(t).map((c) => c * band);
    img.data.set([r, gg, b, 255], i * 4);
  }
  octx.putImageData(img, 0, 0);
  fn.heat = off; fn.heatKey = key;
  return off;
}
function colormap(t) { // compact perceptual dark-to-warm ramp
  const stops = [[13, 8, 135], [84, 2, 163], [139, 10, 165], [185, 50, 137], [219, 92, 104], [244, 136, 73], [254, 188, 43], [240, 249, 33]];
  const s = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(s)), f = s - i;
  return stops[i].map((a, k) => a + (stops[i + 1][k] - a) * f).map((v) => v * 0.8);
}

function drawFunction() {
  const { ctx, w, h } = fitCanvas(fnCanvas);
  if (w < 2 || h < 2) return; // panel hidden
  const F = FUNCS[fn.problem];
  const [x0, x1, y0, y1] = F.box;
  const X = (x) => (x - x0) / (x1 - x0) * w, Y = (y) => (y1 - y) / (y1 - y0) * h;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heatmap(fn.problem, w, h), 0, 0, w, h);
  ctx.fillStyle = 'rgba(255,255,255,0.75)'; ctx.font = '12px system-ui';
  ctx.fillText(`${F.name}: cost = ½ Σ rᵢ²  ·  click to start`, 10, 18);
  for (const [mx, my] of F.minima) { star(ctx, X(mx), Y(my), '#3fb950'); }
  for (const [mx, my] of F.local || []) { star(ctx, X(mx), Y(my), '#8b949e'); }
  const T = fn.trace;
  if (!T.length) return;
  const n = Math.min(fn.shown, T.length / 6);
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2; ctx.beginPath();
  let started = false;
  for (let i = 0; i < n; i++) {
    if (!T[6 * i + 3]) continue;
    const px = X(T[6 * i]), py = Y(T[6 * i + 1]);
    started ? ctx.lineTo(px, py) : ctx.moveTo(px, py); started = true;
  }
  ctx.stroke();
  for (let i = 0; i < n; i++) {
    const px = X(T[6 * i]), py = Y(T[6 * i + 1]);
    if (!T[6 * i + 3]) {
      ctx.strokeStyle = '#ff6b6b'; ctx.lineWidth = 2;
      const r = 4 + 2 * Math.min(6, (n - i)); ctx.globalAlpha = 0.5;
      ctx.beginPath(); ctx.arc(px, py, r, 0, 7); ctx.stroke(); ctx.globalAlpha = 1;
    } else {
      ctx.fillStyle = i === 0 ? '#58a6ff' : '#ffffff';
      ctx.beginPath(); ctx.arc(px, py, i === 0 ? 6 : 3, 0, 7); ctx.fill();
    }
  }
}
function star(ctx, x, y, color) {
  ctx.fillStyle = color; ctx.beginPath();
  for (let k = 0; k < 10; k++) {
    const r = k % 2 ? 3.5 : 8, a = -Math.PI / 2 + k * Math.PI / 5;
    ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a));
  }
  ctx.closePath(); ctx.fill();
}

function solveFrom(x, y) {
  const rows = wasm.fn_trace(fn.problem, x, y, +$('fn-algo').value);
  fn.trace = f64s(wasm.fn_trace_ptr(), rows * 6).slice();
  fn.term = wasm.fn_termination();
  fn.shown = 1;
  cancelAnimationFrame(fn.anim);
  let last = 0;
  const tick = (t) => {
    if (t - last > 90) { fn.shown += 1; last = t; updateFnStats(); drawFunction(); }
    if (fn.shown < rows) fn.anim = requestAnimationFrame(tick);
  };
  updateFnStats(); drawFunction();
  fn.anim = requestAnimationFrame(tick);
}
function updateFnStats() {
  const T = fn.trace, total = T.length / 6, n = Math.min(fn.shown, total);
  const costs = [], flags = [];
  let rej = 0;
  for (let i = 0; i < n; i++) { costs.push(T[6 * i + 2]); flags.push(!!T[6 * i + 3]); if (!T[6 * i + 3]) rej++; }
  const i = n - 1;
  $('f-it').textContent = `${n - 1} / ${total - 1}`;
  $('f-rej').textContent = String(rej);
  $('f-x').textContent = `(${fmt(T[6 * i])}, ${fmt(T[6 * i + 1])})`;
  $('f-cost').textContent = fmt(T[6 * i + 2]);
  $('f-term').textContent = n === total ? (TERMINATION[fn.term] || '–') : 'animating…';
  drawChart($('fn-chart'), costs, flags, 'cost per trial (log scale) · red = rejected, λ increased');
}
function selectProblem() {
  fn.problem = +$('fn-problem').value;
  $('fn-residuals').textContent = FUNCS[fn.problem].r;
  const [sx, sy] = FUNCS[fn.problem].start;
  solveFrom(sx, sy);
}
fnCanvas.addEventListener('click', (e) => {
  const r = fnCanvas.getBoundingClientRect();
  const [x0, x1, y0, y1] = FUNCS[fn.problem].box;
  solveFrom(x0 + (e.clientX - r.left) / r.width * (x1 - x0), y1 - (e.clientY - r.top) / r.height * (y1 - y0));
});
$('fn-problem').addEventListener('change', selectProblem);
$('fn-algo').addEventListener('change', () => {
  const T = fn.trace; if (T.length) solveFrom(T[0], T[1]);
});


// ================================================================= vs GTSAM & Ceres
// Archived native medians (site/benchmarks.json, written by
// benchmarks/batch_gtsam/site_summary.py) plus optional live ropt-in-wasm runs.
const bench = { data: null, loading: null, live: {}, running: false };
const fmtMs = (ms) => (ms >= 100 ? ms.toFixed(0) : ms >= 10 ? ms.toFixed(1) : ms.toFixed(2)) + ' ms';

function loadBench() {
  if (!bench.loading) {
    bench.loading = fetch('benchmarks.json').then((r) => {
      if (!r.ok) throw new Error(`benchmarks.json: ${r.status}`);
      return r.json();
    }).then((d) => { bench.data = d; renderBench(); })
      .catch((e) => { $('b-chart').textContent = `Could not load benchmark results: ${e.message}`; });
  }
  return bench.loading;
}

function benchRows(tol, ds) {
  const d = bench.data, res = d.results[tol][ds.id];
  const rows = d.variants.filter((v) => res[v.id]).map((v) => ({ ...v, ...res[v.id] }));
  const live = bench.live[`${tol}/${ds.id}`];
  if (live) rows.splice(1, 0, { id: 'ropt-wasm', label: 'ropt LM (this browser)', family: 'ropt', alt: true, ...live });
  return rows;
}

function showTip(ev, html) {
  let tip = document.querySelector('.b-tip');
  if (!tip) { tip = document.createElement('div'); tip.className = 'b-tip'; document.body.appendChild(tip); }
  tip.innerHTML = html; tip.hidden = false;
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  tip.style.left = `${x}px`; tip.style.top = `${ev.clientY + 14}px`;
}
function hideTip() { const tip = document.querySelector('.b-tip'); if (tip) tip.hidden = true; }

function costText(r) {
  if (r.objective === 'gtsam') return `final cost ${fmt(r.cost, 9)} (GTSAM Pose2 objective; scores ${fmt(r.ropt_cost, 9)} in ropt's)`;
  return `final cost ${fmt(r.cost, 9)}`;
}

function renderBench() {
  const d = bench.data; if (!d) return;
  const tol = $('b-tol').value;
  $('b-meta').innerHTML = d.meta.join(' ');
  const chart = $('b-chart'); chart.innerHTML = '';
  const table = ['<table><thead><tr><th>Dataset</th><th>Solver</th><th>median</th><th>vs ropt</th><th>ropt faster (rounds)</th><th>iterations</th><th>final cost (ropt objective)</th><th>timed solves</th></tr></thead><tbody>'];
  for (const ds of d.datasets) {
    const rows = benchRows(tol, ds);
    const ropt = rows.find((r) => r.id === 'ropt-lm');
    const max = Math.max(...rows.map((r) => r.ms));
    const g = document.createElement('div'); g.className = 'b-group';
    const w = d.wins[tol][ds.id];
    g.innerHTML = `<h3>${ds.label}<small>${ds.poses.toLocaleString()} poses · ${ds.edges.toLocaleString()} edges</small></h3>`;
    for (const r of rows) {
      const ratio = r.ms / ropt.ms;
      const rel = r.id === 'ropt-lm' ? '' : r.id === 'ropt-wasm' ? `<em>${ratio.toFixed(2)}× native</em>` : `<em>${ratio.toFixed(2)}×</em>`;
      const row = document.createElement('div'); row.className = 'b-row';
      row.innerHTML = `<span class="b-name">${r.label}</span><span class="b-track"><span class="b-bar ${r.family}${r.alt ? ' alt' : ''}" style="width:${(100 * r.ms / max).toFixed(2)}%"></span></span><span class="b-val">${fmtMs(r.ms)}${rel}</span>`;
      const won = w.faster_than[r.id];
      const tip = `<b>${r.label}</b> · ${ds.label}<br>median ${fmtMs(r.ms)} over ${r.samples} timed solves`
        + (won == null ? '' : `<br>ropt faster in ${won}/${w.rounds} paired rounds`)
        + `<br>${r.iterations} iterations · ${costText(r)}${r.note ? `<br>${r.note}` : ''}`;
      row.addEventListener('mousemove', (ev) => showTip(ev, tip));
      row.addEventListener('mouseleave', hideTip);
      g.appendChild(row);
      const cost = r.objective === 'gtsam' ? r.ropt_cost : r.cost;
      table.push(`<tr><td>${ds.label}</td><td>${r.label}</td><td>${fmtMs(r.ms)}</td><td>${r.id === 'ropt-lm' ? '1.00×' : `${ratio.toFixed(2)}×`}</td><td>${won == null ? '–' : `${won}/${w.rounds}`}</td><td>${r.iterations}</td><td>${cost == null ? '–' : fmt(cost, 10)}</td><td>${r.samples}</td></tr>`);
    }
    chart.appendChild(g);
  }
  table.push('</tbody></table>');
  $('b-table').innerHTML = table.join('');
  $('b-legend').innerHTML = d.variants.map((v) => `<span><i class="b-bar ${v.family}${v.alt ? ' alt' : ''}" style="position:static;display:inline-block"></i>${v.label}${v.detail ? ` — ${v.detail}` : ''}</span>`).join('')
    + '<span><i class="b-bar ropt alt" style="position:static;display:inline-block"></i>ropt LM in this browser (after you press Run)</span>';
}

async function runBenchLive() {
  if (bench.running || !bench.data) return;
  bench.running = true; $('b-run').disabled = true;
  const tol = $('b-tol').value;
  const tolerance = bench.data.tolerances[tol];
  try {
    for (const ds of bench.data.datasets) {
      $('b-status').textContent = `fetching ${ds.label}…`;
      await new Promise((r) => setTimeout(r, 0));
      const text = await (await fetch(ds.file)).text();
      if (withString(text, (p, l) => wasm.pg_parse(p, l)) < 0 || wasm.pg_bench_prepare() < 0) throw new Error(lastError());
      const times = [];
      let info;
      for (let k = 0; k < 4; k++) {
        $('b-status').textContent = `${ds.label}: solve ${k + 1}/4…`;
        await new Promise((r) => setTimeout(r, 0));
        const t0 = performance.now();
        if (wasm.pg_bench_solve(tolerance) < 0) throw new Error(lastError());
        const ms = performance.now() - t0;
        if (k > 0) times.push(ms);
        info = f64s(wasm.pg_step_ptr(), 4).slice();
      }
      times.sort((a, b) => a - b);
      bench.live[`${tol}/${ds.id}`] = { ms: times[1], iterations: info[0], cost: info[2], samples: 3, objective: 'ropt',
        note: `WebAssembly in ${navigator.userAgent.match(/(Firefox|Edg|Chrome|Safari)\/[\d.]+/)?.[0] || 'this browser'}, not pinned; browser timers may be coarse` };
      renderBench();
    }
    $('b-status').textContent = 'done — hover a bar for details';
  } catch (e) {
    $('b-status').textContent = `failed: ${e.message || e}`;
  } finally {
    bench.running = false; $('b-run').disabled = false;
  }
}
$('b-tol').addEventListener('change', renderBench);
$('b-run').addEventListener('click', runBenchLive);

window.addEventListener('resize', () => { drawGraph(); drawPgChart(); drawFunction(); if (fn.trace.length) updateFnStats(); });

// ---------------------------------------------------------------- boot
(async () => {
  try {
    const res = await fetch('ropt_web.wasm');
    const { instance } = await WebAssembly.instantiate(await res.arrayBuffer(), {});
    wasm = instance.exports;
    // Deep links used by the README: #intel, #csail, #rosenbrock, #himmelblau, #beale, #freudenstein.
    const link = location.hash.slice(1).toLowerCase();
    const datasets = { intel: 'intel943.g2o', csail: 'csail1045.g2o', loop: 'loop4.g2o' };
    const problems = ['rosenbrock', 'himmelblau', 'beale', 'freudenstein'];
    if (datasets[link]) $('dataset').value = datasets[link];
    if (problems.includes(link)) $('fn-problem').value = String(problems.indexOf(link));
    await loadSource();
    prepare();
    selectProblem();
    if (link === 'fn' || problems.includes(link)) document.querySelector('.tab[data-tab=fn]').click();
    if (['bench', 'gtsam', 'ceres', 'compare'].includes(link)) document.querySelector('.tab[data-tab=bench]').click();
  } catch (e) {
    showError(`Failed to start WebAssembly: ${e}`);
  }
})();
