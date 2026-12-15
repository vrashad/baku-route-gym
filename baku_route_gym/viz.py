"""Self-contained HTML animation of typical traffic over a day (no libraries, no network).

Main roads (motorway .. tertiary) are coloured by congestion = speed / the street's
free-flow speed, per 15-minute bucket, for each day type; the rest of the graph is a
dim background. Both directions of a street are drawn side by side.

    python -m baku_route_gym render-traffic --config configs/baku.yaml
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .city import ROAD_CLASSES, City
from .traffic import SnapshotTraffic

MAIN = ("motorway", "trunk", "primary", "secondary", "tertiary")


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def traffic_payload(city: City, snapshots: dict[str, str | Path], car_max_kmh: float = 90.0) -> dict:
    """Everything the page needs, as JSON-able dict (arrays base64-encoded)."""
    x0, y0 = float(city.node_x.min()), float(city.node_y.min())
    xs, ys = city.node_x - x0, city.node_y - y0
    src, dst = city.edge_src, city.edge_dst
    main = np.flatnonzero(np.isin(city.edge_class, [ROAD_CLASSES.index(c) for c in MAIN]))
    # background: every other street once (one direction of each pair)
    rest = np.setdiff1d(np.arange(city.n_edges), main)
    key = np.minimum(src[rest], dst[rest]).astype(np.int64) * city.n_nodes + np.maximum(src[rest], dst[rest])
    rest = rest[np.unique(key, return_index=True)[1]]

    def seg(idx):
        return np.c_[xs[src[idx]], ys[src[idx]], xs[dst[idx]], ys[dst[idx]]].astype(np.float32)

    days, stats, ff = {}, {}, None
    w = city.edge_length[main]
    for name, path in snapshots.items():
        tr = SnapshotTraffic(str(path))
        m = np.clip(tr.data[:, main], 0.0, 1.0)                          # (B, K)
        ff = np.minimum(tr.free_flow_kmh(city)[main], car_max_kmh)
        days[name] = _b64(np.round(m * 255).astype(np.uint8))
        speed = ff[None, :] * m
        stats[name] = dict(
            mean_kmh=np.round((w / speed).sum(1) ** -1 * w.sum(), 2).tolist(),   # harmonic: time-weighted
            jam_share=np.round(((m < 0.5) * w).sum(1) / w.sum(), 4).tolist())
        bucket_seconds = tr.bucket_seconds
    hubs = [dict(name=h.name, x=float(xs[h.node]), y=float(ys[h.node])) for h in city.hubs]
    return dict(city=city.name, width=float(xs.max()), height=float(ys.max()),
                bucket_hours=bucket_seconds / 3600, n_buckets=int(round(24 * 3600 / bucket_seconds)),
                main=_b64(seg(main)), main_class=_b64(city.edge_class[main].astype(np.uint8)),
                main_ff=_b64(ff.astype(np.float32)), rest=_b64(seg(rest)),
                classes=list(ROAD_CLASSES), days=days, stats=stats, hubs=hubs)


def write_traffic_html(city: City, snapshots: dict[str, str | Path], out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(traffic_payload(city, snapshots), separators=(",", ":"))
    out.write_text(_TEMPLATE.replace("__DATA__", data).replace("__CITY__", city.name.title()), encoding="utf-8")
    return out


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__CITY__ traffic over a day</title>
<style>
  html,body{margin:0;height:100%;background:#0b0e14;color:#e6e9ef;font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;overflow:hidden}
  canvas#map{position:absolute;inset:0;width:100%;height:100%;cursor:grab}
  canvas#map.drag{cursor:grabbing}
  .panel{position:absolute;background:rgba(16,20,28,.88);border:1px solid #232a36;border-radius:10px;padding:14px 16px;backdrop-filter:blur(6px)}
  #info{top:16px;left:16px;width:300px}
  #info h1{font-size:15px;font-weight:600;margin:0 0 2px}
  #info .sub{color:#8b93a3;font-size:12px;margin-bottom:10px}
  #clock{font-size:44px;font-weight:300;letter-spacing:1px;font-variant-numeric:tabular-nums}
  .kpis{display:flex;gap:18px;margin:6px 0 10px}
  .kpi b{display:block;font-size:20px;font-weight:500;font-variant-numeric:tabular-nums}
  .kpi span{color:#8b93a3;font-size:12px}
  #chart{width:100%;height:90px;display:block}
  .seg{display:flex;gap:4px;margin-top:10px}
  .seg button{flex:1;background:#1a202b;color:#c9cfda;border:1px solid #2a3240;border-radius:6px;padding:6px 0;font:inherit;font-size:12px;cursor:pointer}
  .seg button.on{background:#2b3a55;border-color:#4a6fa5;color:#fff}
  #controls{bottom:16px;left:50%;transform:translateX(-50%);display:flex;align-items:center;gap:12px;padding:10px 14px}
  #controls button{background:#2b3a55;color:#fff;border:0;border-radius:6px;width:38px;height:32px;font-size:15px;cursor:pointer}
  #controls input[type=range]{width:min(52vw,560px);accent-color:#4a6fa5}
  #controls select{background:#1a202b;color:#c9cfda;border:1px solid #2a3240;border-radius:6px;padding:5px;font:inherit;font-size:12px}
  #legend{top:16px;right:16px;font-size:12px;color:#aab2c0;width:190px}
  #legend .bar{height:8px;border-radius:4px;margin:6px 0 3px;background:linear-gradient(90deg,#7a0a14,#d7301f,#f46d2b,#fdbf3b,#a6d96a,#1a9850)}
  #legend .ends{display:flex;justify-content:space-between}
  #tip{position:absolute;pointer-events:none;background:rgba(10,13,19,.95);border:1px solid #2a3240;border-radius:6px;padding:6px 9px;font-size:12px;display:none;white-space:nowrap}
  .hint{color:#6c7486;font-size:11px;margin-top:8px}
  @media (max-width:760px){
    #info{width:auto;right:16px;padding:10px 12px}
    #info .sub,.hint,#chart{display:none}
    #clock{font-size:30px}
    .kpis{margin:2px 0 6px}
    .kpi b{font-size:16px}
    #legend{top:auto;bottom:78px;width:170px;padding:8px 10px}
    #controls{left:16px;right:16px;transform:none}
    #controls input[type=range]{width:auto;flex:1}
  }
</style></head><body>
<canvas id="map"></canvas>
<div id="info" class="panel">
  <h1>__CITY__: typical traffic over a day</h1>
  <div class="sub" id="sub"></div>
  <div id="clock">00:00</div>
  <div class="kpis">
    <div class="kpi"><b id="kSpeed">–</b><span>avg speed, main roads</span></div>
    <div class="kpi"><b id="kJam">–</b><span>main roads below half speed</span></div>
  </div>
  <canvas id="chart"></canvas>
  <div class="seg" id="days"></div>
  <div class="hint">drag to pan · wheel to zoom · hover a street</div>
</div>
<div id="controls" class="panel">
  <button id="play" title="play / pause (space)">❚❚</button>
  <input id="time" type="range" min="0" max="1440" step="1" value="360">
  <select id="speed" title="playback speed">
    <option value="0.25">15 min/s</option><option value="0.5">30 min/s</option>
    <option value="1" selected>1 h/s</option><option value="2">2 h/s</option>
  </select>
</div>
<div id="legend" class="panel">
  speed vs the street's free-flow speed
  <div class="bar"></div>
  <div class="ends"><span>jammed</span><span>50%</span><span>free</span></div>
</div>
<div id="tip"></div>
<script>
const D = __DATA__;
const dec = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const MAIN = dec(D.main, Float32Array), REST = dec(D.rest, Float32Array);
const CLS = dec(D.main_class, Uint8Array), FF = dec(D.main_ff, Float32Array);
const K = CLS.length, NB = D.n_buckets, BH = D.bucket_hours;
const DAYS = Object.keys(D.days), M = {};
for (const d of DAYS) M[d] = dec(D.days[d], Uint8Array);
const WIDTH = {motorway: 3.2, trunk: 3.0, primary: 2.4, secondary: 1.8, tertiary: 1.3};
const lw = new Float32Array(K), nx = new Float32Array(K), ny = new Float32Array(K);
for (let k = 0; k < K; k++) {
  lw[k] = WIDTH[D.classes[CLS[k]]] || 1;
  const dx = MAIN[4*k+2] - MAIN[4*k], dy = MAIN[4*k+3] - MAIN[4*k+1], L = Math.hypot(dx, dy) || 1;
  nx[k] = dy / L; ny[k] = -dx / L;              // right-hand side in map coords (y up)
}
// draw wide streets last so they stay on top
const order = Array.from({length: K}, (_, k) => k).sort((a, b) => lw[a] - lw[b]);
const BINS = ["#7a0a14", "#b2182b", "#d7301f", "#f46d2b", "#fdbf3b", "#d9ef8b", "#a6d96a", "#1a9850"];
const EDGES = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.87];
const binOf = v => { let i = 0; while (i < EDGES.length && v >= EDGES[i]) i++; return i; };

const cv = document.getElementById("map"), ctx = cv.getContext("2d");
const base = document.createElement("canvas"), bctx = base.getContext("2d");
let dpr = 1, W = 0, H = 0, view = {cx: D.width / 2, cy: D.height / 2, s: 1}, baseDirty = true;
let day = DAYS[0], t = 6 * 60, playing = true, last = performance.now();
const cur = new Float32Array(K);

function fit() {
  dpr = window.devicePixelRatio || 1; W = innerWidth; H = innerHeight;
  for (const c of [cv, base]) { c.width = W * dpr; c.height = H * dpr; }
  if (!view.fitted) {
    // frame the city core: the middle 80% of main-road midpoints
    const xs = [], ys = [];
    for (let k = 0; k < K; k++) { xs.push((MAIN[4*k] + MAIN[4*k+2]) / 2); ys.push((MAIN[4*k+1] + MAIN[4*k+3]) / 2); }
    xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
    const q = (a, p) => a[Math.floor(p * (a.length - 1))];
    const x0 = q(xs, .1), x1 = q(xs, .9), y0 = q(ys, .1), y1 = q(ys, .9);
    view = {cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, s: Math.min(W / (x1 - x0), H / (y1 - y0)) * 0.9, fitted: true};
  }
  baseDirty = true;
}
const sx = x => (x - view.cx) * view.s + W / 2, sy = y => H / 2 - (y - view.cy) * view.s;

function drawBase() {
  bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  bctx.fillStyle = "#0b0e14"; bctx.fillRect(0, 0, W, H);
  bctx.strokeStyle = "rgba(120,135,160,0.38)"; bctx.lineWidth = Math.max(0.6, Math.min(1.2, view.s * 8));
  bctx.beginPath();
  for (let i = 0; i < REST.length; i += 4) { bctx.moveTo(sx(REST[i]), sy(REST[i+1])); bctx.lineTo(sx(REST[i+2]), sy(REST[i+3])); }
  bctx.stroke();
  baseDirty = false;
}

function values(minute) {
  const h = minute / 60, f = h / BH - 0.5;   // bucket centres at (b + 0.5) * BH
  const b0 = ((Math.floor(f) % NB) + NB) % NB, b1 = (b0 + 1) % NB, a = f - Math.floor(f), m = M[day];
  for (let k = 0; k < K; k++) cur[k] = (m[b0 * K + k] * (1 - a) + m[b1 * K + k] * a) / 255;
}

function drawRoads() {
  const zoom = Math.max(0.5, Math.min(2.2, view.s * 25));
  // each direction sits on its own side of the centre line, half a line width away
  const paths = BINS.map(() => new Map());
  for (const k of order) {
    const x1 = sx(MAIN[4*k]), y1 = sy(MAIN[4*k+1]), x2 = sx(MAIN[4*k+2]), y2 = sy(MAIN[4*k+3]);
    if ((x1 < -9 && x2 < -9) || (x1 > W + 9 && x2 > W + 9) || (y1 < -9 && y2 < -9) || (y1 > H + 9 && y2 > H + 9)) continue;
    const p = paths[binOf(cur[k])], w = lw[k];
    let g = p.get(w); if (!g) { g = new Path2D(); p.set(w, g); }
    const off = w * zoom * 0.75 * 0.55, ox = nx[k] * off, oy = -ny[k] * off;
    g.moveTo(x1 + ox, y1 + oy); g.lineTo(x2 + ox, y2 + oy);
  }
  ctx.lineCap = "round";
  const widths = [...new Set(Array.from(lw))].sort((a, b) => a - b);
  for (const w of widths) for (let i = 0; i < BINS.length; i++) {
    const g = paths[i].get(w); if (!g) continue;
    ctx.strokeStyle = BINS[i]; ctx.lineWidth = w * zoom * 0.75; ctx.stroke(g);
  }
}

function drawHubs() {
  ctx.font = "12px system-ui, sans-serif"; ctx.textBaseline = "middle";
  for (const h of D.hubs) {
    const x = sx(h.x), y = sy(h.y);
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fill();
    ctx.strokeStyle = "#4a6fa5"; ctx.lineWidth = 2; ctx.stroke();
    ctx.lineWidth = 3; ctx.strokeStyle = "rgba(11,14,20,.9)"; ctx.strokeText("hub " + h.name, x + 9, y);
    ctx.fillStyle = "#e6e9ef"; ctx.fillText("hub " + h.name, x + 9, y);
  }
}

const chart = document.getElementById("chart"), cctx = chart.getContext("2d");
const DAYCOL = {weekday: "#7aa2f7", saturday: "#e0af68", sunday: "#bb9af7"};
function drawChart() {
  const w = chart.clientWidth, h = chart.clientHeight;
  if (chart.width !== Math.round(w * dpr)) { chart.width = Math.round(w * dpr); chart.height = Math.round(h * dpr); }
  cctx.setTransform(dpr, 0, 0, dpr, 0, 0); cctx.clearRect(0, 0, w, h);
  let lo = 1e9, hi = 0;
  for (const d of DAYS) for (const v of D.stats[d].mean_kmh) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  lo = Math.floor(lo / 5) * 5; hi = Math.ceil(hi / 5) * 5;
  const X = b => (b + 0.5) * BH / 24 * w, Y = v => h - 14 - (v - lo) / (hi - lo) * (h - 22);
  cctx.fillStyle = "#6c7486"; cctx.font = "10px system-ui"; cctx.textBaseline = "top";
  for (const hh of [0, 6, 12, 18]) { cctx.fillText(String(hh).padStart(2, "0"), hh / 24 * w + 2, h - 11); }
  cctx.textBaseline = "alphabetic";
  cctx.fillText(hi + " km/h", 2, 9); cctx.fillText(lo, 2, h - 15);
  for (const d of DAYS) {
    const s = D.stats[d].mean_kmh;
    cctx.strokeStyle = DAYCOL[d] || "#aaa"; cctx.globalAlpha = d === day ? 1 : 0.35; cctx.lineWidth = d === day ? 2 : 1;
    cctx.beginPath(); s.forEach((v, b) => b ? cctx.lineTo(X(b), Y(v)) : cctx.moveTo(X(b), Y(v))); cctx.stroke();
  }
  cctx.globalAlpha = 1; cctx.strokeStyle = "rgba(255,255,255,.6)"; cctx.lineWidth = 1;
  const xc = t / 1440 * w; cctx.beginPath(); cctx.moveTo(xc, 0); cctx.lineTo(xc, h - 14); cctx.stroke();
}

function stat(name) {
  const s = D.stats[day][name], f = t / 60 / BH - 0.5, b0 = ((Math.floor(f) % NB) + NB) % NB, a = f - Math.floor(f);
  return s[b0] * (1 - a) + s[(b0 + 1) % NB] * a;
}

const hm = m => String(Math.floor(m / 60) % 24).padStart(2, "0") + ":" + String(Math.floor(m % 60)).padStart(2, "0");
function frame(now) {
  const dt = (now - last) / 1000; last = now;
  if (playing) { t = (t + dt * 60 * +speedSel.value) % 1440; slider.value = t; }
  values(t);
  if (baseDirty) drawBase();
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(base, 0, 0);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawRoads(); drawHubs();
  document.getElementById("clock").textContent = hm(t);
  document.getElementById("kSpeed").textContent = stat("mean_kmh").toFixed(1) + " km/h";
  document.getElementById("kJam").textContent = (stat("jam_share") * 100).toFixed(1) + " %";
  drawChart();
  if (tipAt && (tipAt.moved || Math.floor(t) !== tipAt.t)) { showTip(tipAt); tipAt.moved = false; tipAt.t = Math.floor(t); }
  requestAnimationFrame(frame);
}

// ---- controls
const slider = document.getElementById("time"), speedSel = document.getElementById("speed"), playBtn = document.getElementById("play");
const setPlay = p => { playing = p; playBtn.textContent = p ? "❚❚" : "▶"; };
playBtn.onclick = () => setPlay(!playing);
slider.oninput = () => { t = +slider.value; setPlay(false); };
addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); setPlay(!playing); } });
const daysDiv = document.getElementById("days");
for (const d of DAYS) {
  const b = document.createElement("button"); b.textContent = d; b.className = d === day ? "on" : "";
  b.onclick = () => { day = d; [...daysDiv.children].forEach(c => c.className = c === b ? "on" : ""); };
  daysDiv.appendChild(b);
}
document.getElementById("sub").textContent =
  `${K.toLocaleString()} main-road segments, both directions · 15-min steps · ${DAYS.length} day types`;

let drag = null;
cv.onmousedown = e => { drag = {x: e.clientX, y: e.clientY, cx: view.cx, cy: view.cy}; cv.classList.add("drag"); };
addEventListener("mouseup", () => { drag = null; cv.classList.remove("drag"); });
addEventListener("mousemove", e => {
  if (drag) { view.cx = drag.cx - (e.clientX - drag.x) / view.s; view.cy = drag.cy + (e.clientY - drag.y) / view.s; baseDirty = true; }
  tipAt = drag || e.target !== cv ? null : {x: e.clientX, y: e.clientY, moved: true};
  if (!tipAt) tip.style.display = "none";
});
cv.addEventListener("wheel", e => {
  e.preventDefault();
  const k = Math.exp(-e.deltaY * 0.0015), mx = (e.clientX - W / 2) / view.s + view.cx, my = (H / 2 - e.clientY) / view.s + view.cy;
  view.s = Math.max(0.003, Math.min(2, view.s * k));
  view.cx = mx - (e.clientX - W / 2) / view.s; view.cy = my - (H / 2 - e.clientY) / view.s; baseDirty = true;
}, {passive: false});
addEventListener("resize", () => { fit(); });

// ---- hover
const tip = document.getElementById("tip"); let tipAt = null;
function showTip(p) {
  const X = (p.x - W / 2) / view.s + view.cx, Y = (H / 2 - p.y) / view.s + view.cy;
  let best = -1, bd = (8 / view.s) ** 2;
  for (let k = 0; k < K; k++) {
    const x1 = MAIN[4*k], y1 = MAIN[4*k+1], dx = MAIN[4*k+2] - x1, dy = MAIN[4*k+3] - y1;
    const L = dx * dx + dy * dy, u = L ? Math.max(0, Math.min(1, ((X - x1) * dx + (Y - y1) * dy) / L)) : 0;
    const d = (x1 + u * dx - X) ** 2 + (y1 + u * dy - Y) ** 2;
    if (d < bd) { bd = d; best = k; }
  }
  if (best < 0) { tip.style.display = "none"; return; }
  const v = cur[best];
  tip.innerHTML = `<b>${D.classes[CLS[best]]}</b> · ${hm(t)} ${day}<br>${(FF[best] * v).toFixed(0)} km/h now, ` +
                  `${FF[best].toFixed(0)} km/h free-flow (${Math.round(v * 100)}%)`;
  tip.style.display = "block"; tip.style.left = (p.x + 14) + "px"; tip.style.top = (p.y + 14) + "px";
}

fit(); requestAnimationFrame(frame);
</script></body></html>
"""


# ------------------------------------------------------------------ courier demo
def write_demo_html(payload: dict, out: str | Path, title: str = "Delivery simulator") -> Path:
    """Tracker-style animation of `demo.demo_payload` (one hub, its couriers and orders)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":"))
    page = Path(__file__).with_name("viz_demo.html").read_text(encoding="utf-8")
    out.write_text(page.replace("__DATA__", data).replace("__TITLE__", title), encoding="utf-8")
    return out
