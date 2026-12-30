// Drawing toolkit for the explainer video: palette, easing, text, characters, props.
const { createCanvas, GlobalFonts } = require('@napi-rs/canvas');
const path = require('path');
const fs = require('fs');

const W = 1920, H = 1080;
const C = {
  ink: '#17203A', paper: '#FFF7E8', tomato: '#FF5A43', sun: '#FFC53A', teal: '#12A594', sky: '#8AD0F5',
  lilac: '#B9A4F5', pink: '#FFB0C2', plum: '#5B3A6E', leaf: '#4CB963', night: '#1E2A52', cloud: '#DDE7F2',
  skin: '#F2B48C', skin2: '#A9683F', skin3: '#FFD3AE', brown: '#7A4B2E', grey: '#8E97AD', cream: '#FBE7C2', mint: '#BFEBD8',
};

function loadFonts(nodeModules) {
  const add = (pkg, base, w, fam) => {
    const f = path.join(nodeModules, '@fontsource', pkg, 'files', `${base}-latin-${w}-normal.woff2`);
    if (fs.existsSync(f)) GlobalFonts.registerFromPath(f, fam);
  };
  for (const w of [500, 700, 800]) add('bricolage-grotesque', 'bricolage-grotesque', w, `BG${w}`);
  for (const w of [500, 700, 800]) add('shantell-sans', 'shantell-sans', w, `SH${w}`);
}

// ---------- maths ----------
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const lerp = (a, b, k) => a + (b - a) * k;
const ease = {
  lin: x => x,
  out: x => 1 - Math.pow(1 - x, 3),
  in: x => x * x * x,
  io: x => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2),
  back: x => { const c = 1.9; return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2); },
  elastic: x => (x <= 0 ? 0 : x >= 1 ? 1 : Math.pow(2, -9 * x) * Math.sin((x * 9 - 0.75) * (2 * Math.PI) / 3) + 1),
  bounce: x => { const n = 7.5625, d = 2.75; if (x < 1 / d) return n * x * x; if (x < 2 / d) return n * (x -= 1.5 / d) * x + 0.75; if (x < 2.5 / d) return n * (x -= 2.25 / d) * x + 0.9375; return n * (x -= 2.625 / d) * x + 0.984375; },
};
// progress of t from start over dur, eased
const P = (t, start, dur = 0.5, e = 'out') => ease[e](clamp((t - start) / dur));
// in-and-out visibility
const vis = (t, a, b, d = 0.35) => Math.min(P(t, a, d), 1 - P(t, b - d, d, 'in'));
const rng = seed => { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let x = Math.imul(s ^ (s >>> 15), 1 | s); x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x; return ((x ^ (x >>> 14)) >>> 0) / 4294967296; }; };

// ---------- primitives ----------
let g = null; // current context
const setCtx = c => { g = c; };
const LW = 7;

function at(x, y, s, r, fn) { g.save(); g.translate(x, y); if (r) g.rotate(r); if (s !== 1) { if (Array.isArray(s)) g.scale(s[0], s[1]); else g.scale(s, s); } fn(); g.restore(); }
function alpha(a, fn) { if (a <= 0.003) return; g.save(); g.globalAlpha *= clamp(a); fn(); g.restore(); }
function fs_(fill, stroke, lw) { if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = lw || LW; g.lineJoin = 'round'; g.lineCap = 'round'; g.stroke(); } }
function circ(x, y, r, fill, stroke, lw) { if (r <= 0) return; g.beginPath(); g.arc(x, y, r, 0, 7); fs_(fill, stroke, lw); }
function ell(x, y, rx, ry, fill, stroke, lw, rot = 0) { if (rx <= 0 || ry <= 0) return; g.beginPath(); g.ellipse(x, y, rx, ry, rot, 0, 7); fs_(fill, stroke, lw); }
function rr(x, y, w, h, r, fill, stroke, lw) { if (w <= 0 || h <= 0) return; g.beginPath(); g.roundRect(x, y, w, h, Math.min(r, w / 2, h / 2)); fs_(fill, stroke, lw); }
function poly(pts, fill, stroke, lw, close = true) { g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); if (close) g.closePath(); fs_(fill, stroke, lw); }
function line(pts, stroke, lw) { poly(pts, null, stroke, lw, false); }
function curve(d, fill, stroke, lw) { g.beginPath(); for (const s of d) { if (s[0] === 'M') g.moveTo(s[1], s[2]); else if (s[0] === 'L') g.lineTo(s[1], s[2]); else if (s[0] === 'Q') g.quadraticCurveTo(s[1], s[2], s[3], s[4]); else if (s[0] === 'C') g.bezierCurveTo(s[1], s[2], s[3], s[4], s[5], s[6]); else if (s[0] === 'Z') g.closePath(); } fs_(fill, stroke, lw); }
// partially drawn polyline
function drawOn(pts, k, stroke, lw) {
  if (k <= 0) return; let L = 0; const seg = [];
  for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); seg.push(l); L += l; }
  let left = L * clamp(k); const out = [pts[0]];
  for (let i = 0; i < seg.length && left > 0; i++) { const f = Math.min(1, left / (seg[i] || 1)); out.push([lerp(pts[i][0], pts[i + 1][0], f), lerp(pts[i][1], pts[i + 1][1], f)]); left -= seg[i]; }
  line(out, stroke, lw); return out[out.length - 1];
}
function bg(col) { g.fillStyle = col; g.fillRect(0, 0, W, H); }
function burst(x, y, r1, r2, n, rot, fill) { const p = []; for (let i = 0; i < n * 2; i++) { const a = rot + i * Math.PI / n, r = i % 2 ? r1 : r2; p.push([x + Math.cos(a) * r, y + Math.sin(a) * r]); } poly(p, fill); }
function rays(x, y, n, rot, col, a = 0.12) { g.save(); g.globalAlpha *= a; for (let i = 0; i < n; i++) { const b = rot + i * 2 * Math.PI / n, d = Math.PI / n / 1.0; poly([[x, y], [x + 2400 * Math.cos(b), y + 2400 * Math.sin(b)], [x + 2400 * Math.cos(b + d), y + 2400 * Math.sin(b + d)]], col); } g.restore(); }

// ---------- text ----------
const font = (size, w = 800, fam = 'BG') => `${size}px ${fam}${w}`;
function text(s, x, y, size, col = C.ink, o = {}) {
  g.font = font(size, o.w || 800, o.f || 'BG'); g.textAlign = o.a || 'center'; g.textBaseline = o.b || 'middle';
  if (o.stroke) { g.strokeStyle = o.stroke; g.lineWidth = o.sw || size * 0.22; g.lineJoin = 'round'; g.strokeText(s, x, y); }
  g.fillStyle = col; g.fillText(s, x, y);
}
const measure = (s, size, w = 800, fam = 'BG') => { g.font = font(size, w, fam); return g.measureText(s).width; };
function lines(arr, x, y, size, lh, col, o) { arr.forEach((s, i) => text(s, x, y + (i - (arr.length - 1) / 2) * lh, size, col, o)); }
function hand(s, x, y, size, col = C.ink, o = {}) { text(s, x, y, size, col, { f: 'SH', w: 700, ...o }); }
function tag(s, x, y, size, fill, col, o = {}) { const w = measure(s, size, o.w || 800, o.f || 'BG') + size * 1.1, h = size * 1.75; const x0 = o.a === 'left' ? x : x - w / 2; rr(x0, y - h / 2, w, h, h * 0.28, fill, o.stroke, o.sw); text(s, x0 + w / 2, y + size * 0.03, size, col, { w: o.w, f: o.f }); return w; }
// text popped in letter by letter
function popText(s, x, y, size, col, t, start, o = {}) {
  g.font = font(size, o.w || 800, o.f || 'BG'); const total = g.measureText(s).width; let cx = x - (o.a === 'left' ? 0 : total / 2);
  [...s].forEach((ch, i) => { g.font = font(size, o.w || 800, o.f || 'BG'); const w = g.measureText(ch).width; const k = P(t, start + i * (o.step || 0.03), 0.35, 'back'); if (k > 0.01) at(cx + w / 2, y, k, 0, () => text(ch, 0, 0, size, col, o)); cx += w; });
}
const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
const mix = (a, b, k) => { const A = hex(a), B = hex(b); return '#' + A.map((v, i) => Math.round(lerp(v, B[i], clamp(k))).toString(16).padStart(2, '0')).join(''); };
const fmt = n => Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');

// ---------- characters ----------
const blinkAt = (t, seed = 0) => { const p = 3.7 + (seed % 3) * 0.6; const u = (t + seed * 1.3) % p; return u < 0.14 ? 1 - Math.abs(u - 0.07) / 0.07 : 0; };

// Reviewer Two. o: t, talk 0..1, mood (-1 grumpy .. 1 delighted), look [x,y], stamp ('up'|'none'), robot 0..1, brow
function owl(x, y, s, o = {}) {
  const t = o.t || 0, talk = o.talk || 0, mood = o.mood ?? -0.6, look = o.look || [0, 0], bl = Math.max(blinkAt(t, 1), o.shut || 0);
  const breathe = Math.sin(t * 2.1) * 4;
  at(x, y + breathe * s, s * (1 + talk * 0.012), o.rot || 0, () => {
    // feet
    if (!o.noFeet) for (const sx of [-1, 1]) for (const k of [-1, 0, 1]) line([[sx * 62, 236], [sx * 62 + k * 24, 262]], '#E58A1F', 13);
    // body
    curve([['M', -176, -70], ['C', -210, 120, -150, 245, 0, 245], ['C', 150, 245, 210, 120, 176, -70], ['Z']], '#6B4A86', C.ink, 8);
    // belly
    curve([['M', -108, 40], ['C', -120, 170, -70, 228, 0, 228], ['C', 70, 228, 120, 170, 108, 40], ['Z']], '#E9D7F7');
    for (let r = 0; r < 3; r++) for (let i = -2 + (r % 2 ? 0.5 : 0); i <= 2; i++) { const px = i * 42, py = 98 + r * 40; if (Math.abs(px) < 95 - r * 18) curve([['M', px - 13, py - 6], ['Q', px, py + 14, px + 13, py - 6]], null, '#A98BC4', 6); }
    // wings
    const flap = (o.flap || 0) * Math.sin(t * 16) * 0.35;
    const lw = 0.10 + flap + (o.shrug || 0) * 0.7, rw = o.arm ?? 0;
    at(-168, -10, 1, lw, () => curve([['M', 0, -30], ['C', -60, 30, -52, 140, -6, 190], ['C', 30, 130, 34, 40, 0, -30], ['Z']], '#543870', C.ink, 7));
    at(168, -10, 1, -lw - rw, () => {
      if (o.stamp) at(4, 196, 1, rw * 0.9, () => stampTool(o.stampCol || C.tomato));
      curve([['M', 0, -30], ['C', 60, 30, 52, 140, 6, 190], ['C', -30, 130, -34, 40, 0, -30], ['Z']], '#543870', C.ink, 7);
    });
    // head
    curve([['M', -186, -130], ['C', -180, -210, -176, -262, -190, -318], ['C', -130, -296, -84, -286, 0, -286], ['C', 84, -286, 130, -296, 190, -318], ['C', 176, -262, 180, -210, 186, -130], ['C', 176, 10, 70, 46, 0, 46], ['C', -70, 46, -176, 10, -186, -130], ['Z']], '#7D5A9A', C.ink, 8);
    // tie
    poly([[-20, 46], [20, 46], [12, 72], [-12, 72]], C.tomato, C.ink, 5); poly([[-12, 72], [12, 72], [24, 142], [0, 166], [-24, 142]], C.tomato, C.ink, 5);
    // face discs
    for (const sx of [-1, 1]) circ(sx * 80, -130, 92, '#F3E6FB');
    for (const sx of [-1, 1]) {
      circ(sx * 80, -130, 66, '#fff', C.ink, 8);
      const px = sx * 80 + look[0] * 24, py = -130 + look[1] * 22;
      g.save(); g.beginPath(); g.arc(sx * 80, -130, 62, 0, 7); g.clip();
      circ(px, py, 42, C.sun); circ(px, py, 24 + (o.wide || 0) * 8, C.ink); circ(px + 10, py - 12, 8, '#fff');
      const lid = Math.max(bl, clamp(0.34 - mood * 0.30, 0, 0.5) * (1 - (o.wide || 0)));
      g.fillStyle = '#7D5A9A'; g.fillRect(sx * 80 - 70, -200, 140, 136 * lid); if (lid > 0.02) line([[sx * 80 - 66, -200 + 136 * lid], [sx * 80 + 66, -200 + 136 * lid]], C.ink, 7);
      g.restore(); circ(sx * 80, -130, 66, null, C.ink, 8);
      // brow
      const tilt = clamp(-mood, -0.8, 1) * 0.36, by = -218 - (o.wide || 0) * 22 - mood * 8;
      at(sx * 80, by, 1, sx * tilt, () => rr(-66, -13, 132, 26, 13, '#3C2852'));
    }
    line([[-16, -130], [16, -130]], C.ink, 8);
    // beak
    const op = talk * 30 + (o.beak || 0) * 26;
    if (op > 2) curve([['M', -26, -74], ['Q', 0, -58 + op * 1.5, 26, -74], ['Z']], '#B5452C', C.ink, 6);
    curve([['M', -32, -88], ['Q', 0, -112, 32, -88], ['Q', 18, -50, 0, -38], ['Q', -18, -50, -32, -88], ['Z']], '#F6A62B', C.ink, 7);
    // secretly a robot
    if (o.robot > 0) at(0, -286, o.robot, 0, () => { line([[0, 0], [0, -70]], C.ink, 9); const on = Math.sin(t * 5) > 0; circ(0, -84, 20, on ? C.tomato : '#FFB3A6', C.ink, 7); });
  });
}
function stampTool(col) { rr(-20, 0, 40, 74, 16, '#C98B4B', C.ink, 7); circ(0, -4, 27, '#C98B4B', C.ink, 7); rr(-66, 70, 132, 34, 10, '#A66A33', C.ink, 7); rr(-58, 104, 116, 14, 4, col, C.ink, 5); }

// Simple person bust. o: hair, skin, shirt, mouth ('smile','flat','o','sad'), spots 0..1, look
function person(x, y, s, o = {}) {
  const t = o.t || 0, sk = o.skin || C.skin, bl = blinkAt(t, o.seed || 2), look = o.look || [0, 0];
  at(x, y, s, o.rot || 0, () => {
    if (!o.headOnly) { curve([['M', -120, 230], ['C', -124, 130, -76, 96, 0, 96], ['C', 76, 96, 124, 130, 120, 230], ['Z']], o.shirt || C.teal, C.ink, 7); rr(-26, 58, 52, 60, 20, sk, C.ink, 7); }
    if (o.hair === 'curly') for (const [a, b, r] of [[-74, -44, 38], [-54, -88, 40], [0, -106, 44], [54, -88, 40], [74, -44, 38]]) circ(a, b, r, o.hairCol || C.brown, C.ink, 7);
    if (o.hair === 'long') curve([['M', -92, 70], ['C', -120, -80, -70, -128, 0, -128], ['C', 70, -128, 120, -80, 92, 70], ['Z']], o.hairCol || C.ink, C.ink, 7);
    ell(0, 0, 80, 88, sk, C.ink, 7);
    if (o.hair === 'curly') for (const [a, b, r] of [[-46, -72, 30], [0, -82, 32], [46, -72, 30]]) circ(a, b, r, o.hairCol || C.brown);
    if (o.hair === 'long') curve([['M', -80, -14], ['C', -70, -100, 70, -100, 80, -14], ['C', 40, -52, -30, -60, -80, -14], ['Z']], o.hairCol || C.ink);
    if (o.hair === 'short') curve([['M', -82, -10], ['C', -96, -112, 96, -112, 82, -10], ['C', 60, -50, -40, -56, -82, -10], ['Z']], o.hairCol || C.ink, C.ink, 6);
    if (o.hair === 'bun') { circ(0, -112, 34, o.hairCol || C.grey, C.ink, 7); curve([['M', -82, -10], ['C', -92, -108, 92, -108, 82, -10], ['C', 60, -46, -60, -46, -82, -10], ['Z']], o.hairCol || C.grey, C.ink, 6); }
    for (const sx of [-1, 1]) { const ex = sx * 30 + look[0] * 10, ey = -2 + look[1] * 8; if (bl > 0.5 || o.shut) line([[ex - 9, ey], [ex + 9, ey]], C.ink, 6); else ell(ex, ey, 8, 11 * (1 - bl * 0.8), C.ink); if (o.brow) line([[sx * 30 - 14, -28 - sx * o.brow * 7], [sx * 30 + 14, -28 + sx * o.brow * 7]], C.ink, 6); if (o.glasses) circ(sx * 30, -2, 23, null, C.ink, 5); }
    if (o.glasses) line([[-8, -2], [8, -2]], C.ink, 5);
    const m = o.mouth || 'smile', tk = o.talk || 0;
    if (m === 'smile') curve([['M', -24, 34], ['Q', 0, 58 + tk * 14, 24, 34]], tk > 0.1 ? '#8B2F2B' : null, C.ink, 6);
    if (m === 'flat') line([[-20, 42], [20, 42]], C.ink, 6);
    if (m === 'sad') curve([['M', -22, 50], ['Q', 0, 30, 22, 50]], null, C.ink, 6);
    if (m === 'o') ell(0, 44, 13, 10 + tk * 14, '#8B2F2B', C.ink, 6);
    if (m === 'wavy') curve([['M', -26, 42], ['Q', -13, 30, 0, 42], ['Q', 13, 54, 26, 42]], null, C.ink, 6);
    if (o.spots > 0) { const q = [[-52, 20], [50, 26], [-30, -40], [34, -44], [-60, -14], [58, -10], [0, -58], [-20, 66], [24, 64]]; q.forEach((p, i) => { const k = ease.back(clamp(o.spots * q.length - i)); if (k > 0) circ(p[0], p[1], 9.5 * k, C.tomato); }); }
  });
}
// Robot partner
function robot(x, y, s, o = {}) {
  const t = o.t || 0, bl = blinkAt(t, 5), look = o.look || [0, 0];
  at(x, y + Math.sin(t * 2.6) * 6 * s, s, o.rot || 0, () => {
    line([[0, -92], [0, -132]], C.ink, 8); circ(0, -142, 15, o.bulb || C.sun, C.ink, 7);
    if (!o.headOnly) { rr(-84, 104, 168, 130, 34, '#E8F1F8', C.ink, 7); circ(0, 164, 22, o.heart || C.tomato, C.ink, 6); }
    rr(-128, -36, 32, 72, 14, C.grey, C.ink, 7); rr(96, -36, 32, 72, 14, C.grey, C.ink, 7);
    rr(-108, -92, 216, 184, 54, '#F4F9FD', C.ink, 8); rr(-82, -60, 164, 112, 36, C.night, C.ink, 6);
    for (const sx of [-1, 1]) { const ex = sx * 36 + look[0] * 12, ey = -10 + look[1] * 10; if (o.sad) curve([['M', ex - 16, ey + 6], ['Q', ex, ey - 12, ex + 16, ey + 6]], null, '#7CF2D8', 8); else if (o.happy) curve([['M', ex - 16, ey + 6], ['Q', ex, ey - 16, ex + 16, ey + 6]], null, '#7CF2D8', 9); else ell(ex, ey, 13, 17 * (1 - bl), '#7CF2D8'); }
    curve([['M', -16, 24], ['Q', 0, o.sad ? 14 : 38, 16, 24]], null, '#7CF2D8', 7);
  });
}

// ---------- props ----------
const STAMP = { up: ['HOLDS UP', '#1E9E57'], bust: ['BUSTED', '#E5322B'], not: ['NOT PROVEN', '#D98200'] };
function stampMark(kind, x, y, s, rot, k, o = {}) {
  if (k <= 0) return; const [w, col] = STAMP[kind]; const z = k < 1 ? lerp(2.6, 1, ease.in(k)) : 1;
  at(x, y, s * z, rot, () => alpha(k < 1 ? k * 0.9 : 1, () => { const tw = measure(w, 118); if (!o.clear) rr(-tw / 2 - 52, -96, tw + 104, 192, 22, 'rgba(255,250,240,0.94)'); rr(-tw / 2 - 52, -96, tw + 104, 192, 22, null, col, 14); rr(-tw / 2 - 32, -76, tw + 64, 152, 12, null, col, 5); text(w, 0, 6, 118, col); }));
}
function paper(x, y, w, h, rot, o = {}) { at(x, y, 1, rot || 0, () => { rr(-w / 2 + 8, -h / 2 + 10, w, h, 10, 'rgba(23,32,58,0.18)'); rr(-w / 2, -h / 2, w, h, 10, o.fill || '#fff', C.ink, o.lw || 6); const n = o.lines || 0; for (let i = 0; i < n; i++) line([[-w / 2 + w * 0.14, -h / 2 + h * (0.24 + i * 0.62 / n)], [-w / 2 + w * (i % 3 === 2 ? 0.6 : 0.86), -h / 2 + h * (0.24 + i * 0.62 / n)]], o.lc || C.cloud, o.ll || 7); if (o.fn) o.fn(); }); }
function pill(x, y, s, rot, c1, c2, o = {}) { at(x, y, s, rot, () => { rr(-90, -40, 180, 80, 40, c2, C.ink, 8); g.save(); g.beginPath(); g.roundRect(-90, -40, 180, 80, 40); g.clip(); g.fillStyle = c1; g.fillRect(-90, -40, 90, 80); g.restore(); rr(-90, -40, 180, 80, 40, null, C.ink, 8); line([[0, -38], [0, 38]], C.ink, 6); if (o.face) { for (const sx of [-1, 1]) { circ(sx * 22, -6, 7, C.ink); if (o.face === 'angry') line([[sx * 12, -18], [sx * 34, -28]], C.ink, 6); } curve(o.face === 'angry' ? [['M', -14, 20], ['Q', 0, 8, 14, 20]] : [['M', -14, 10], ['Q', 0, 24, 14, 10]], null, C.ink, 6); } }); }
function helix(x, y, h, r, t, c1 = C.tomato, c2 = C.teal, n = 14) { for (let i = 0; i <= n; i++) { const yy = y + (i / n) * h, a = t * 1.6 + i * 0.62, xa = Math.cos(a) * r; line([[x - xa, yy], [x + xa, yy]], 'rgba(23,32,58,0.35)', 5); } for (const [ph, c] of [[0, c1], [Math.PI, c2]]) { for (let i = 0; i <= n; i++) { const yy = y + (i / n) * h, a = t * 1.6 + i * 0.62 + ph; circ(x + Math.cos(a) * r, yy, 13 + Math.sin(a) * 4, c, C.ink, 5); } } }
function flag(x, y, k, col = C.tomato, t = 0, s = 1) { if (k < 0.02) return; at(x, y, s, 0, () => { line([[0, 0], [0, -170 * k]], C.ink, 9); if (k > 0.3) { const u = clamp((k - 0.3) / 0.7), w = 100 * u, v = Math.sin(t * 7) * 8; curve([['M', 0, -170 * k], ['Q', w / 2, -170 * k - 14 + v, w, -170 * k + 4], ['L', w, -170 * k + 62], ['Q', w / 2, -170 * k + 46 + v, 0, -170 * k + 62], ['Z']], col, C.ink, 7); } }); }
function bell(x, y, s, rot, col = C.sun) { at(x, y, s, rot, () => { circ(0, 52, 14, C.ink); curve([['M', -56, 42], ['C', -40, 20, -46, -50, 0, -54], ['C', 46, -50, 40, 20, 56, 42], ['Z']], col, C.ink, 7); circ(0, -60, 9, C.ink); }); }
function bulb(x, y, s, on, col = C.sun) { at(x, y, s, 0, () => { if (on > 0) { g.save(); g.globalAlpha *= 0.28 * on; circ(0, -6, 74, col); g.restore(); } circ(0, -10, 44, on > 0.5 ? col : '#C8CFDD', C.ink, 7); rr(-20, 30, 40, 30, 8, C.grey, C.ink, 6); curve([['M', -14, -2], ['Q', -6, -22, 0, -2], ['Q', 6, -22, 14, -2]], null, C.ink, 4); }); }
function magnifier(x, y, s, rot, fn) { at(x, y, s, rot, () => { line([[88, 88], [170, 170]], C.ink, 40); line([[88, 88], [170, 170]], C.tomato, 24); g.save(); g.beginPath(); g.arc(0, 0, 112, 0, 7); g.clip(); g.fillStyle = '#EAF6FD'; g.fillRect(-120, -120, 240, 240); if (fn) fn(); g.restore(); circ(0, 0, 112, null, C.ink, 16); }); }
function bubble(x, y, w, h, fill, tail, o = {}) { rr(x - w / 2, y - h / 2, w, h, o.r || 40, fill, C.ink, 7); if (tail) { poly([[tail[0] - 22, tail[1]], [tail[2], tail[3]], [tail[0] + 22, tail[1]]], fill, C.ink, 7); const s = tail[3] > tail[1] ? -1 : 1; rr(tail[0] - 28, tail[1] + (s < 0 ? -14 : 2), 56, 12, 2, fill); } }
function monitor(x, y, w, h, fill, fn) { rr(x - 70, y + h / 2, 140, 60, 6, C.grey, C.ink, 7); rr(x - 130, y + h / 2 + 52, 260, 24, 12, C.grey, C.ink, 7); rr(x - w / 2 - 22, y - h / 2 - 22, w + 44, h + 44, 30, '#2B355A', C.ink, 8); g.save(); g.beginPath(); g.roundRect(x - w / 2, y - h / 2, w, h, 14); g.clip(); g.fillStyle = fill; g.fillRect(x - w / 2, y - h / 2, w, h); if (fn) fn(); g.restore(); }
function molecule(x, y, s, rot, atoms, bonds) { at(x, y, s, rot, () => { for (const [a, b] of bonds) { line([[atoms[a][0], atoms[a][1]], [atoms[b][0], atoms[b][1]]], C.ink, 16); line([[atoms[a][0], atoms[a][1]], [atoms[b][0], atoms[b][1]]], '#fff', 6); } for (const a of atoms) circ(a[0], a[1], a[2], a[3], C.ink, 6); }); }
const METFORMIN = { atoms: [[-120, 30, 20, '#4B5570'], [-120, -50, 20, '#4B5570'], [-76, -10, 25, C.sky], [-20, -10, 23, '#4B5570'], [-6, -66, 25, C.sky], [36, 22, 25, C.sky], [90, -6, 23, '#4B5570'], [104, -64, 25, C.sky], [140, 30, 25, C.sky]], bonds: [[0, 2], [1, 2], [2, 3], [3, 4], [3, 5], [5, 6], [6, 7], [6, 8]] };
function confetti(t, start, x, y, n = 60, seed = 3) { const u = t - start; if (u < 0 || u > 2.6) return; const r = rng(seed), cols = [C.tomato, C.sun, C.teal, C.sky, C.pink, C.leaf]; for (let i = 0; i < n; i++) { const a = -Math.PI / 2 + (r() - 0.5) * 2.4, v = 700 + r() * 900, px = x + Math.cos(a) * v * u * 0.8, py = y + Math.sin(a) * v * u + 900 * u * u, c = cols[i % 6], w = 14 + r() * 12; at(px, py, 1, u * (r() * 10 - 5), () => alpha(1 - P(u, 1.8, 0.8), () => { g.fillStyle = c; g.fillRect(-w / 2, -w / 4, w, w / 2); })); } }
// opens a case as a full-screen title card, then shrinks into the top-left corner
function caseTab(n, title, t, start, col = C.tomato) {
  const k = P(t, start, 0.5, 'back'), m = P(t, start + 2.15, 0.5, 'io'), tw = measure(title, 46) + 90, full = 160 + tw;
  if (m < 1) alpha(1 - m, () => { bg(col); rays(960, 440, 16, t * 0.06, '#fff', 0.14); });
  if (k <= 0) return; const s = lerp(Math.min(2, 1560 / full), 0.7, m);
  at(lerp(960, 48 + full * 0.35, m), lerp(450, 74, m), s * k, 0, () => { rr(-full / 2, -46, full, 92, 22, C.ink); rr(-full / 2, -46, 190, 92, 22, C.sun); text(n, -full / 2 + 95, 2, 38, C.ink); text(title, -full / 2 + 190 + (tw - 90) / 2 + 20, 2, 46, C.paper); });
}
// the bundled fonts have no arrow glyphs, so arrows are drawn
function arrow(x, y, len, col = C.ink, lw = 9) { const d = Math.sign(len), h = lw * 2.1; line([[x, y], [x + len, y]], col, lw); line([[x + len - d * h, y - h], [x + len, y], [x + len - d * h, y + h]], col, lw); }

module.exports = { W, H, C, mix, blink: blinkAt, loadFonts, clamp, lerp, ease, P, vis, rng, setCtx, getCtx: () => g, at, alpha, circ, ell, rr, poly, line, curve, drawOn, bg, burst, rays, font, text, measure, lines, hand, tag, popText, fmt, owl, person, robot, STAMP, stampMark, stampTool, paper, pill, helix, flag, bell, bulb, magnifier, bubble, monitor, molecule, METFORMIN, confetti, caseTab, arrow, createCanvas };
