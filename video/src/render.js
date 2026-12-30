// Deterministic renderer. usage:
//   node render.js TIMELINE sheet OUT.png t1,t2,...      contact sheet (3 per row)
//   node render.js TIMELINE frame OUT.png t               one full-size frame
//   node render.js TIMELINE seg OUT.mp4 startFrame endFrame
//   node render.js TIMELINE scan x                       draw every half second, report missing cues
const fs = require('fs'), path = require('path'), { spawn } = require('child_process');
const L = require('./lib.js'); L.loadFonts(path.join(__dirname, '..', 'node_modules'));
const { W, H, C, P, clamp, rng, createCanvas } = L;
const TL = JSON.parse(fs.readFileSync(process.argv[2])); const FPS = 30;
const norm = s => s.toLowerCase().replace(/[^a-z0-9-]/g, '');
const A = {
  w: (id, q, n = 0) => { const m = TL.lines[id].words.filter(x => norm(x[0]).startsWith(q.toLowerCase())); if (!m[n]) throw new Error(`cue not found: ${id} "${q}" #${n}`); return m[n][1]; },
  we: (id, q, n = 0) => { const m = TL.lines[id].words.filter(x => norm(x[0]).startsWith(q.toLowerCase())); if (!m[n]) throw new Error(`cue not found: ${id} "${q}" #${n}`); return m[n][2]; },
  ls: id => TL.lines[id].start, le: id => TL.lines[id].start + TL.lines[id].dur, sc: id => TL.scenes.find(s => s.id === id),
  talk: who => { for (const l of ALL) if (l.who === who && now >= l.start && now < l.start + l.dur) return clamp((l.env[Math.floor((now - l.start) * 30)] || 0) * 1.25 - 0.15); return 0; }, cue: [],
};
const ALL = Object.values(TL.lines); let now = 0;
const S = { ...require('./scenes_a.js')(L, A), ...require('./scenes_b.js')(L, A) };
const CAP = JSON.parse(fs.readFileSync(path.join(path.dirname(process.argv[2]), 'captions.json')));
const stamps = [['c7', 'proven'], ['d7', 'proven'], ['e5', 'up'], ['f7', 'proven'], ['g5', 'proven'], ['h4', 'busted'], ['i7', 'busted'], ['k6', 'proven'], ['l5', 'busted', 0], ['l5', 'busted', 1], ['l5', 'busted', 2], ['z1', 'proven'], ['b6', 'up'], ['b6', 'busted'], ['b6', 'proven']].map(a => A.we(...a));

const GRAIN = +(process.env.GRAIN ?? 5);
// static paper grain, so flat colour never looks like a slide
const grain = createCanvas(W, H); { const c = grain.getContext('2d'), im = c.createImageData(W, H), r = rng(99); for (let i = 0; i < im.data.length; i += 4) { const v = r() < 0.5 ? 0 : 255; im.data[i] = im.data[i + 1] = im.data[i + 2] = v; im.data[i + 3] = r() * GRAIN; } c.putImageData(im, 0, 0); }
function drawScene(i, t) { const s = TL.scenes[i]; S[s.id](clamp(t, s.start, s.end)); }
function caption(t) {
  const c = CAP.find(x => t >= x.start && t < x.end); if (!c) return; const g = L.getCtx(); const size = 45, lh = 58; g.font = L.font(size, 700);
  const w = Math.max(...c.lines.map(s => g.measureText(s).width)) + 64, h = c.lines.length * lh + 26, y = 1058 - h; const owl = c.who === 'R';
  L.rr(960 - w / 2, y, w, h, 20, 'rgba(15,20,40,0.88)'); c.lines.forEach((s, i) => L.text(s, 960, y + 13 + lh * (i + 0.5) + 2, size, owl ? C.sun : '#FFFFFF', { w: 700 }));
}
function frame(ctx, t) {
  now = t; L.setCtx(ctx); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1; let i = TL.scenes.findIndex(s => t < s.end); if (i < 0) i = TL.scenes.length - 1; const s = TL.scenes[i];
  let sx = 0, sy = 0; for (const a of stamps) { const u = t - a - 0.04; if (u >= 0 && u < 0.35) { const k = (1 - u / 0.35) ** 2 * 16; sx = Math.sin(u * 90) * k; sy = Math.cos(u * 75) * k; } }
  ctx.save(); if (sx || sy) { ctx.translate(W / 2, H / 2); ctx.scale(1.02, 1.02); ctx.translate(-W / 2 + sx, -H / 2 + sy); }
  const u = (t - s.start) / 0.6;
  if (i > 0 && u < 1) { drawScene(i - 1, TL.scenes[i - 1].end - 0.001); const k = L.ease.io(clamp(u)); ctx.save(); ctx.beginPath(); if (i % 3 === 0) { ctx.arc(960, 540, 1120 * k + 0.1, 0, 7); } else if (i % 3 === 1) { const x = -400 + 2720 * k; ctx.moveTo(-10, -10); ctx.lineTo(x + 400, -10); ctx.lineTo(x, H + 10); ctx.lineTo(-10, H + 10); } else { ctx.rect(-10, H - (H + 20) * k, W + 20, H + 40); } ctx.closePath(); ctx.clip(); drawScene(i, t); ctx.restore(); }
  else drawScene(i, t);
  ctx.restore(); ctx.drawImage(grain, 0, 0); caption(t);
  const fi = 1 - P(t, 0, 0.5), fo = P(t, TL.total - 1.2, 1.1, 'lin'); if (fi > 0 || fo > 0) { ctx.save(); ctx.globalAlpha = Math.max(fi, fo); ctx.fillStyle = '#0B1026'; ctx.fillRect(0, 0, W, H); ctx.restore(); }
}
const [, , , mode, out, a, b] = process.argv;
if (mode === 'sheet') {
  const ts = a.split(',').map(Number), cols = +(process.env.COLS || 3), w = 1920 / cols, h = 1080 / cols, sh = createCanvas(cols * w, Math.ceil(ts.length / cols) * h), sc = sh.getContext('2d'); const cv = createCanvas(W, H), c = cv.getContext('2d');
  ts.forEach((t, i) => { try { frame(c, t); } catch (e) { console.log('ERR', t, e.message); } sc.drawImage(cv, (i % cols) * w, Math.floor(i / cols) * h, w, h); sc.fillStyle = '#000'; sc.fillRect((i % cols) * w, Math.floor(i / cols) * h, 70, 20); sc.fillStyle = '#fff'; sc.font = '15px BG700'; sc.textBaseline = 'top'; sc.textAlign = 'left'; sc.fillText(t.toFixed(1), (i % cols) * w + 4, Math.floor(i / cols) * h + 1); }); fs.writeFileSync(out, sh.toBuffer('image/jpeg', 82));
} else if (mode === 'frame') { const cv = createCanvas(W, H); frame(cv.getContext('2d'), +a); fs.writeFileSync(out, cv.toBuffer('image/png')); }
else if (mode === 'scan') { const cv = createCanvas(W, H), c = cv.getContext('2d'); let bad = {}; for (let t = 0; t < TL.total; t += 0.5) { try { frame(c, t); } catch (e) { bad[e.message] = bad[e.message] || t; } } console.log(JSON.stringify(bad, null, 1)); }
else if (mode === 'seg') {
  (async () => {
    const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${W}x${H}`, '-r', String(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'medium', '-tune', 'animation', '-crf', process.env.CRF || '23', '-threads', '1', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', out], { stdio: ['pipe', 'inherit', 'inherit'] });
    const cv = createCanvas(W, H), c = cv.getContext('2d'); for (let f = +a; f < +b; f++) { frame(c, f / FPS); const d = cv.data(); await new Promise(r => ff.stdin.write(d, r)); if (global.gc && f % 12 === 0) global.gc(); }   // raw frames are 8 MB each (and getImageData leaks them), so collect often
    ff.stdin.end(); await new Promise(r => ff.on('close', r));
  })();
}
