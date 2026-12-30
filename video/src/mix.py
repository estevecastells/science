"""Mix narration, synthesised sound effects and ducked music. usage: python mix.py WORKDIR OUT.wav"""
import json, re, subprocess, sys
import numpy as np, soundfile as sf
from pathlib import Path
WD = Path(sys.argv[1]); SR = 48000; TL = json.loads((WD / "timeline.json").read_text()); N = int(TL["total"] * SR) + SR
rs = np.random.default_rng(7); L = TL["lines"]; SC = {s["id"]: s for s in TL["scenes"]}
def w(i, q, n=0): return [x[1] for x in L[i]["words"] if re.sub(r"[^a-z0-9-]", "", x[0].lower()).startswith(q.lower())][n]
def we(i, q, n=0): return [x[2] for x in L[i]["words"] if re.sub(r"[^a-z0-9-]", "", x[0].lower()).startswith(q.lower())][n]
T = lambda d: np.arange(int(d * SR)) / SR
def lp(x, k): return np.convolve(x, np.hanning(k) / np.hanning(k).sum(), "same")
def fade(x, a=0.004, b=0.02): n = len(x); e = np.ones(n); i = int(a * SR); j = int(b * SR); e[:i] = np.linspace(0, 1, i); e[-j:] *= np.linspace(1, 0, j); return x * e
def pop(f=520): t = T(0.11); return fade(np.sin(2 * np.pi * (f * t + f * 3.0 * t * t)) * np.exp(-t * 34)) * 0.5
def tick(f=1700): t = T(0.035); return fade(np.sin(2 * np.pi * f * t) * np.exp(-t * 120)) * 0.35
def stamp():
    t = T(0.42); b = np.sin(2 * np.pi * (150 * t - 135 * t * t)) * np.exp(-t * 13); s = lp(rs.normal(size=len(t)), 9) * np.exp(-t * 52) * 2.4; r = lp(rs.normal(size=len(t)), 60) * np.exp(-t * 10) * 1.6
    return fade(b * 1.1 + s + r) * 0.9
def whoosh(d=0.55): t = T(d); n = rs.normal(size=len(t)); a = lp(n, 40); b = lp(n, 9); m = np.sin(np.pi * t / d); return fade((a * (1 - m) * 3 + b * m) * m ** 2) * 0.42
def ding(f=880, d=1.0): t = T(d); return fade(sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * k) for r, a, k in [(1, 1, 4), (2.0, 0.45, 6), (3.01, 0.22, 9), (5.4, 0.1, 14)])) * 0.28
def ring(): t = T(0.75); return fade(np.sin(2 * np.pi * 880 * t) * (np.sin(2 * np.pi * 22 * t) > 0) * 0.5 + np.sin(2 * np.pi * 1108 * t) * (np.sin(2 * np.pi * 22 * t) < 0) * 0.5) * 0.22
def hoot(): 
    out = []; 
    for d, f in [(0.24, 330), (0.10, 0), (0.5, 312)]:
        t = T(d); out.append(np.zeros(len(t)) if not f else fade(np.sin(2 * np.pi * (f * t + 1.2 * np.sin(2 * np.pi * 6 * t) / 6)) + 0.18 * np.sin(4 * np.pi * f * t), 0.05, 0.10))
    return np.concatenate(out) * 0.30
def drop(): t = T(0.5); return fade(np.sin(2 * np.pi * (620 * t - 480 * t * t)) * (1 - t / 0.5)) * 0.3
def rise(d=0.7): t = T(d); return fade(np.sin(2 * np.pi * (260 * t + 380 * t * t)) * (t / d) ** 0.5) * 0.18
def drip(): t = T(0.12); return fade(np.sin(2 * np.pi * (700 * t + 2600 * t * t)) * np.exp(-t * 26)) * 0.3
def roll(d=0.9): t = T(d); return fade(lp(rs.normal(size=len(t)), 14) * (0.55 + 0.45 * np.sin(2 * np.pi * 26 * t)) * (0.3 + t / d)) * 0.45
def tada(): return sum(np.pad(ding(f, 1.2), (int(i * 0.08 * SR), int((3 - i) * 0.08 * SR))) for i, f in enumerate([523, 659, 784, 1047])) * 0.8
def boing(): t = T(0.5); return fade(np.sin(2 * np.pi * (190 * t + 9 * np.sin(2 * np.pi * 11 * t) * np.exp(-t * 5) / 2)) * np.exp(-t * 6)) * 0.45
E = []
add = lambda t, s, g=1.0: E.append((t, s, g))
for i, s in enumerate(TL["scenes"]):
    if i: add(s["start"] - 0.05, whoosh(), 0.6)
# stamps land just after the verdict is spoken, so the thud never covers the word
for a in [("c7", "proven"), ("d7", "proven"), ("e5", "up"), ("f7", "proven"), ("g5", "proven"), ("h4", "busted"), ("i7", "busted"), ("k6", "proven"), ("l5", "busted", 0), ("l5", "busted", 1), ("l5", "busted", 2), ("z1", "proven"), ("b6", "up"), ("b6", "busted"), ("b6", "proven")]: add(we(*a) + 0.03, stamp())
seq = lambda t, n, d, f0=1500, df=0, g=0.5: [add(t + i * d, tick(f0 + i * df), g) for i in range(n)]
P = lambda i, q, n=0, f=520: add(w(i, q, n) - 0.12, pop(f))
seq(w("a1", "stinging"), 9, 0.12, 900, 60); P("a1", "jog"); P("a1", "hot"); P("a1", "slightly"); seq(w("a2", "four"), 4, 0.06); seq(w("a2", "eleven"), 7, 0.05, 1700, 40); add(w("a3", "fail"), boing()); seq(w("a4", "eighteen"), 18, 0.03, 900, 50); P("a4", "human"); P("a4", "AI", 0, 660); add(w("a4", "coats"), drop(), 0.6); add(w("a4", "grumpy") + 0.1, stamp(), 0.3)
s = SC["title"]["start"] + 0.35; [add(s + i * 0.07, pop(420 + i * 45), 0.8) for i in range(12)]; add(s + 0.95, ding(1047, 1.2)); add(s + 1.8, hoot())
P("b1", "pick"); P("b1", "gene"); P("b1", "drug", 0, 600); P("b1", "hundred", 0, 680); P("b2", "code"); P("b2", "charts", 0, 600); P("b2", "mistakes", 0, 680); add(L["b3"]["start"] + 0.2, stamp(), 0.4); P("b5", "reviewer"); P("b5", "separate", 0, 600); P("b5", "prove", 0, 680); seq(L["b7"]["start"] - 0.1, 18, 0.055, 500, 25, 0.8)
add(w("c1", "over") - 0.4, rise()); add(w("c1", "red"), ding(740)); add(w("c1", "two"), ding(740)); add(we("c1", "call"), ring(), 0.7); add(w("c2", "genes") - 0.3, whoosh(0.4), 0.6); [add(w("c2", "blood") - 0.15 + i * 0.14, pop(520 + i * 80)) for i in range(3)]; seq(L["c3"]["start"] - 0.1, 40, 0.03, 800, 15, 0.35); add(w("c3", "one"), ding(740)); add(w("c3", "double") - 0.4, rise()); seq(w("c4", "quiet") - 0.9, 25, 0.036, 2200, -50, 0.4)
[add(w("d1", "tiny") - 0.2 + i * 0.03, tick(1200 + i * 60), 0.5) for i in range(13)]; P("d1", "butter"); [add(w("d2", "warm") + i * 0.18, drip(), 0.6) for i in range(3)]; add(w("d3", "three") - 0.3, drop(), 0.7); add(w("d4", "fifty") - 0.4, rise(0.9)); add(w("d4", "fifty") + 0.5, ding(988))
P("e1", "pill"); add(w("e1", "stop"), drop(), 0.6); seq(w("e1", "itching") - 0.7, 9, 0.09, 900, 60); P("e1", "regulator"); seq(w("e2", "twenty-one") - 0.4, 30, 0.045, 1200, 20, 0.45); add(w("e2", "twenty-one") + 1.0, ding(880)); [add(L["e3"]["start"] + i * 0.14, pop(480 + i * 70)) for i in range(3)]; seq(w("e4", "six") - 0.2, 6, 0.08, 700, 60, 0.8); add(w("e4", "six", 1) - 0.5, rise(0.5)); add(w("e4", "six", 1), ding(740)); add(we("e5", "up") + 0.15, tada(), 0.8)
[add(w("f1", "six") + i * 0.12, pop(440 + i * 50)) for i in range(6)]; [add(w("f2", "thirty") - 0.2 + i * 0.12, drop(), 0.35) for i in range(4)]; seq(w("f3", "forty-eight"), 16, 0.05, 1300, 30, 0.4); add(we("f3", "costume"), whoosh(0.5), 0.6); add(w("f3", "costume") + 0.4, boing(), 0.8); [add(w("f4", "leaks") + i * 0.45, drip()) for i in range(4)]; add(w("f4", "immune"), boing(), 0.7); add(we("f5", "jammed"), stamp(), 0.4); add(w("f5", "alarm") - 0.2, ring()); P("f6", "pill"); add(w("f6", "everybody"), drop(), 0.6)
[add(w("g1", "fourteen") - 0.2 + i * 0.06, pop(400 + i * 30), 0.5) for i in range(14)]; P("g1", "turmeric", 0, 620); P("g1", "green", 0, 680); P("g1", "quercetin", 0, 740); seq(w("g1", "four") - 0.3, 30, 0.05, 700, 20, 0.4); add(w("g3", "zero"), boing()); [add(w("g4", "swallow") + i * 0.04, tick(1500 - i * 40), 0.5) for i in range(14)]; P("g4", "tenth")
add(w("h1", "key") + 0.3, tick(2400), 1.2); add(w("h1", "alarm"), ring(), 0.5); add(we("h2", "metformin") + 0.05, tada(), 0.4); add(w("h2", "built") - 0.6, whoosh(), 0.5); add(L["h2"]["start"] + L["h2"]["dur"] - 0.2, tick(900), 2.0); add(L["h3"]["start"] - 0.5, drop(), 0.6); add(w("h3", "grip"), pop()); [add(L["h5"]["start"] + i * 0.2, ding(784 + i * 130, 0.7), 0.3) for i in range(3)]
add(L["i1"]["start"] - 0.4, stamp(), 0.5); P("i2", "cell"); add(w("i2", "swapping") - 0.2, whoosh(0.6)); seq(w("i2", "forty", 1) - 0.3, 22, 0.05, 1200, 30, 0.5); add(w("i2", "forty", 1) + 0.9, ding(988)); seq(w("i3", "ninety-six"), 32, 0.027, 900, 25, 0.4); P("i3", "rival"); add(w("i3", "straight") - 0.3, rise()); add(w("i5", "ninety-six") - 1.0, roll(1.0)); add(w("i5", "ninety-six") + 0.05, tada())
[add(w("j1", "topics") - 0.1 + i * 0.16, pop(440 + i * 60)) for i in range(6)]
for k in range(2, 8): add(L[f"j{k}"]["start"] - 0.38, ding(1175, 0.8), 0.3); add(L[f"j{k}"]["start"] - 0.1, pop(480)); add(L[f"j{k}"]["start"] + 0.2, pop(600))
add(w("j3", "twenty-four"), ding(1319, 0.6), 0.35); add(w("j4", "prices"), rise(0.6)); seq(w("j5", "twenty-eight") - 0.3, 28, 0.03, 900, 25, 0.4); seq(w("j6", "sixteen") - 0.2, 16, 0.05, 900, 60, 0.6); add(w("j10", "no"), boing(), 0.6)
[add(w("k1", "liquid") + i * 0.2, drip(), 0.6) for i in range(3)]; add(we("k1", "fire") + 0.05, whoosh(0.7), 0.7); P("k1", "expensive"); add(w("k2", "glass", 1) - 0.2, ding(2093, 0.7), 0.4); add(w("k2", "glass", 1), ding(2637, 0.7), 0.35); [add(w("k2", "sodium") + 0.4 + i * 0.34, pop(400 + (i % 3) * 90), 0.7) for i in range(9)]; seq(L["k3"]["start"], 40, 0.028, 1400, 12, 0.35); add(w("k3", "three"), ding(988)); P("k3", "thirteen"); add(w("k3", "thirty") - 0.4, rise(0.8)); add(w("k6", "call"), ring(), 0.35)
for k in "234": add(L[f"l{k}"]["start"] - 0.35, whoosh(0.5), 0.8)
add(w("l2", "vanished") - 0.2, drop()); seq(w("l3", "ten") - 0.4, 10, 0.09, 800, 40, 0.7); add(w("l4", "dropped"), drop(), 0.6); add(w("l5", "best"), tada(), 0.6); add(w("l6", "finding") - 0.2, ding(988))
for q in [("m1", "eighteen", 0), ("m1", "eighteen", 1), ("m1", "thirteen", 0), ("m1", "data", 0)]: add(w(*q) - 0.18, pop(480))
for q in ["cures", "battery", "journal"]: add(w("m2", q) - 0.3, drop(), 0.5)
add(L["m4"]["start"] + 0.3, boing()); P("m6", "health"); P("m6", "money", 0, 600); P("m6", "future", 0, 680); [add(w("m7", q), pop(420 + i * 90), 1.1) for i, q in enumerate(["how", "do", "you", "know"])]; add(L["m7"]["start"] + L["m7"]["dur"], ding(1047, 1.4)); [add(SC["end"]["start"] + 0.5 + i * 0.07, pop(420 + i * 40)) for i in range(6)]; add(L["z1"]["start"] + L["z1"]["dur"] + 1.6, hoot())
fx = np.zeros(N + 4 * SR)
for t, s, g in E: i = int(max(0, t) * SR); fx[i:i + len(s)] += s * g
fx = fx[:N]
vo = np.zeros(N)
for l in L.values(): a, _ = sf.read(l["wav"]); i = int(l["start"] * SR); vo[i:i + len(a)] += a * (1.2 if l is L["m7"] else 1.0)
# music bed: (track, offset in track, from scene, to scene)
def load(n): p = WD / f"{n}.wav"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(WD / "music" / f"{n}.mp3"), "-af", "loudnorm=I=-20:TP=-3:LRA=7", "-ar", str(SR), "-ac", "2", str(p)], check=True); return sf.read(p)[0]
M = {n: load(n) for n in ["theme", "sleuth", "wonder", "dinner", "finale"]}
mu = np.zeros((N, 2)); X = 1.2
def lay(n, off, a, b):
    s = M[n]; d = int((b - a) * SR); src = s[int(off * SR):]; 
    if len(src) < d:   # loop with a crossfade when a section outlasts the track
        c = int(2 * SR); r = np.linspace(0, 1, c)[:, None]; body = s[int(4 * SR):len(s) - int(7 * SR)]; src = src[:len(src) - int(7 * SR)]
        while len(src) < d: src = np.concatenate([src[:-c], src[-c:] * (1 - r) + body[:c] * r, body[c:]])
    src = src[:d].copy(); f = int(X * SR); src[:f] *= np.linspace(0, 1, f)[:, None]; src[-f:] *= np.linspace(1, 0, f)[:, None]; i = int(a * SR); mu[i:i + d] += src[:N - i]
S0 = lambda k: SC[k]["start"]
lay("theme", 0, 0, S0("alarm") + 0.4); lay("sleuth", 0, S0("alarm") - 0.4, S0("sweat") + 0.4); lay("wonder", 0, S0("sweat") - 0.4, S0("trial") + 0.4); lay("sleuth", 20, S0("trial") - 0.4, S0("dinner") + 0.3); lay("dinner", 0, S0("dinner") - 0.4, S0("glass") + 0.4); lay("wonder", 60, S0("glass") - 0.4, S0("wall") + 0.4); lay("theme", 40, S0("wall") - 0.4, S0("outro") + 0.4)
fin = len(M["finale"]) / SR; a = S0("outro") - 0.4; lay("finale", max(0, fin - (TL["total"] - a)), a, TL["total"])
hop = SR // 100; env = np.sqrt(np.array([np.mean(vo[i:i + hop] ** 2) for i in range(0, N, hop)])); act = (env > 0.006).astype(float); act = np.maximum.reduce([np.roll(act, k) for k in range(-12, 45)]); k = np.hanning(50); act = np.convolve(act, k / k.sum(), "same"); g = np.interp(np.arange(N), np.arange(len(act)) * hop, 10 ** ((-5.0 - 12.5 * act) / 20)); talk = np.interp(np.arange(N), np.arange(len(act)) * hop, act)
mixd = vo[:, None] * 1.0 + (fx * (0.38 - 0.15 * talk))[:, None] + mu * g[:, None]
sf.write(WD / "mix_raw.wav", mixd[:int(TL["total"] * SR)] * 0.8, SR)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(WD / "mix_raw.wav"), "-af", "alimiter=limit=0.89,loudnorm=I=-15:TP=-1.5:LRA=11", "-ar", str(SR), sys.argv[2]], check=True)
print("mixed", TL["total"], len(E), "effects")
