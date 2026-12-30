"""timeline.json -> captions.json (burned in) + .srt. usage: python captions.py TIMELINE OUT.srt"""
import json, re, sys
from pathlib import Path
T = Path(sys.argv[1]); tl = json.loads(T.read_text()); MAXL = 46; cues = []
def wrap(ws):
    s = " ".join(ws)
    if len(s) <= MAXL: return [s]
    best = min(range(1, len(ws)), key=lambda i: abs(len(" ".join(ws[:i])) - len(" ".join(ws[i:]))) + (0 if ws[i - 1][-1] in ",.?!:" else 6))
    return [" ".join(ws[:best]), " ".join(ws[best:])]
for lid, l in tl["lines"].items():
    chunks, cur = [], []
    sents, s = [], []
    for w in l["words"]:
        s.append(w)
        if w[0][-1] in ".?!": sents.append(s); s = []
    if s: sents.append(s)
    n = lambda c: len(" ".join(x[0] for x in c))
    for s in sents:
        if cur and n(cur) + n(s) + 1 <= 44: cur += s; continue
        if cur: chunks.append(cur); cur = []
        while n(s) > 84:   # split long sentences at a comma/colon, else near the middle
            k = [i + 1 for i in range(len(s) - 1) if n(s[:i + 1]) <= 84]
            parts = max(2, -(-n(s) // 84)); goal = n(s) / parts
            i = min(k, key=lambda i: abs(n(s[:i]) - goal) - (22 if s[i - 1][0][-1] in ",:;" else 0) + (12 if s[i - 1][0].lower() in {"a", "the", "of", "to", "and", "in", "is", "at", "on", "an", "your", "that"} else 0))
            chunks.append(s[:i]); s = s[i:]
        cur = s
    if cur: chunks.append(cur)
    for i, c in enumerate(chunks):
        st = c[0][1] - 0.06; en = chunks[i + 1][0][1] - 0.06 if i + 1 < len(chunks) else l["start"] + l["dur"] + 0.25
        cues.append({"who": l["who"], "start": round(st, 3), "end": round(en, 3), "lines": wrap([x[0] for x in c])})
for a, b in zip(cues, cues[1:]): a["end"] = min(a["end"], b["start"])
(T.parent / "captions.json").write_text(json.dumps(cues))
f = lambda t: (lambda m: "%02d:%02d:%02d,%03d" % (m // 3600000, m // 60000 % 60, m // 1000 % 60, m % 1000))(round(t * 1000))
Path(sys.argv[2]).write_text("".join(f"{i}\n{f(c['start'])} --> {f(c['end'])}\n" + "\n".join(c["lines"]) + "\n\n" for i, c in enumerate(cues, 1)))
print(len(cues), "cues; longest line", max(len(x) for c in cues for x in c["lines"]), "; shortest cue", min(c["end"] - c["start"] for c in cues))
