"""Record narration (one file per line), align words, and write the timeline.

usage: python voice.py WORKDIR
Needs an OpenRouter-compatible speech endpoint; auth comes from OPENROUTER_API_KEY or an injecting proxy.
Lines are cached by content hash, so only edited lines are re-recorded.
"""
import concurrent.futures as cf, difflib, hashlib, json, os, re, subprocess, sys, urllib.request
import numpy as np, soundfile as sf
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(sys.argv[1]); LD = WORK / "lines"; LD.mkdir(parents=True, exist_ok=True)
SR = 48000
VOICE = {"N": "jessica", "R": "george"}
MODEL = "elevenlabs/eleven-v4"
S = json.loads((HERE / "script.json").read_text())
SAY = json.loads((HERE / "delivery.json").read_text())   # line id -> text with acting directions
TEMPO = {"N": 1.085, "R": 1.02}   # pitch-preserving speed-up: the raw read is ~150 words/min
PAUSE = 0.80                      # scales every pause except the title card and the credits
GAP = json.loads((HERE / "gaps.json").read_text())       # line id -> silence before it (s); "scene:x" -> lead-in / tail

def tts(line):
    lid, who, text = line; say = SAY.get(lid, text)
    h = hashlib.sha1(f"{MODEL}{VOICE[who]}{say}".encode()).hexdigest()[:10]; wav = LD / f"{lid}_{h}.wav"
    if not wav.exists():
        body = json.dumps({"model": MODEL, "voice": VOICE[who], "input": say, "response_format": "mp3"}).encode()
        hd = {"Content-Type": "application/json"}
        if os.environ.get("OPENROUTER_API_KEY"): hd["Authorization"] = "Bearer " + os.environ["OPENROUTER_API_KEY"]
        for a in range(4):
            try:
                mp3 = urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/audio/speech", data=body, headers=hd), timeout=90).read(); break
            except Exception as e:
                if a == 3: raise
        (LD / "t").mkdir(exist_ok=True); p = LD / "t" / f"{lid}.mp3"; p.write_bytes(mp3)
        # trim silence at both ends, level every line to the same loudness
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-af",
            "silenceremove=start_periods=1:start_threshold=-48dB:start_silence=0.03,areverse,silenceremove=start_periods=1:start_threshold=-48dB:start_silence=0.10,areverse,loudnorm=I=-17:TP=-2:LRA=9",
            "-ar", str(SR), "-ac", "1", str(wav)], check=True)
    return lid, wav

def retime(wav, k):
    out = LD / "fast" / f"{wav.stem}_{k}.wav"; out.parent.mkdir(exist_ok=True)
    if not out.exists(): subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af", f"atempo={k}", str(out)], check=True)
    return out

norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())

def main():
    lines = [l for s in S["scenes"] for l in s["lines"]]
    with cf.ThreadPoolExecutor(8) as ex: wavs = dict(ex.map(tts, lines))
    from faster_whisper import WhisperModel
    cache = WORK / "align.json"; AL = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [l for l in lines if wavs[l[0]].name not in AL]
    if todo:
        m = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=2, num_workers=2)
        def al(l):
            a, sr = sf.read(wavs[l[0]]); n = int(len(a) * 16000 / sr)
            a16 = np.interp(np.arange(n) * sr / 16000, np.arange(len(a)), a).astype(np.float32)
            seg, _ = m.transcribe(a16, word_timestamps=True, beam_size=2, initial_prompt=l[2])
            return wavs[l[0]].name, [[w.word.strip(), round(w.start, 3), round(w.end, 3)] for s in seg for w in s.words]
        with cf.ThreadPoolExecutor(2) as ex: AL.update(dict(ex.map(al, todo)))
        cache.write_text(json.dumps(AL))
    t = 0.0; out = {"scenes": [], "lines": {}}; prev = None; warn = []
    for s in S["scenes"]:
        z = 1.0 if s["id"] in ("title", "end") else PAUSE
        lead, tail = [x * z for x in GAP.get("scene:" + s["id"], [0.7, 0.7])]; st = t; t += lead
        for i, (lid, who, text) in enumerate(s["lines"]):
            if i: t += GAP.get(lid, 0.30 if who == prev else 0.38) * z
            k = TEMPO[who]; wav = retime(wavs[lid], k); a, _ = sf.read(wav); dur = len(a) / SR
            toks = text.split(); hw = [[x, p / k, q / k] for x, p, q in AL[wavs[lid].name]]
            sm = difflib.SequenceMatcher(a=[norm(x) for x in toks], b=[norm(x[0]) for x in hw], autojunk=False)
            tm = [None] * len(toks)
            for b in sm.get_matching_blocks():
                for k in range(b.size): tm[b.a + k] = (hw[b.b + k][1], hw[b.b + k][2])
            r = sum(x is not None for x in tm) / len(toks)
            if r < 0.8: warn.append((lid, round(r, 2), text, " ".join(x[0] for x in hw)))
            # fill unmatched words by interpolating over characters
            i0 = 0
            while i0 < len(toks):
                if tm[i0] is None:
                    j = i0
                    while j < len(toks) and tm[j] is None: j += 1
                    a0 = tm[i0 - 1][1] if i0 else 0.0; b0 = tm[j][0] if j < len(toks) else dur
                    L = sum(len(x) + 1 for x in toks[i0:j]); c = a0
                    for k in range(i0, j): d = (b0 - a0) * (len(toks[k]) + 1) / L; tm[k] = (c, c + d); c += d
                    i0 = j
                else: i0 += 1
            env = [float(np.sqrt(np.mean(a[int(k * SR / 30):int((k + 1) * SR / 30)] ** 2) + 1e-12)) for k in range(int(dur * 30) + 1)]
            mx = max(env)
            out["lines"][lid] = {"who": who, "scene": s["id"], "start": round(t, 3), "dur": round(dur, 3), "wav": str(wav), "text": text,
                "words": [[w, round(t + x[0], 3), round(t + x[1], 3)] for w, x in zip(toks, tm)], "env": [round(min(1, e / mx * 1.25), 2) for e in env]}
            t += dur; prev = who
        t += tail; out["scenes"].append({"id": s["id"], "start": round(st, 3), "end": round(t, 3)})
    out["total"] = round(t, 3); (WORK / "timeline.json").write_text(json.dumps(out))
    print("total", t); [print("CHECK", w) for w in warn]
    for s in out["scenes"]: print(s["id"], round(s["start"], 1), round(s["end"] - s["start"], 1))
main()
