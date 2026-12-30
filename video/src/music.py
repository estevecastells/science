"""Generate the five instrumental beds. usage: python music.py WORKDIR   (existing tracks are kept)"""
import base64, concurrent.futures as cf, json, os, sys, urllib.request
from pathlib import Path
OUT = Path(sys.argv[1]) / "music"; OUT.mkdir(parents=True, exist_ok=True)
COMMON = (" Purely instrumental, absolutely no vocals, no voices, no lyrics. Background underscore for a narrated animated explainer video: "
          "sparse, light arrangement that leaves room for a speaking voice, steady level, no big drops, loopable.")
TRACKS = {
    "theme": "Playful curious theme, 112 bpm, pizzicato strings, marimba, upright bass, finger snaps, brushed drums, a cheeky bassoon melody (a grumpy owl character).",
    "sleuth": "Sneaky detective groove, 98 bpm, upright bass walking line, soft vibraphone, muted jazz guitar, brushed hi-hat, curious and light-hearted mystery.",
    "wonder": "Wonder and science discovery, 90 bpm, warm felt piano, soft analog synth arpeggio, glockenspiel sparkles, gentle pulse, curious and hopeful.",
    "dinner": "Bouncy mischievous dinner-party groove, 120 bpm, clarinet, accordion hints, plucked bass, hand claps, light swing, comic family argument energy.",
    "finale": "Heartfelt uplifting finale, 100 bpm, piano, pizzicato strings, warm strings pad growing slowly, light drums entering, hopeful, ends with a gentle resolved cadence.",
}
def make(item):
    name, prompt = item; path = OUT / f"{name}.mp3"
    if path.exists(): return name, "kept"
    body = {"model": "google/lyria-4", "modalities": ["text", "audio"], "audio": {"format": "mp3"}, "stream": True, "messages": [{"role": "user", "content": prompt + COMMON}]}
    hd = {"Content-Type": "application/json"}
    if os.environ.get("OPENROUTER_API_KEY"): hd["Authorization"] = "Bearer " + os.environ["OPENROUTER_API_KEY"]
    buf = b""
    with urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(), headers=hd), timeout=280) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            for c in json.loads(line[5:]).get("choices", []):
                a = (c.get("delta", {}).get("audio") or {}).get("data")
                if a: buf += base64.b64decode(a)
    if not buf: raise RuntimeError(f"no audio returned for {name}")
    path.write_bytes(buf); return name, f"{len(buf)} bytes"
if __name__ == "__main__":
    with cf.ThreadPoolExecutor(5) as ex:
        for r in ex.map(make, TRACKS.items()): print(*r)
