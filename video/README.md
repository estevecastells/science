# "How Do You Know?" — a 10-minute explainer

An animated film (1080p, about 10½ minutes including credits) that explains the 18 investigations in this repository to viewers with no scientific background. A narrator walks through what was asked, found and got wrong. A grumpy owl called Reviewer Two, standing in for the adversarial review step in [`AGENTS.md`](../AGENTS.md), stamps each case *holds up*, *busted* or *not proven*.

The film is built from code, so any sentence, number or picture can be changed and re-rendered.

| File | What it is |
|---|---|
| [`src/script.json`](src/script.json) | The full spoken script, scene by scene |
| [`how-do-you-know.srt`](how-do-you-know.srt) | English subtitles (also burned into the picture) |
| `src/scenes_a.js`, `src/scenes_b.js`, `src/lib.js` | Every scene and character, drawn with canvas |
| `src/voice.py` | Records the narration and times every word, so pictures land on the right syllable |
| `src/music.py`, `src/mix.py` | Music beds, synthesised sound effects, final mix |
| `src/captions.py`, `src/render.js`, `src/build.sh` | Subtitles, frame renderer, final assembly |

The finished MP4 is not stored in git because of its size.

## Rebuild

Needs Node, Python 3, `ffmpeg`, and an OpenRouter key in `OPENROUTER_API_KEY` for the voices and music. From this folder:

```bash
npm install && pip install -r requirements.txt
python src/voice.py work && python src/music.py work
python src/captions.py work/timeline.json how-do-you-know.srt
python src/mix.py work work/mix.wav
cp how-do-you-know.srt work/subs.srt && src/build.sh work how-do-you-know.mp4
```

Recordings are cached by content, so only edited lines are recorded again. To look at frames without rendering the film:

```bash
node src/render.js work/timeline.json sheet work/check.jpg 30,95,205,380
```

## Honesty notes

- **AI-generated audio.** The voices and the music are synthetic. The credits say so.
- **Simplified on purpose.** Results are rounded and most caveats are cut to one line. The README and manuscript in each investigation folder are the authoritative versions.
- **Almost all of this is computational and none of it has been reviewed by a journal.** The film says this out loud.
- **Schematic drawings.** Cells, glands, molecules and crowds are illustrations, not data. The minimum-wage dots are a sketch and are labelled as one on screen. Numbers and bar charts come from the matching investigation folder.
- **Not advice.** Research and education only: not medical, financial or policy advice.
