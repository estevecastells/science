#!/usr/bin/env bash
# Render the picture scene by scene, then join it with the sound and a subtitle track.
# usage: src/build.sh WORKDIR OUT.mp4 [JOBS]     (run voice.py, captions.py and mix.py first; see README)
# SCENES="herbs atoms" re-renders only those scenes and reuses the rest. A scene opens with a wipe
# over the previous one, so after changing a scene list the one that follows it too.
set -euo pipefail
export WD=$1; OUT=$2; J=${3:-4}; export HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WD/seg"
node -e '
const t = JSON.parse(require("fs").readFileSync(process.argv[1])), f = x => Math.floor(x * 30 + 1e-6);
t.scenes.forEach(s => console.log(s.id, f(s.start), f(s.end)));' "$WD/timeline.json" > "$WD/seg/plan.txt"
while read -r id a b; do
  if [[ -z "${SCENES:-}" || " $SCENES " == *" $id "* ]]; then echo "$id $a $b"; fi
done < "$WD/seg/plan.txt" | xargs -P "$J" -L 1 bash -c 'node --expose-gc "$HERE/render.js" "$WD/timeline.json" seg "$WD/seg/$0.part.mp4" "$1" "$2" && mv "$WD/seg/$0.part.mp4" "$WD/seg/$0.mp4" && echo "$0 done"'
awk '{print "file \x27" $1 ".mp4\x27"}' "$WD/seg/plan.txt" > "$WD/seg/list.txt"
ffmpeg -v error -y -f concat -safe 0 -i "$WD/seg/list.txt" -i "$WD/mix.wav" -i "$WD/subs.srt" -map 0:v -map 1:a -map 2:s \
  -c:v copy -c:a aac -b:a 192k -c:s mov_text -metadata:s:s:0 language=eng -metadata:s:a:0 language=eng \
  -disposition:s:0 0 -metadata title="How Do You Know?" -movflags +faststart "$OUT"
echo "built $OUT"
