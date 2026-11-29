#!/bin/bash
# fetch_videos.sh — download the training videos from the shared Google Drive folder
# straight into the cluster, clean up the file names, and make first-frame grid images
# for choosing click points.
#
# Run on the Unity LOGIN node (it has internet; compute nodes may not):
#   cd ~/stride && bash fetch_videos.sh
#
# Result:
#   data/clips/<name>.mp4      the videos (spaces/odd characters replaced by _)
#   data/first/<name>.jpg      frame 0 at 720p with a coordinate grid
#   clips_todo.txt             one line per video, click point still to fill in
set -e
FOLDER_URL="https://drive.google.com/drive/folders/1iLhwYXgTPExuJPOx0Vun6cYX9DibVvjE"
ROOT=/home/ppsridhar_umass_edu/stride
cd $ROOT

# use the project env directly (no conda activation needed on the login node)
PY=$ROOT/env/bin/python
[ -x "$PY" ] || { echo "env not found at $ROOT/env"; exit 1; }
$PY -m pip install -q gdown

# ---- 1. download (the folder must be shared as "Anyone with the link") ------------------
mkdir -p data/drive_raw data/clips data/first
if [ -n "$(find data/drive_raw -type f 2>/dev/null | head -1)" ]; then
    echo "data/drive_raw already has files from an earlier run - not downloading again"
else
    $PY -m gdown --folder "$FOLDER_URL" -O data/drive_raw
fi
# Older gdown versions list at most 50 files per folder; if videos are missing,
# split the Drive folder into sub-folders of <= 50 videos and run again.

# ---- 2. move videos into data/clips with safe names --------------------------------------
n=0
while IFS= read -r -d '' f; do
    base=$(basename "$f")
    ext="${base##*.}"; ext=$(echo "$ext" | tr 'A-Z' 'a-z')
    name=$(printf '%s' "${base%.*}" | tr -c 'A-Za-z0-9_.-' '_')
    dest="data/clips/${name}.${ext}"
    if [ -e "$dest" ] && ! cmp -s "$f" "$dest"; then dest="data/clips/${name}_$n.${ext}"; fi
    mv "$f" "$dest"; n=$((n + 1))
done < <(find data/drive_raw -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.avi' -o -iname '*.mkv' -o -iname '*.m4v' -o -iname '*.webm' \) -print0)
echo "$n videos moved to data/clips/"
left=$(find data/drive_raw -type f | wc -l)
if [ "$left" -eq 0 ]; then rm -rf data/drive_raw; else echo "$left non-video files left in data/drive_raw:"; find data/drive_raw -type f | head; fi

# ---- 3. first-frame grids + list of clips that still need a click -------------------------
$PY - <<'EOF'
import cv2, glob, os
rows = []
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
for p in sorted(glob.glob("data/clips/*")):
    if not p.lower().endswith(VIDEO_EXT):        # e.g. a clips.txt that came with the folder
        continue
    cap = cv2.VideoCapture(p)
    ok, f = cap.read()
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not ok:
        print("cannot read", p, "- install ffmpeg in the env (conda install -c conda-forge ffmpeg)")
        continue
    h, w = f.shape[:2]
    if h > 720:
        f = cv2.resize(f, (int(w * 720 / h), 720))
    h, w = f.shape[:2]
    for x in range(0, w, 50):
        cv2.line(f, (x, 0), (x, h), (0, 255, 0) if x % 100 == 0 else (0, 120, 0), 1)
        if x % 100 == 0: cv2.putText(f, str(x), (x + 2, 15), 0, 0.45, (0, 255, 0), 1)
    for y in range(0, h, 50):
        cv2.line(f, (0, y), (w, y), (0, 255, 0) if y % 100 == 0 else (0, 120, 0), 1)
        if y % 100 == 0: cv2.putText(f, str(y), (2, y - 3), 0, 0.45, (0, 255, 0), 1)
    name = os.path.splitext(os.path.basename(p))[0]
    cv2.imwrite(f"data/first/{name}.jpg", f)
    rows.append(f"{os.path.basename(p)}  X Y    # {n} frames, {fps:.0f} fps, {w}x{h} after resize")
open("clips_todo.txt", "w").write("# <clip> <x> <y>  - click on the target in data/first/<clip>.jpg\n" + "\n".join(rows) + "\n")
print(f"{len(rows)} grid images in data/first/, list in clips_todo.txt")
EOF