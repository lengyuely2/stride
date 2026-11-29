"""Extract frames from a video for EdgeTAM.

Usage:
    python extract_frames.py <video> <out_dir> [max_frames] [step]

Keeps every <step>-th frame (default 2, i.e. 30 fps -> 15 fps), resizes to 720p height,
and stops after <max_frames> saved frames (default 450, ~30 s at 15 fps).
"""
import os
import shutil
import sys

import cv2

src, out = sys.argv[1], sys.argv[2]
MAX_FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 450
STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 2

if os.path.isdir(out):
    shutil.rmtree(out)  # clear stale frames from earlier runs
os.makedirs(out)

cap = cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit(f"Cannot open {src}")

n = 0  # frames read
i = 0  # frames saved
while i < MAX_FRAMES:
    ok, f = cap.read()
    if not ok:
        break
    n += 1
    if (n - 1) % STEP:
        continue
    h, w = f.shape[:2]
    if h > 720:
        f = cv2.resize(f, (int(w * 720 / h), 720))
    cv2.imwrite(os.path.join(out, f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    i += 1
cap.release()

if i == 0:
    sys.exit(f"0 frames saved from {src} - OpenCV could not decode it (install ffmpeg in the env)")
print(f"{i} frames saved to {out} (read {n}, step {STEP}, cap {MAX_FRAMES})")