"""Run pretrained EdgeTAM on a folder of frames and save a contour-overlay video.

Usage:
    python run_edgetam.py <frames_dir> <x> <y> [out.mp4] [fps]

<x> <y>: pixel coordinates of the target in frame 0 (at the extracted frame size).
"""
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor

FRAMES = sys.argv[1]
X, Y = int(sys.argv[2]), int(sys.argv[3])
OUT = sys.argv[4] if len(sys.argv) > 4 else "results/overlay.mp4"
FPS = float(sys.argv[5]) if len(sys.argv) > 5 else 15.0
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "EdgeTAM")

# ---- input checks ---------------------------------------------------------
files = sorted(glob.glob(os.path.join(FRAMES, "*.jpg")))
if not files:
    sys.exit(f"No .jpg frames found in {FRAMES}")
h, w = cv2.imread(files[0]).shape[:2]
print(f"{len(files)} frames, size {w}x{h}, click at ({X}, {Y})")
if not (0 <= X < w and 0 <= Y < h):
    sys.exit(f"Click ({X}, {Y}) is outside the {w}x{h} frame - check x/y order in clips.txt")

# ---- model ----------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
cwd = os.getcwd()
os.chdir(REPO)  # EdgeTAM config paths are relative to the repo
pred = build_sam2_video_predictor("configs/edgetam.yaml", "./checkpoints/edgetam.pt", device=device)
os.chdir(cwd)

# bf16 only on Ampere or newer (A100 etc.); FP32 otherwise (e.g. M40)
use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)
print("device:", device, "| precision:", "bf16" if use_bf16 else "fp32")

# ---- tracking -------------------------------------------------------------
masks = {}
with torch.inference_mode(), amp:
    # keep frames and memory features in CPU RAM so long clips don't fill the GPU
    state = pred.init_state(video_path=FRAMES, async_loading_frames=True,
                            offload_video_to_cpu=True, offload_state_to_cpu=True)
    _, _, logits0 = pred.add_new_points_or_box(
        state, frame_idx=0, obj_id=1,
        points=np.array([[X, Y]], dtype=np.float32),
        labels=np.array([1], dtype=np.int32),
    )
    print("frame 0 mask pixels (from click):", int((logits0[0, 0] > 0).sum()))
    rows = []  # per-frame log for swap analysis
    t0 = time.time()
    for f_idx, _, logits in pred.propagate_in_video(state):
        m = (logits[0, 0] > 0).float().cpu().numpy().astype(bool)
        masks[f_idx] = m
        od = state["output_dict"]
        out = od["cond_frame_outputs"].get(f_idx) or od["non_cond_frame_outputs"].get(f_idx)
        score = float(out["object_score_logits"].flatten()[0]) if out is not None else float("nan")
        ys, xs = np.nonzero(m)
        cx, cy = (float(xs.mean()), float(ys.mean())) if len(xs) else (-1.0, -1.0)
        rows.append((f_idx, len(xs), round(cx, 1), round(cy, 1), round(score, 3)))
    elapsed = time.time() - t0

n_tracked = sum(int(m.any()) for m in masks.values())
print(f"frames with a mask: {n_tracked} / {len(files)}")
print(f"tracking speed: {len(rows) / elapsed:.1f} frames/s ({1000 * elapsed / max(len(rows), 1):.1f} ms/frame)")

# ---- per-frame CSV (frame, mask area, centroid, object score) ---------------
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
csv_path = os.path.splitext(OUT)[0] + ".csv"
with open(csv_path, "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["frame", "area", "cx", "cy", "obj_score"])
    wr.writerows(rows)
print("saved", csv_path)

# ---- overlay video --------------------------------------------------------
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
for i, f in enumerate(files):
    img = cv2.imread(f)
    m = masks.get(i)
    if m is not None and m.any():
        tint = img.copy()
        tint[m] = (0, 0, 255)
        img = cv2.addWeighted(tint, 0.3, img, 0.7, 0)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (0, 0, 255), 3)
    else:
        cv2.putText(img, "TARGET LOST", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    if i == 0:
        cv2.circle(img, (X, Y), 8, (0, 255, 255), -1)  # click point
    cv2.putText(img, str(i), (w - 90, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    vw.write(img)
vw.release()
print("saved", OUT)