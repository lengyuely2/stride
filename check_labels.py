"""Re-draw the teacher's labels so they are easy to judge, and flag suspicious frames.

The first previews drew the target in red - invisible on the red flowers - and the look-alike in
blue - invisible on the blue cones. Here the target is GREEN with a "T", the look-alike MAGENTA
with a "D", and every frame shows which labels are present. Runs on CPU in a minute or two
(login node is fine); it only reads data/distill, it does not change the labels.

Flags per frame:
  split    both labels sit on what is probably ONE object (they overlap in position and together
           are no bigger than one object) - the teacher divided an object between the two ids
  shrunk   a label covers < 40% of its usual size (only a part of the object, or mostly hidden)
  grown    a label covers > 1.8x its usual size (it probably spread onto the twin as well)
  absent   the label is missing (hidden, left the view, or lost by the teacher)

Usage:  python check_labels.py [data/distill]
Output: data/distill/preview_v2/<clip>.mp4 and data/distill/label_check.csv
"""
import csv
import glob
import os
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/distill"
T_COL, D_COL = (60, 220, 60), (230, 60, 230)          # BGR: green target, magenta look-alike


def box(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def draw(img, m, col, tag):
    if not m.any():
        return
    over = img.copy()
    over[m] = col
    cv2.addWeighted(over, 0.35, img, 0.65, 0, dst=img)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, col, 3)
    ys, xs = np.nonzero(m)
    p = (int(xs.mean()) - 10, int(ys.min()) - 8)
    cv2.putText(img, tag, p, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(img, tag, p, cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)


def ranges(frames):
    """[3,4,5,9] -> '3-5, 9'"""
    out, start = [], None
    for i, f in enumerate(frames):
        if start is None:
            start = f
        if i == len(frames) - 1 or frames[i + 1] != f + 1:
            out.append(f"{start}-{f}" if f != start else f"{f}")
            start = None
    return ", ".join(out)


os.makedirs(os.path.join(ROOT, "preview_v2"), exist_ok=True)
rows = []
for vdir in sorted(glob.glob(os.path.join(ROOT, "Annotations", "*"))):
    name = os.path.basename(vdir)
    pngs = sorted(glob.glob(os.path.join(vdir, "*.png")))
    if not pngs:
        continue
    labs = [np.array(Image.open(p)) for p in pngs]
    t_area = np.array([(l == 1).sum() for l in labs])
    d_area = np.array([(l == 2).sum() for l in labs])
    t_med = np.median(t_area[t_area > 0]) if (t_area > 0).any() else 0
    d_med = np.median(d_area[d_area > 0]) if (d_area > 0).any() else 0

    flags = {"split": [], "t_grown": [], "t_shrunk": [], "d_shrunk": [], "t_absent": [], "d_absent": []}
    h, w = labs[0].shape
    vw = cv2.VideoWriter(os.path.join(ROOT, "preview_v2", f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         15, (w // 2, h // 2))
    for i, (p, lab) in enumerate(zip(pngs, labs)):
        tm, dm = lab == 1, lab == 2
        tb, db = box(tm), box(dm)
        notes = []
        if tb is None:
            flags["t_absent"].append(i); notes.append("T absent")
        elif t_area[i] < 0.4 * t_med:
            flags["t_shrunk"].append(i); notes.append("T small")
        elif t_area[i] > 1.8 * t_med:
            flags["t_grown"].append(i); notes.append("T TOO BIG?")
        if d_med > 0:
            if db is None:
                flags["d_absent"].append(i); notes.append("D absent")
            elif d_area[i] < 0.4 * d_med:
                flags["d_shrunk"].append(i); notes.append("D small")
        if tb is not None and db is not None and iou(tb, db) > 0.15 \
                and t_area[i] + d_area[i] < 1.3 * max(t_med, d_med):
            flags["split"].append(i); notes.append("SPLIT?")
        img = cv2.imread(os.path.join(ROOT, "JPEGImages", name, os.path.basename(p).replace(".png", ".jpg")))
        if img is None:
            img = np.zeros((h, w, 3), np.uint8)
        draw(img, dm, D_COL, "D")
        draw(img, tm, T_COL, "T")
        cv2.rectangle(img, (0, 0), (w, 44), (0, 0, 0), -1)
        cv2.putText(img, f"{name}  frame {i}   " + ("  ".join(notes) if notes else "ok"), (12, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if notes else (255, 255, 255), 2)
        vw.write(cv2.resize(img, (w // 2, h // 2)))
    vw.release()

    n = len(labs)
    row = {"clip": name, "frames": n}
    for k, v in flags.items():
        row[f"{k}_pct"] = round(100 * len(v) / n, 1)
    row["split_frames"] = ranges(flags["split"])
    row["t_absent_frames"] = ranges(flags["t_absent"])
    rows.append(row)
    print(f"{name:10s} {n:4d} frames | split {row['split_pct']:5.1f}% | T absent {row['t_absent_pct']:5.1f}% "
          f"| T small {row['t_shrunk_pct']:5.1f}% | T too big {row['t_grown_pct']:5.1f}% | D absent {row['d_absent_pct']:5.1f}%")

with open(os.path.join(ROOT, "label_check.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
print(f"\nsaved {ROOT}/label_check.csv and {ROOT}/preview_v2/")

# clips whose labels are probably wrong in many frames are left out of training
SPLIT_MAX, GROWN_MAX = 10.0, 10.0
bad = [r["clip"] for r in rows if r["split_pct"] > SPLIT_MAX or r["t_grown_pct"] > GROWN_MAX]
with open(os.path.join(ROOT, "exclude_list.txt"), "w") as fh:
    fh.write("".join(c + "\n" for c in bad))
print(f"excluded from training ({len(bad)}): {', '.join(bad) if bad else 'none'}"
      f"  [split > {SPLIT_MAX}% or target too big > {GROWN_MAX}% of frames]")