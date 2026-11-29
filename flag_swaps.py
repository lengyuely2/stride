"""Summarize per-frame CSVs from run_edgetam.py and flag candidate identity swaps.

Usage:
    python flag_swaps.py [results_dir] [jump_px] [fps]

For each results/<clip>_overlay.csv it reports:
  - lost-frame %   (empty mask or object score < 0)
  - candidate swaps: frames where the mask centroid jumps more than <jump_px> pixels
    from the last frame where the target was visible, or the mask area changes > 2.5x
Writes results/baseline_summary.csv with an empty 'confirmed_swaps' column to fill
after checking the flagged frames in the overlay videos.
"""
import csv
import glob
import math
import os
import sys

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results"
JUMP_PX = float(sys.argv[2]) if len(sys.argv) > 2 else 80.0
FPS = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
AREA_RATIO = 2.5


def analyse(path):
    with open(path) as fh:
        rows = [
            {k: (float(v) if v not in ("", None) else float("nan")) for k, v in r.items()}
            for r in csv.DictReader(fh)
        ]
    n = len(rows)
    lost = [r for r in rows if r["area"] == 0 or r["obj_score"] < 0]
    flags = []
    last = None  # last frame where the target was visible
    for r in rows:
        visible = r["area"] > 0 and r["obj_score"] >= 0
        if not visible:
            continue
        if last is not None:
            jump = math.hypot(r["cx"] - last["cx"], r["cy"] - last["cy"])
            ratio = max(r["area"], last["area"]) / max(min(r["area"], last["area"]), 1)
            if jump > JUMP_PX:
                flags.append((int(r["frame"]), f"jump {jump:.0f}px"))
            elif ratio > AREA_RATIO:
                flags.append((int(r["frame"]), f"area x{ratio:.1f}"))
        last = r
    # merge flags closer than 1 s apart (one event, not many)
    merged = []
    for f, why in flags:
        if not merged or f - merged[-1][0] > FPS:
            merged.append((f, why))
    n_reprompt = sum(1 for r in rows if r.get("reprompt", 0) == 1)
    return n, len(lost), merged, n_reprompt


files = sorted(glob.glob(os.path.join(RESULTS, "*.csv")))
files = [f for f in files if not f.endswith("baseline_summary.csv")]
if not files:
    sys.exit(f"No per-frame CSVs in {RESULTS}/ - rerun run_edgetam.py first")

out_rows = []
print(f"{'clip':30s} {'frames':>6s} {'lost%':>6s}  candidate swaps (frame: reason)")
for path in files:
    clip = os.path.basename(path).replace("_overlay.csv", "").replace(".csv", "")
    n, n_lost, flags, n_rep = analyse(path)
    lost_pct = 100 * n_lost / max(n, 1)
    desc = "; ".join(f"{f}: {why}" for f, why in flags) or "-"
    print(f"{clip:30s} {n:6d} {lost_pct:6.1f}  {desc}")
    out_rows.append([clip, n, round(n / FPS, 1), round(lost_pct, 1), len(flags), n_rep, desc, ""])

summary = os.path.join(RESULTS, "baseline_summary.csv")
with open(summary, "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["clip", "frames", "seconds", "lost_pct", "candidate_swaps", "reprompts",
                 "candidate_frames", "confirmed_swaps"])
    wr.writerows(out_rows)
print("\nsaved", summary)
print("Next: open each overlay video at the flagged frames and fill in 'confirmed_swaps'.")