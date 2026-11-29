"""Compare tracker variants after submit_compare.sh has finished.

Usage:
    python compare_variants.py [results_dir]

Reads results/<variant>/baseline_summary.csv for every variant and prints / saves
results/variant_comparison.csv: per variant -> clips, % clips with a candidate swap,
mean lost %, total candidate swaps, total re-prompts, and confirmed swaps if filled in.
Per clip, it also prints where the final target position differs between variants
(a quick way to see which variants ended on a different object).
"""
import csv
import glob
import os
import sys

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results"
ORDER = ["edgetam", "edgetam_motion_sel", "edgetam_motion", "sam2.1_large"]

summaries = {}
for path in glob.glob(os.path.join(RESULTS, "*", "baseline_summary.csv")):
    variant = os.path.basename(os.path.dirname(path))
    with open(path) as fh:
        summaries[variant] = list(csv.DictReader(fh))
if not summaries:
    sys.exit(f"No results/<variant>/baseline_summary.csv found under {RESULTS}/")
variants = [v for v in ORDER if v in summaries] + sorted(v for v in summaries if v not in ORDER)

table = []
for v in variants:
    rows = summaries[v]
    n = len(rows)
    with_swap = sum(1 for r in rows if int(r["candidate_swaps"]) > 0)
    lost = sum(float(r["lost_pct"]) for r in rows) / max(n, 1)
    cand = sum(int(r["candidate_swaps"]) for r in rows)
    rep = sum(int(r.get("reprompts") or 0) for r in rows)
    conf = [r["confirmed_swaps"] for r in rows if r.get("confirmed_swaps", "").strip()]
    conf_total = sum(int(c) for c in conf) if conf else ""
    table.append([v, n, round(100 * with_swap / max(n, 1), 1), round(lost, 1), cand, rep,
                  conf_total, f"{len(conf)}/{n}"])

hdr = ["variant", "clips", "clips_with_candidate_swap_%", "mean_lost_%", "candidate_swaps",
       "reprompts", "confirmed_swaps", "clips_reviewed"]
w = [max(len(str(x)) for x in col) for col in zip(hdr, *table)]
for row in [hdr] + table:
    print("  ".join(str(x).ljust(k) for x, k in zip(row, w)))

out = os.path.join(RESULTS, "variant_comparison.csv")
with open(out, "w", newline="") as fh:
    csv.writer(fh).writerows([hdr] + table)
print("\nsaved", out)

# where does each variant end up at the last frame?
print("\nfinal target position (cx, cy) per clip:")
clips = sorted({r["clip"] for rows in summaries.values() for r in rows})
for c in clips:
    parts = []
    for v in variants:
        f = os.path.join(RESULTS, v, f"{c}_overlay.csv")
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            last = list(csv.DictReader(fh))[-1]
        pos = "lost" if float(last["area"]) == 0 else f"({float(last['cx']):.0f},{float(last['cy']):.0f})"
        parts.append(f"{v}: {pos}")
    print(f"  {c}: " + " | ".join(parts))