"""Step 1 of distillation: the teacher (SAM 2.1-L) labels the training videos.

For every clip in clips.txt it tracks
  - the target   (your click, whole-object prompt), and
  - its look-alike (your click in columns 4-5, or found automatically in frame 0),
each as its own single-object run, and writes a DAVIS-style dataset that the SAM 2 training code reads:

  data/distill/JPEGImages/<clip>/00000.jpg ...   (links to data/frames/<clip>/)
  data/distill/Annotations/<clip>/00000.png ...  (palette PNG: 0 background, 1 target, 2 look-alike)
  data/distill/train_list.txt, val_list.txt     (every 5th clip held out for evaluation)
  data/distill/clips_val.txt                    (the held-out clips' lines from clips.txt)
  data/distill/preview/<clip>.mp4               (target red, look-alike blue: check these!)
  data/distill/summary.csv                      (per-clip label statistics)

Label rules
  - Where the two masks overlap, the pixel belongs to the target.
  - If the target LEAVES THE VIEW (last seen at the image border) for longer than --max-gap frames,
    the clip is cut shortly after: with identical objects nobody can know which one comes back.
    Hiding inside the view (behind its twin, under a hand) is kept - that is what we train on.

Usage:
  python make_pseudo_labels.py clips.txt [--teacher sam2.1_large] [--out data/distill]

clips.txt: <clip> <x> <y> [<dx> <dy> | -]   (dx dy = look-alike click; "-" = no look-alike; empty = auto)
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

import run_tracker as rt   # model table, frame loader, perceiver fix and prompt helpers

PALETTE = [0, 0, 0, 220, 40, 40, 40, 110, 230] + [0] * (256 * 3 - 9)


def track_one(pred, frames_dir, n, prompt):
    """Run the model over the whole clip for ONE object. prompt(pred, state) adds the frame-0 prompt.
    Returns (masks list of bool arrays or None, object scores)."""
    masks, scores = [None] * n, np.full(n, np.nan)
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)
    with torch.inference_mode(), amp:
        state = pred.init_state(video_path=frames_dir, offload_video_to_cpu=True, offload_state_to_cpu=True)
        prompt(pred, state)
        for f, _, logits in pred.propagate_in_video(state):
            m = (logits[0, 0] > 0).float().cpu().numpy().astype(bool)
            out = state["output_dict"]["cond_frame_outputs"].get(f) or \
                state["output_dict"]["non_cond_frame_outputs"].get(f)
            scores[f] = float(out["object_score_logits"].flatten()[0]) if out is not None else np.nan
            masks[f] = m if (m.any() and scores[f] >= 0) else None
            rt.prune_state(pred, state, f)
    return masks, scores


def cut_point(tmasks, max_gap, margin=0.03, keep_after=5):
    """Where to cut the clip. A long absence (> max_gap frames) only cuts the clip if the target was
    last seen touching the image border, i.e. it LEFT the view: with identical objects nobody can tell
    which one comes back. If it vanished in the middle of the image it is hidden (behind its twin,
    under a hand) - exactly the case we want to train on - so the clip is kept."""
    n, i = len(tmasks), 0
    while i < n:
        if tmasks[i] is None:
            j = i
            while j < n and tmasks[j] is None:
                j += 1
            if j - i > max_gap and i > 0:
                last = tmasks[i - 1]
                H, W = last.shape
                ys, xs = np.nonzero(last)
                mx, my = margin * W, margin * H
                at_edge = xs.min() < mx or xs.max() > W - 1 - mx or ys.min() < my or ys.max() > H - 1 - my
                if at_edge:
                    return min(n, i + keep_after)
            i = j
        else:
            i += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", help="clips.txt: <clip> <x> <y> [<dx> <dy>]")
    ap.add_argument("--frames-root", default="data/frames")
    ap.add_argument("--out", default="data/distill")
    ap.add_argument("--teacher", default="sam2.1_large", choices=list(rt.MODELS))
    ap.add_argument("--max-gap", type=int, default=15, help="absence longer than this (frames) cuts the clip")
    ap.add_argument("--val-every", type=int, default=5, help="every k-th clip goes to the validation list")
    ap.add_argument("--min-frames", type=int, default=24, help="clips shorter than this after cutting are skipped")
    ap.add_argument("--redo", action="store_true", help="label clips again even if already labelled")
    args = ap.parse_args()

    cfg, ckpt = rt.MODELS[args.teacher]
    ckpt = os.path.join(rt.ROOT, ckpt)
    if not os.path.exists(ckpt):
        sys.exit(f"Teacher checkpoint not found: {ckpt}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pred = rt.build_sam2_video_predictor(cfg, ckpt, device=device)
    print(f"teacher: {args.teacher} on {device}")

    img_root, ann_root, prev_root = (os.path.join(args.out, d) for d in ("JPEGImages", "Annotations", "preview"))
    for d in (img_root, ann_root, prev_root, os.path.join(args.out, "stats")):
        os.makedirs(d, exist_ok=True)

    rows, names = [], []
    with open(args.clips) as fh:
        lines = [l.split("#")[0].split() for l in fh.read().replace("\r", "").splitlines()]
        lines = [l for l in lines if l]                       # drop blank lines and comments
    for parts in lines:
        clip, X, Y = parts[0], int(parts[1]), int(parts[2])
        name = os.path.splitext(clip)[0]
        done_file = os.path.join(args.out, "stats", f"{name}.json")   # not inside Annotations/
        if os.path.exists(done_file) and not args.redo:       # labelled by an earlier (timed-out) job
            rows.append(json.load(open(done_file)))
            names.append(name)
            print(f"=== {name}: already labelled, skipping")
            continue
        frames_dir = os.path.join(args.frames_root, name)
        files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
        if not files:
            print(f"skip {name}: no frames in {frames_dir} (run extract_frames.py first)")
            continue
        n = len(files)
        img0 = cv2.imread(files[0])
        h, w = img0.shape[:2]
        print(f"=== {name}: {n} frames, target click ({X}, {Y})")

        # ---- target: whole-object click ----
        info = {}

        def prompt_target(p, st):
            with rt.WholeObjectClick(p, (X, Y), (w, h)):
                _, _, lg = p.add_new_points_or_box(st, frame_idx=0, obj_id=1,
                                                   points=np.array([[X, Y]], np.float32),
                                                   labels=np.array([1], np.int32))
            info["t0"] = rt.click_component((lg[0, 0] > 0).float().cpu().numpy().astype(bool), (X, Y))

        tmasks, tscores = track_one(pred, frames_dir, n, prompt_target)

        # ---- look-alike: given click or found automatically, prompted with spread clicks ----
        t0 = info["t0"]
        if len(parts) >= 4 and parts[3] == "-":                 # look-alike not visible in frame 0
            dpos, dscale, how = None, 1.0, "none"
        elif len(parts) >= 5:
            dpos, dscale, how = (int(parts[3]), int(parts[4])), 1.0, "given"
        else:
            found = rt.find_lookalike(img0, t0)
            dpos, dscale, how = ((found[0], found[1]), found[3], f"auto {found[2]:.2f}") if found else (None, 1.0, "none")
        dmasks = [None] * n
        if dpos is not None:
            dm0 = rt.transfer_mask(t0, dpos, dscale) & ~t0
            tb = rt.mask_box(t0)
            dmasks, _ = track_one(pred, frames_dir, n,
                                  lambda p, st: rt.prompt_with_points(p, st, 0, 1, dm0, neg=(tb[0], tb[1])))

        # ---- cut, write labels ----
        end = cut_point(tmasks, args.max_gap)
        if end < args.min_frames:
            print(f"skip {name}: only {end} usable frames")
            continue
        vid_img, vid_ann = os.path.join(img_root, name), os.path.join(ann_root, name)
        for d in (vid_img, vid_ann):
            os.makedirs(d, exist_ok=True)
            for old in glob.glob(os.path.join(d, "*.*g")):
                os.remove(old)
        vw = cv2.VideoWriter(os.path.join(prev_root, f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             15, (w // 2, h // 2))
        t_area, d_area = [], []
        for i in range(end):
            lab = np.zeros((h, w), np.uint8)
            if dmasks[i] is not None:
                lab[dmasks[i]] = 2
            if tmasks[i] is not None:
                lab[tmasks[i]] = 1                      # target wins where they overlap
            t_area.append(int((lab == 1).sum()))
            d_area.append(int((lab == 2).sum()))
            im = Image.frombytes("P", (w, h), lab.tobytes())
            im.putpalette(PALETTE)
            im.save(os.path.join(vid_ann, f"{i:05d}.png"))
            os.symlink(os.path.abspath(files[i]), os.path.join(vid_img, f"{i:05d}.jpg"))
            frame = cv2.imread(files[i])
            frame = rt.draw_mask(frame, lab == 2, (255, 128, 0), thick=2, alpha=0.25)
            frame = rt.draw_mask(frame, lab == 1, (0, 0, 255))
            cv2.putText(frame, f"{name}  {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            vw.write(cv2.resize(frame, (w // 2, h // 2)))
        vw.release()

        ta = np.array(t_area)
        rows.append([name, n, end, round(100 * float((ta == 0).mean()), 1),
                     round(100 * sum(a == 0 for a in d_area) / end, 1), how])
        names.append(name)
        json.dump(rows[-1], open(done_file, "w"))
        print(f"    kept {end}/{n} frames | target absent {rows[-1][3]}% | look-alike absent {rows[-1][4]}% ({how})")

    # ---- splits and summary ----
    val = [nm for k, nm in enumerate(names) if args.val_every and k % args.val_every == args.val_every - 1]
    train = [nm for nm in names if nm not in val]
    open(os.path.join(args.out, "train_list.txt"), "w").write("\n".join(train) + "\n")
    open(os.path.join(args.out, "val_list.txt"), "w").write("\n".join(val) + "\n")
    # clips.txt lines of the held-out clips, for evaluating the trained student on them
    with open(os.path.join(args.out, "clips_val.txt"), "w") as fh:
        for parts in lines:
            if os.path.splitext(parts[0])[0] in val:
                fh.write(" ".join(parts) + "\n")
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["clip", "frames", "frames_kept", "target_absent_pct", "lookalike_absent_pct",
                     "lookalike_prompt", "split"])
        for r in rows:
            wr.writerow(r + ["val" if r[0] in val else "train"])
    print(f"\n{len(train)} training clips, {len(val)} validation clips -> {args.out}")
    print("Check the preview videos before training: a wrong teacher label is learned as correct.")


if __name__ == "__main__":
    main()