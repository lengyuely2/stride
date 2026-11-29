"""Copy the model files the Android team needs into models/ (committed to GitHub).

    python export_weights.py

  models/edgetam.pt            original EdgeTAM weights
  models/edgetam_distilled.pt  distilled weights (optimizer state stripped, ~4x smaller)
  models/edgetam.yaml          model config (Hydra) for building the network
Both .pt files load with build_sam2_video_predictor / run_tracker.py --ckpt.
"""
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "models")
SRC_BASE = os.path.join(ROOT, "EdgeTAM/checkpoints/edgetam.pt")
SRC_KD = os.path.join(ROOT, "distill_logs/edgetam_mask_kd/checkpoints/checkpoint.pt")
SRC_CFG = os.path.join(ROOT, "EdgeTAM/sam2/configs/edgetam.yaml")
GITHUB_LIMIT_MB = 100

os.makedirs(OUT, exist_ok=True)

if not os.path.exists(SRC_BASE):
    sys.exit(f"missing {SRC_BASE}")
shutil.copy(SRC_BASE, os.path.join(OUT, "edgetam.pt"))
shutil.copy(SRC_CFG, os.path.join(OUT, "edgetam.yaml"))

if os.path.exists(SRC_KD):
    ck = torch.load(SRC_KD, map_location="cpu", weights_only=False)
    torch.save({"model": ck["model"]}, os.path.join(OUT, "edgetam_distilled.pt"))
else:
    print(f"no distilled checkpoint yet ({SRC_KD}) - exported base model only")

for f in sorted(os.listdir(OUT)):
    mb = os.path.getsize(os.path.join(OUT, f)) / 1e6
    warn = "  <-- over GitHub's 100 MB limit, use Git LFS" if mb > GITHUB_LIMIT_MB else ""
    print(f"models/{f}: {mb:.1f} MB{warn}")