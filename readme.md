# STRIDE – Spatial-aware tracking of identical objects (ECE 690D, Group 4)

Tap an object; EdgeTAM tracks it. The distilled model (teacher: SAM 2.1-L) is trained to reduce identity swaps between identical objects.

## What's here
| Path | What it is |
|---|---|
| `models/edgetam.pt` | Original EdgeTAM weights |
| `models/edgetam_distilled.pt` | Distilled EdgeTAM weights (same architecture) |
| `models/edgetam.yaml` | Model config |
| `run_tracker.py` | Reference tracking loop: prompts, memory pruning, distractor tracking (Kalman + identity assignment). **Port this logic to the app.** |
| `patch_edgetam.py` | Required fix for EdgeTAM (`.view` → `.reshape` in the perceiver) |
| `extract_frames.py` | Video → frames |
| `flag_swaps.py`, `compare_variants.py` | Evaluation |
| `make_pseudo_labels.py`, `check_labels.py` | Distillation data pipeline |

## Setup (PC)
```bash
git clone https://github.com/facebookresearch/EdgeTAM.git
pip install -e EdgeTAM
pip install -r requirements.txt
python patch_edgetam.py
```

## Run on a video
```bash
python extract_frames.py video.mp4 frames/clip 2000
python run_tracker.py frames/clip X Y out.mp4 --model edgetam --ckpt models/edgetam_distilled.pt
python run_tracker.py frames/clip X Y out.mp4 --model edgetam --ckpt models/edgetam_distilled.pt --auto-distractor --show-distractor
```
`X Y` = pixel you tap on frame 0.

## Android conversion (to do)
1. Export to LiteRT (`.tflite`) with `ai-edge-torch` as four parts: image encoder, prompt encoder + mask decoder, memory encoder, memory attention. Fixed 1024×1024 input, FP16 first.
2. Check each part against PyTorch on the same frames (mask IoU > 0.95).
3. Kotlin app: CameraX → encoder → decoder on tap → memory update → mask overlay. Memory bank and distractor logic come from `run_tracker.py`. Use the LiteRT GPU delegate.
4. Target device: Redmi Pad Pro 5G.