"""Track one clicked object through a folder of frames and save an overlay video + per-frame CSV.

Variants (for the identical-object swap experiment):
    --model edgetam            pretrained EdgeTAM (student baseline)
    --model sam2.1_large       SAM 2.1 Hiera-L (teacher / upper bound)
    --motion                   motion prior: Kalman-guided mask selection + box re-prompting
    --motion --no-reprompt     motion-aware selection only (SAMURAI-style)
    --distractor DX DY         joint target + distractor tracking (objects compete for pixels)
                               + motion-based identity assignment + auto-correction clicks
                               (--no-correct: assignment only; --no-assign: no motion logic)

Usage:
    python run_tracker.py <frames_dir> <x> <y> <out.mp4> [--model edgetam] [--motion]
                          [--distractor DX DY [--no-assign]] [--fps 15]

<x> <y>: pixel coordinates of the target in frame 0 (at the extracted frame size).
"""
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor
import sam2.modeling.backbones.timm as _timm_backbone

# EdgeTAM's timm backbone downloads ImageNet weights from the HF Hub on every build,
# although the EdgeTAM checkpoint overwrites them. Skip that download (also works offline).
_create_model = _timm_backbone.create_model
_timm_backbone.create_model = lambda *a, **k: _create_model(*a, **{**k, "pretrained": False})

# EdgeTAM bug fix: PerceiverResampler.forward_2d uses .view() on an expanded tensor, which
# crashes whenever more than one object is tracked (batch > 1). Same code with .reshape().
import math as _math
import sam2.modeling.perceiver as _perceiver


def _forward_2d_fixed(self, x):
    B, C, H, W = x.shape
    latents_2d = self.latents_2d.unsqueeze(0).expand(B, -1, -1).reshape(-1, 1, C)
    num_window = int(_math.sqrt(self.num_latents_2d))
    window_size = H // num_window
    x = x.permute(0, 2, 3, 1)
    x = _perceiver.window_partition(x, window_size)
    x = x.flatten(1, 2)
    for layer in self.layers:
        latents_2d = layer(latents_2d, x)
    latents_2d = latents_2d.reshape(B, num_window, num_window, C).permute(0, 3, 1, 2)
    pos_2d = self.position_encoding(latents_2d)
    pos_2d = pos_2d.permute(0, 2, 3, 1).flatten(1, 2)
    latents_2d = latents_2d.permute(0, 2, 3, 1).flatten(1, 2)
    latents_2d = self.norm(latents_2d)
    return latents_2d, pos_2d


_perceiver.PerceiverResampler.forward_2d = _forward_2d_fixed

# Memory: the stock loader keeps EVERY frame as a 1024x1024 float tensor (~12 MB each, ~16 GB for a
# 2-minute clip). This loader decodes a frame only when the model asks for it and keeps the last few.
import sam2.sam2_video_predictor as _svp
from PIL import Image as _Image


class LazyFrames:
    def __init__(self, folder, image_size, keep=4):
        self.paths = sorted(glob.glob(os.path.join(folder, "*.jpg")),
                            key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        self.size, self.keep, self.cache = image_size, keep, {}
        self.mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
        with _Image.open(self.paths[0]) as im:
            self.video_width, self.video_height = im.size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if i not in self.cache:
            im = _Image.open(self.paths[i]).convert("RGB").resize((self.size, self.size))
            t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
            self.cache[i] = (t - self.mean) / self.std
            while len(self.cache) > self.keep:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]


def _lazy_load_video_frames(video_path, image_size, offload_video_to_cpu, *a, **k):
    frames = LazyFrames(video_path, image_size)
    return frames, frames.video_height, frames.video_width


_svp.load_video_frames = _lazy_load_video_frames


def prune_state(pred, state, t):
    """Memory: the stock predictor keeps the tracking output of EVERY past frame for EVERY object
    (incl. a 256x256 mask each). Tracking only reads the last num_maskmem frames (memory) and the
    last max_obj_ptrs_in_encoder frames (object pointers), plus conditioning frames (clicks,
    corrections) - drop all other non-conditioning outputs."""
    keep = max(pred.num_maskmem, pred.max_obj_ptrs_in_encoder) * max(pred.memory_temporal_stride_for_eval, 1) + 1
    old = [f for f in state["output_dict"]["non_cond_frame_outputs"] if f < t - keep]
    for f in old:
        state["output_dict"]["non_cond_frame_outputs"].pop(f, None)
        for od in state["output_dict_per_obj"].values():
            od["non_cond_frame_outputs"].pop(f, None)


def tensor_mb(obj, seen=None):
    """Total size (MB) of all tensors reachable from obj; views of one storage are counted once."""
    if seen is None:
        seen = set()
    if isinstance(obj, torch.Tensor):
        st = obj.untyped_storage()
        key = (st.data_ptr(), obj.device.type)
        if key in seen:
            return 0.0
        seen.add(key)
        return st.nbytes() / 2 ** 20
    if isinstance(obj, dict):
        return sum(tensor_mb(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(tensor_mb(v, seen) for v in obj)
    return 0.0


def memory_breakdown(pred, state):
    """MB held by: the tracking state (memory bank, object pointers, masks of every tracked object),
    the decoded-frame cache, and the cached image features of the current frame."""
    track = {k: v for k, v in state.items() if k not in ("images", "cached_features")}
    frames = state["images"]
    cache = getattr(frames, "cache", None)
    return (tensor_mb(track),
            tensor_mb(cache) if cache is not None else tensor_mb(frames),
            tensor_mb(state.get("cached_features", {})))


def pack_mask(m):
    return cv2.imencode(".png", m.astype(np.uint8))[1] if m is not None and m.any() else None


def unpack_mask(b):
    return None if b is None else cv2.imdecode(b, cv2.IMREAD_GRAYSCALE).astype(bool)


ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    # name: (hydra config inside the sam2 package, checkpoint path)
    "edgetam": ("configs/edgetam.yaml", "EdgeTAM/checkpoints/edgetam.pt"),
    "sam2.1_large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "EdgeTAM/checkpoints/sam2.1_hiera_large.pt"),
    "sam2.1_base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "EdgeTAM/checkpoints/sam2.1_hiera_base_plus.pt"),
}


# ============================================================================
# Motion-aware mask selection (SAMURAI-style, training-free)
# ============================================================================
class BoxKalman:
    """Constant-velocity Kalman filter on a box [cx, cy, w, h] (+ velocities)."""

    def __init__(self, box, q=1e-2, r=1e-1):
        self.x = np.zeros(8)
        self.x[:4] = box
        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 100.0
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)
        self.q, self.r = q, r

    def _scale(self):
        s = max(self.x[2], self.x[3], 1.0)
        return s * s

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.eye(8) * self.q * self._scale()
        return self.x[:4].copy()

    def update(self, box):
        R = np.eye(4) * self.r * self._scale()
        y = np.asarray(box) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P


def mask_box(m):
    """Binary mask (H, W) -> [cx, cy, w, h] or None if empty."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], dtype=float)


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class MotionAwareDecoder:
    """Training-free motion prior for SAM 2 / EdgeTAM, applied per tracking frame.

    1) Selection (SAMURAI-style): the mask decoder proposes 3 candidate masks and SAM 2 keeps
       the one with the highest predicted IoU. Here the score is
           alpha * IoU(candidate box, Kalman-predicted box) + (1 - alpha) * predicted IoU.
    2) Re-prompting (for identical objects): if every candidate disagrees with the motion
       prediction (motion IoU < tau) while the object is visible, the decoder is run again
       with the Kalman-predicted box as a box prompt. The corrected mask is kept only if it
       agrees with the prediction. The chosen mask feeds the object pointer and the memory
       encoder exactly as in the original model.
    """

    def __init__(self, model, alpha=0.25, tau=0.3, reprompt=True, warmup=5):
        self.model = model
        self.decoder_forward = model.sam_mask_decoder.forward    # original bound methods
        self.heads_forward = model._forward_sam_heads
        model.sam_mask_decoder.forward = self.decoder_hook       # nn.Module.__call__ routes here
        model._forward_sam_heads = self.heads_hook
        self.alpha, self.tau, self.reprompt, self.warmup = alpha, tau, reprompt, warmup
        self.kf, self.active, self.n_updates = None, False, 0
        self.reset_frame()

    def reset_frame(self):
        self.last_kf_iou = float("nan")  # motion IoU of the mask finally kept
        self.conflict = False
        self.reprompted = False
        self.pred_box = None

    def start(self, low_res_mask):
        box = mask_box(low_res_mask)
        self.kf = BoxKalman(box) if box is not None else None
        self.active = self.kf is not None
        self.n_updates = 0

    def _update(self, box):
        self.kf.update(box)
        self.n_updates += 1

    # -- 1) candidate selection inside the mask decoder -------------------------------
    def decoder_hook(self, *args, **kwargs):
        masks, ious, tokens, obj_logits = self.decoder_forward(*args, **kwargs)
        if not (self.active and kwargs.get("multimask_output", False)) or masks.shape[0] != 1:
            return masks, ious, tokens, obj_logits

        self.reset_frame()
        pred = self.kf.predict()
        self.pred_box = pred
        cand = (masks[0] > 0).float().cpu().numpy().astype(bool)  # (M, h, w) low-res
        kf_ious = []
        for m in cand:
            b = mask_box(m)
            kf_ious.append(box_iou(b, pred) if b is not None else 0.0)
        kf_ious_t = torch.tensor(kf_ious, device=ious.device, dtype=torch.float32)[None]
        score = self.alpha * kf_ious_t + (1 - self.alpha) * ious.float()
        best = int(score.argmax())
        self.last_kf_iou = kf_ious[best]
        visible = float(obj_logits.flatten()[0]) > 0
        if visible:
            if kf_ious[best] < self.tau and self.n_updates >= self.warmup:
                self.conflict = True                 # don't let a suspect mask move the filter
            else:
                b = mask_box(cand[best])
                if b is not None:
                    self._update(b)
        return masks, score.to(ious.dtype), tokens, obj_logits

    # -- 2) motion-guided re-prompting around the SAM heads ---------------------------
    def heads_hook(self, backbone_features, point_inputs=None, mask_inputs=None,
                   high_res_features=None, multimask_output=False):
        out = self.heads_forward(backbone_features, point_inputs=point_inputs,
                                 mask_inputs=mask_inputs, high_res_features=high_res_features,
                                 multimask_output=multimask_output)
        if not (self.reprompt and self.conflict and point_inputs is None and mask_inputs is None):
            return out
        self.conflict = False
        low_res = out[3]                                   # [1, 1, h, w] chosen mask logits
        scale = self.model.image_size / low_res.shape[-1]
        cx, cy, bw, bh = self.pred_box
        box = torch.tensor([[[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy + bh / 2]]],
                           dtype=torch.float32, device=backbone_features.device) * scale
        labels = torch.tensor([[2, 3]], dtype=torch.int32, device=backbone_features.device)
        out2 = self.heads_forward(backbone_features,
                                  point_inputs={"point_coords": box, "point_labels": labels},
                                  mask_inputs=None, high_res_features=high_res_features,
                                  multimask_output=False)
        if float(out2[6].flatten()[0]) <= 0:
            return out
        b = mask_box((out2[3][0, 0] > 0).float().cpu().numpy().astype(bool))
        if b is None or box_iou(b, self.pred_box) < self.tau:
            return out
        self._update(b)
        self.last_kf_iou = box_iou(b, self.pred_box)
        self.reprompted = True
        return out2


# ============================================================================
# Joint target + distractor tracking: motion-based identity assignment
# ============================================================================
class IdentityAssigner:
    """Two tracked model objects (0 = clicked target, 1 = clicked distractor) and two
    identities (T, D), each with its own Kalman filter on the box.

    Each frame:
      1) flip: if the crossed assignment (T<-1, D<-0) fits the predicted motion clearly
         better than the current one, swap which model object carries the target identity;
      2) correct: if an identity's mask disagrees with its own motion prediction (low IoU and
         far away) while the other identity agrees - e.g. both tracks collapsed onto the same
         object - propose a correction: a positive click at the predicted box centre and a
         negative click on the wrong mask. The caller re-prompts SAM 2 on that frame and
         restarts propagation from it (an automatic version of a user correction click).
    The Kalman state is snapshotted per frame so a re-processed frame is not predicted twice."""

    def __init__(self, box_t, box_d, margin=0.3, tau=0.3, warmup=5, cooldown=5):
        self.kf = [BoxKalman(box_t), BoxKalman(box_d)]   # identity T, identity D
        self.perm = [0, 1]                                # identity -> model object index
        self.margin, self.tau, self.warmup, self.cooldown = margin, tau, warmup, cooldown
        self.n_upd = [0, 0]
        self.coast = [0, 0]
        self.last_fix = [-10 ** 9, -10 ** 9]
        self.flipped = False
        self._snap = None
        self.size = [box_t[2] * box_t[3], box_d[2] * box_d[3]]   # typical box area per identity

    def _plausible(self, i, box):
        """A mask far bigger (a hand, the whole table) or far smaller (a fragment) than the
        identity's usual size is treated as 'not visible' rather than as a new position."""
        if box is None:
            return None
        r = (box[2] * box[3]) / max(self.size[i], 1.0)
        return box if 0.4 <= r <= 2.5 else None

    @staticmethod
    def cost(pred, box):
        if box is None:
            return 2.0
        d = np.hypot(box[0] - pred[0], box[1] - pred[1]) / max(np.hypot(pred[2], pred[3]), 1.0)
        return (1.0 - box_iou(pred, box)) + min(d, 1.0)

    def _disagrees(self, pred, box):
        if box is None:
            return False
        d = np.hypot(box[0] - pred[0], box[1] - pred[1]) / max(np.hypot(pred[2], pred[3]), 1.0)
        return box_iou(pred, box) < self.tau and d > 0.5

    def step(self, f_idx, boxes, allow_correct=True):
        """boxes: [box of model obj 0, box of model obj 1] (None = not visible).
        Returns (target model index, corrections) where corrections is a list of
        (model obj index, positive point, negative point or None). If corrections is
        non-empty, nothing is committed: the caller re-prompts and calls step() again
        for the same frame."""
        import copy
        if self._snap is not None and self._snap[0] == f_idx:
            self.kf, self.n_upd, self.coast = copy.deepcopy(self._snap[1])
        else:
            self._snap = (f_idx, copy.deepcopy((self.kf, self.n_upd, self.coast)))
        preds = []
        for i, kf in enumerate(self.kf):
            if self.coast[i] > 10:         # long occlusion (> ~0.7 s): let the velocity decay
                kf.x[4:] *= 0.85
            preds.append(kf.predict())
        self.flipped = False
        if boxes[0] is not None and boxes[1] is not None:
            a, b = self.perm
            straight = self.cost(preds[0], boxes[a]) + self.cost(preds[1], boxes[b])
            crossed = self.cost(preds[0], boxes[b]) + self.cost(preds[1], boxes[a])
            if crossed + self.margin < straight:
                self.perm = [b, a]
                self.flipped = True

        fixes = []
        if allow_correct and not self.flipped:
            obs = [self._plausible(i, boxes[self.perm[i]]) for i in (0, 1)]
            bad = [self.n_upd[i] >= self.warmup and self._disagrees(preds[i], obs[i]) for i in (0, 1)]
            for i in (0, 1):
                j = 1 - i
                other_ok = obs[j] is None or not self._disagrees(preds[j], obs[j])
                if bad[i] and other_ok and f_idx - self.last_fix[i] >= self.cooldown:
                    pos = (float(preds[i][0]), float(preds[i][1]))
                    neg = (float(obs[i][0]), float(obs[i][1]))
                    fixes.append((self.perm[i], pos, neg))
                    self.last_fix[i] = f_idx
        if fixes:
            return self.perm[0], fixes

        for i in (0, 1):
            box = self._plausible(i, boxes[self.perm[i]])
            if box is not None:
                self.kf[i].update(box)
                self.size[i] = 0.9 * self.size[i] + 0.1 * box[2] * box[3]
                self.n_upd[i] += 1
                self.coast[i] = 0
            else:
                self.coast[i] += 1
        self._snap = None
        return self.perm[0], []


def find_lookalike(img, target_mask, min_score=0.5, exclude_masks=(), template_img=None, skip_self=True):
    """Frame 0: crop the clicked target (its mask's box), template-match it over the frame with
    the target's own area blanked out, and return the best match centre as the distractor click.
    Works for identical / near-identical objects. Returns (x, y, score, scale) or None."""
    box = mask_box(target_mask)
    if box is None:
        return None
    cx, cy, bw, bh = box
    x0, y0 = int(max(cx - bw / 2, 0)), int(max(cy - bh / 2, 0))
    x1, y1 = int(min(cx + bw / 2, img.shape[1])), int(min(cy + bh / 2, img.shape[0]))
    tmpl = (template_img if template_img is not None else img)[y0:y1, x0:x1]
    if tmpl.shape[0] < 8 or tmpl.shape[1] < 8:
        return None
    best = None
    for scale in (0.8, 0.9, 1.0, 1.1, 1.25):       # the twin may sit nearer / further away
        t = cv2.resize(tmpl, None, fx=scale, fy=scale)
        if t.shape[0] >= img.shape[0] or t.shape[1] >= img.shape[1]:
            continue
        res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        th, tw = t.shape[:2]
        # blank out matches that overlap the target itself
        ry0, ry1 = max(int(cy - bh / 2 - th / 2), 0), int(cy + bh / 2 - th / 2)
        rx0, rx1 = max(int(cx - bw / 2 - tw / 2), 0), int(cx + bw / 2 - tw / 2)
        if skip_self:
            res[ry0:max(ry1, ry0 + 1), rx0:max(rx1, rx0 + 1)] = -1
        for em in exclude_masks:                        # also skip other already-tracked objects
            # each entry: a box [cx, cy, w, h] or a 2-D mask
            eb = None if em is None else (np.asarray(em, float) if np.ndim(em) == 1 else mask_box(em))
            if eb is not None:
                # block every match window that would overlap the other object (touching is fine)
                hx, hy = 0.9 * (eb[2] + tw) / 2, 0.9 * (eb[3] + th) / 2
                ey0, ey1 = max(int(eb[1] - hy - th / 2), 0), int(eb[1] + hy - th / 2)
                ex0, ex1 = max(int(eb[0] - hx - tw / 2), 0), int(eb[0] + hx - tw / 2)
                res[ey0:max(ey1, ey0 + 1), ex0:max(ex1, ex0 + 1)] = -1
        _, score, _, loc = cv2.minMaxLoc(res)
        if best is None or score > best[2]:
            best = (int(loc[0] + tw / 2), int(loc[1] + th / 2), float(score), scale)
    return best if best is not None and best[2] >= min_score else None


def click_component(mask, pt=None):
    """The connected part of a mask that contains pt (or the largest part): drops stray blobs and
    any piece that leaked onto the twin."""
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    k = 0
    if pt is not None:
        x, y = int(np.clip(pt[0], 0, m.shape[1] - 1)), int(np.clip(pt[1], 0, m.shape[0] - 1))
        k = lab[y, x]
    if k == 0:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


class WholeObjectClick:
    """For the first click: SAM proposes 3 nested masks (sub-part, part, whole object) and keeps the
    one with the highest predicted IoU - often a label or pattern on the object. Inside this context
    the largest candidate is kept instead, unless SAM itself rates it unlikely (predicted IoU <
    min_iou: usually the object merged with its surroundings), then the next largest."""

    def __init__(self, pred, click_xy, frame_wh, max_frac=0.25, min_iou=0.6):
        self.dec, self.max_frac, self.min_iou = pred.sam_mask_decoder, max_frac, min_iou
        self.click = (click_xy[0] / frame_wh[0], click_xy[1] / frame_wh[1])   # normalised

    def __enter__(self):
        orig = self.dec.forward

        def forward(*a, **k):
            masks, ious, tokens, obj = orig(*a, **k)
            if k.get("multimask_output", False) and masks.shape[1] > 1 and masks.shape[0] == 1:
                cand = (masks[0] > 0).cpu().numpy()                         # [M, h, w]
                h, w = cand.shape[1:]
                pt = (self.click[0] * w, self.click[1] * h)
                area = [click_component(c, pt).mean() if c.any() else 0.0 for c in cand]
                pi = ious[0].float().cpu().numpy()
                area = [a if a < self.max_frac else -1.0 for a in area]
                big = int(np.argmax(area))
                if pi[big] < self.min_iou and sum(a > 0 for a in area) > 1:
                    area[big] = -1.0               # largest one is the object + surroundings
                if max(area) < 0:                  # nothing qualifies: keep SAM's own choice
                    return masks, ious, tokens, obj
                pick = torch.nn.functional.one_hot(torch.tensor(int(np.argmax(area))), masks.shape[1])
                ious = pick.to(ious.device, ious.dtype)[None] + 0.01 * ious
            return masks, ious, tokens, obj

        self.dec.forward = forward
        return self

    def __exit__(self, *exc):
        del self.dec.forward                     # back to the class method


def points_from_mask(mask, k=3):
    """k positive clicks spread along the object's long axis (inside the mask, away from its edge).
    Several clicks spanning the object make SAM return the whole object, not a label on it."""
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    if not m.any():
        m = mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return []
    cx, cy = xs.mean(), ys.mean()
    tall = (ys.max() - ys.min()) >= (xs.max() - xs.min())
    vals = ys if tall else xs
    pts = []
    for q in np.linspace(0.2, 0.8, k):
        target = np.quantile(vals, q)
        tx, ty = (cx, target) if tall else (target, cy)
        i = int(np.argmin((xs - tx) ** 2 + (ys - ty) ** 2))       # nearest pixel inside the mask
        pts.append((float(xs[i]), float(ys[i])))
    return pts


def prompt_with_points(pred, state, f_idx, obj_id, mask, neg=None):
    pts = points_from_mask(mask)
    lbl = [1] * len(pts)
    if neg is not None:
        pts.append((float(neg[0]), float(neg[1])))
        lbl.append(0)
    return pred.add_new_points_or_box(state, frame_idx=f_idx, obj_id=obj_id,
                                      points=np.array(pts, dtype=np.float32),
                                      labels=np.array(lbl, dtype=np.int32))


def transfer_mask(src_mask, center, scale=1.0):
    """Copy the whole-object mask of one twin onto the other: crop it, scale it, and paste it
    centred at `center`. Prompting the look-alike with this mask (instead of a single click)
    segments the whole object, not a label or pattern on it."""
    box = mask_box(src_mask)
    H, W = src_mask.shape
    out = np.zeros((H, W), dtype=bool)
    if box is None:
        return out
    cx, cy, bw, bh = box
    x0, y0 = int(max(cx - bw / 2, 0)), int(max(cy - bh / 2, 0))
    crop = src_mask[y0:int(cy + bh / 2), x0:int(cx + bw / 2)].astype(np.uint8)
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).astype(bool)
    ch, cw = crop.shape
    px, py = int(center[0] - cw / 2), int(center[1] - ch / 2)
    sx0, sy0 = max(0, -px), max(0, -py)
    dx0, dy0 = max(0, px), max(0, py)
    dx1, dy1 = min(W, px + cw), min(H, py + ch)
    if dx1 > dx0 and dy1 > dy0:
        out[dy0:dy1, dx0:dx1] = crop[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0]
    return out


def draw_mask(img, m, color, thick=3, alpha=0.3):
    if m is None or not m.any():
        return img
    tint = img.copy()
    tint[m] = color
    img = cv2.addWeighted(tint, alpha, img, 1 - alpha, 0)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, color, thick)
    return img


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("x", type=int)
    ap.add_argument("y", type=int)
    ap.add_argument("out", nargs="?", default="results/overlay.mp4")
    ap.add_argument("--model", default="edgetam", choices=list(MODELS))
    ap.add_argument("--motion", action="store_true", help="motion-aware mask selection")
    ap.add_argument("--alpha", type=float, default=0.25, help="weight of the motion score")
    ap.add_argument("--tau", type=float, default=0.3, help="motion IoU below this = conflict")
    ap.add_argument("--no-reprompt", action="store_true",
                    help="motion-aware selection only (no box re-prompting)")
    ap.add_argument("--distractor", type=int, nargs=2, metavar=("DX", "DY"),
                    help="joint tracking: click point of the look-alike in frame 0")
    ap.add_argument("--show-distractor", action="store_true",
                    help="joint tracking: also highlight the distractor (blue) in the overlay video")
    ap.add_argument("--distractor-prompt", choices=["points", "mask", "click"], default="points",
                    help="prompt the look-alike with clicks spread over the target's transferred mask "
                         "(default), with that mask itself, or with a single click")
    ap.add_argument("--auto-distractor", action="store_true",
                    help="joint tracking: find the look-alike in frame 0 automatically")
    ap.add_argument("--no-assign", action="store_true",
                    help="joint tracking without any motion logic (non-overlap only)")
    ap.add_argument("--no-correct", action="store_true",
                    help="joint tracking with identity assignment but no auto-correction clicks")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint to load instead of the model's default (e.g. a distilled EdgeTAM)")
    ap.add_argument("--fps", type=float, default=15.0)
    args = ap.parse_args()
    X, Y, OUT = args.x, args.y, args.out
    joint = args.distractor is not None or args.auto_distractor
    if joint and args.motion:
        sys.exit("--motion and --distractor can't be combined yet")

    files = sorted(glob.glob(os.path.join(args.frames, "*.jpg")))
    if not files:
        sys.exit(f"No .jpg frames found in {args.frames}")
    h, w = cv2.imread(files[0]).shape[:2]
    print(f"{len(files)} frames, size {w}x{h}, click at ({X}, {Y})"
          + (f", distractor at ({args.distractor[0]}, {args.distractor[1]})" if args.distractor else ""))
    for (px, py) in [(X, Y)] + ([tuple(args.distractor)] if args.distractor else []):
        if not (0 <= px < w and 0 <= py < h):
            sys.exit(f"Click ({px}, {py}) is outside the {w}x{h} frame - check x/y order in clips.txt")

    cfg, ckpt = MODELS[args.model]
    ckpt = args.ckpt if args.ckpt else os.path.join(ROOT, ckpt)
    if not os.path.exists(ckpt):
        sys.exit(f"Checkpoint not found: {ckpt}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # joint tracking: objects compete for pixels, both in the output and in what is written to memory
    overrides = ["++model.non_overlap_masks=true", "++model.non_overlap_masks_for_mem_enc=true"] if joint else []
    pred = build_sam2_video_predictor(cfg, ckpt, device=device, hydra_overrides_extra=overrides)
    if joint:
        pred.add_all_frames_to_correct_as_cond = True   # an auto-correction becomes a memory anchor

    motion = None
    if args.motion:
        motion = MotionAwareDecoder(pred, alpha=args.alpha, tau=args.tau,
                                    reprompt=not args.no_reprompt)

    use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)
    print(f"model: {args.model} | motion: {args.motion} | joint: {joint}"
          f"{' (no assign)' if joint and args.no_assign else ''} | device: {device} | "
          f"precision: {'bf16' if use_bf16 else 'fp32'}")

    masks, dmasks, rows_by_frame, mem_by_frame = {}, {}, {}, {}
    assigner, fix_frames, reacq_frames = None, set(), set()
    REACQ_AFTER, REACQ_COOLDOWN, REACQ_SCORE = 8, 15, 0.6
    last_reacq = [-10 ** 9, -10 ** 9]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), amp:
        state = pred.init_state(video_path=args.frames, async_loading_frames=True,
                                offload_video_to_cpu=True, offload_state_to_cpu=True)
        import contextlib
        with (WholeObjectClick(pred, (X, Y), (w, h)) if joint else contextlib.nullcontext()):
            _, _, logits0 = pred.add_new_points_or_box(
                state, frame_idx=0, obj_id=1,
                points=np.array([[X, Y]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),
            )
        print("frame 0 target mask pixels (from click):", int((logits0[0, 0] > 0).sum()))
        tmask0 = click_component((logits0[0, 0] > 0).float().cpu().numpy().astype(bool), (X, Y))
        ref_mask = tmask0               # clean reference (identical twins share it) for re-acquisition
        d_scale = 1.0
        img0 = cv2.imread(files[0])
        if joint and args.distractor is None:
            found = find_lookalike(img0, tmask0)
            if found is None:
                sys.exit("auto-distractor: no look-alike found in frame 0 - pass --distractor DX DY")
            args.distractor, d_scale = [found[0], found[1]], found[3]
            print(f"auto-distractor: look-alike at ({found[0]}, {found[1]}), match score {found[2]:.2f}")
        if joint:
            # prompt the twin with the target's whole-object mask moved onto it (not a single click)
            dmask0 = transfer_mask(tmask0, args.distractor, d_scale) & ~tmask0
            if args.distractor_prompt == "points":
                tb = mask_box(tmask0)
                _, _, logits0 = prompt_with_points(pred, state, 0, 2, dmask0, neg=(tb[0], tb[1]))
            elif args.distractor_prompt == "mask":
                _, _, logits0 = pred.add_new_mask(state, frame_idx=0, obj_id=2, mask=dmask0)
            else:
                with WholeObjectClick(pred, args.distractor, (w, h)):
                    _, _, logits0 = pred.add_new_points_or_box(
                        state, frame_idx=0, obj_id=2, points=np.array([args.distractor], dtype=np.float32),
                        labels=np.array([1], dtype=np.int32))
            print(f"frame 0 distractor mask pixels ({args.distractor_prompt} prompt):", int((logits0[1, 0] > 0).sum()))
        if motion is not None:
            obj_out = state["temp_output_dict_per_obj"][0]["cond_frame_outputs"][0]
            motion.start((obj_out["pred_masks"][0, 0] > 0).float().cpu().numpy().astype(bool))

        t0 = time.time()
        start, finished, n_fix = None, False, 0
        max_fix = max(10, len(files) // 20)
        while not finished:
            restarted = False
            for f_idx, obj_ids, logits in pred.propagate_in_video(state, start_frame_idx=start):
                od = state["output_dict"]
                out = od["cond_frame_outputs"].get(f_idx) or od["non_cond_frame_outputs"].get(f_idx)
                scores = out["object_score_logits"].float().flatten().cpu().numpy() if out is not None \
                    else np.full(len(obj_ids), np.nan)
                all_m = [(logits[k, 0] > 0).float().cpu().numpy().astype(bool) for k in range(len(obj_ids))]
                t_idx, flip, fixed = 0, "", ""
                if joint and not args.no_assign:
                    boxes = [mask_box(m) if (m.any() and scores[k] >= 0) else None for k, m in enumerate(all_m)]
                    # re-acquire: an identity lost for a while (e.g. stayed hidden) while its twin is
                    # visible -> find the twin's look-alike in this frame and re-prompt with its mask
                    reacq = None
                    if assigner is not None and n_fix < max_fix and not args.no_correct:
                        for i in (0, 1):
                            j = 1 - i
                            ki, kj = assigner.perm[i], assigner.perm[j]
                            if (boxes[ki] is None and boxes[kj] is not None
                                    and assigner.coast[i] >= REACQ_AFTER
                                    and f_idx - last_reacq[i] >= REACQ_COOLDOWN):
                                last_reacq[i] = f_idx
                                img_t = cv2.imread(files[f_idx])
                                twin_box = assigner.kf[j].x[:4].copy()      # twin's expected box
                                found = find_lookalike(img_t, ref_mask, min_score=REACQ_SCORE,
                                                       exclude_masks=[twin_box], template_img=img0,
                                                       skip_self=False)
                                if found is not None:
                                    # motion gate: must reappear near where this identity is expected
                                    pb = assigner.kf[i].x[:4]
                                    gate = 1.5 * max(np.hypot(pb[2], pb[3]), 1.0)
                                    if np.hypot(found[0] - pb[0], found[1] - pb[1]) > gate:
                                        found = None
                                if found is not None:
                                    nm = transfer_mask(ref_mask, (found[0], found[1]), found[3])
                                    if nm.any():
                                        reacq = (ki, nm, found)
                                        break
                    if reacq is not None:
                        ki, nm, found = reacq
                        twin = assigner.kf[1 - assigner.perm.index(ki)].x[:2]
                        prompt_with_points(pred, state, f_idx, obj_ids[ki], nm, neg=twin)
                        print(f"frame {f_idx}: re-acquired {'target' if ki == assigner.perm[0] else 'distractor'}"
                              f" at ({found[0]}, {found[1]}), score {found[2]:.2f}")
                        n_fix += 1
                        fix_frames.add(f_idx)
                        reacq_frames.add(f_idx)
                        start, restarted = f_idx, True
                        break
                    if assigner is None:
                        if boxes[0] is not None and boxes[1] is not None:
                            assigner = IdentityAssigner(boxes[0], boxes[1])
                    else:
                        allow = (not args.no_correct) and n_fix < max_fix
                        t_idx, fixes = assigner.step(f_idx, boxes, allow_correct=allow)
                        if fixes:
                            for k, pos, neg in fixes:
                                pts = [pos] + ([neg] if neg is not None else [])
                                lbl = [1] + ([0] if neg is not None else [])
                                pred.add_new_points_or_box(
                                    state, frame_idx=f_idx, obj_id=obj_ids[k],
                                    points=np.array(pts, dtype=np.float32),
                                    labels=np.array(lbl, dtype=np.int32))
                            n_fix += len(fixes)
                            fix_frames.add(f_idx)
                            start, restarted = f_idx, True
                            break                      # re-propagate from the corrected frame
                        flip = int(assigner.flipped)
                    fixed = int(f_idx in fix_frames)
                m = all_m[t_idx]
                masks[f_idx] = pack_mask(m)                    # ~KB per frame instead of ~1 MB
                if joint and args.show_distractor:
                    dmasks[f_idx] = pack_mask(all_m[1 - t_idx])
                prune_state(pred, state, f_idx)
                mem_by_frame[f_idx] = memory_breakdown(pred, state)
                score = float(scores[t_idx])
                ys, xs = np.nonzero(m)
                cx, cy = (float(xs.mean()), float(ys.mean())) if len(xs) else (-1.0, -1.0)
                kf_iou = motion.last_kf_iou if (motion is not None and f_idx > 0) else float("nan")
                rep = int(motion.reprompted) if (motion is not None and f_idx > 0) else ""
                if joint and not args.no_assign:
                    rep = fixed
                dcols = ("", "", "")
                if joint:
                    dm = all_m[1 - t_idx]
                    dys, dxs = np.nonzero(dm)
                    dcols = (len(dxs), round(float(dxs.mean()), 1) if len(dxs) else -1.0,
                             round(float(dys.mean()), 1) if len(dxs) else -1.0)
                rows_by_frame[f_idx] = (f_idx, len(xs), round(cx, 1), round(cy, 1), round(score, 3),
                                        "" if np.isnan(kf_iou) else round(kf_iou, 3), rep, flip) + dcols \
                    + tuple(round(v, 2) for v in mem_by_frame[f_idx])
            if not restarted:
                finished = True
        rows = [rows_by_frame[k] for k in sorted(rows_by_frame)]
        elapsed = time.time() - t0

    n_tracked = sum(int(m is not None) for m in masks.values())
    print(f"frames with a target mask: {n_tracked} / {len(files)}")
    if joint and not args.no_assign:
        print("identity flips:", sum(1 for r in rows if r[7] == 1),
              "| auto-corrections:", len(fix_frames - reacq_frames),
              "| re-acquisitions:", len(reacq_frames))
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    gpu = f", GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if device == "cuda" else ""
    weights = sum(p.numel() * p.element_size() for p in pred.parameters()) / 2 ** 20
    peak = [max(v[k] for v in mem_by_frame.values()) for k in range(3)]
    total = weights + sum(peak)
    n_obj = 2 if joint else 1
    print(f"memory ({n_obj} object{'s' if n_obj > 1 else ''}): model weights {weights:.1f} MB | "
          f"tracking state peak {peak[0]:.1f} MB | frame cache {peak[1]:.1f} MB | "
          f"image features {peak[2]:.1f} MB | total {total:.1f} MB")
    print(f"memory: process CPU peak {rss:.2f} GB{gpu}")
    print(f"tracking speed: {len(rows) / elapsed:.1f} frames/s ({1000 * elapsed / max(len(rows), 1):.1f} ms/frame)")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    csv_path = os.path.splitext(OUT)[0] + ".csv"
    with open(csv_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "area", "cx", "cy", "obj_score", "motion_iou", "reprompt", "id_flip",
                     "d_area", "d_cx", "d_cy", "state_mb", "frame_cache_mb", "features_mb"])
        wr.writerows(rows)
    print("saved", csv_path)

    label = args.model + (" (" + os.path.basename(os.path.dirname(os.path.dirname(args.ckpt))) + ")" if args.ckpt else "")
    if args.motion:
        label += " + motion" + ("" if args.no_reprompt else " + reprompt")
    if joint:
        label += " + joint" + ("" if args.no_assign else (" + assign" if args.no_correct else " + assign + correct"))
    vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for i, f in enumerate(files):
        img = cv2.imread(f)
        if joint:
            if args.show_distractor:
                img = draw_mask(img, unpack_mask(dmasks.get(i)), (255, 128, 0), thick=2, alpha=0.2)  # blue
        m = unpack_mask(masks.get(i))
        if m is not None and m.any():
            img = draw_mask(img, m, (0, 0, 255))                                    # target: red
        else:
            cv2.putText(img, "TARGET LOST", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if i == 0:
            cv2.circle(img, (X, Y), 8, (0, 255, 255), -1)
            if joint:
                cv2.circle(img, tuple(int(v) for v in args.distractor), 8, (255, 255, 0), -1)
        cv2.putText(img, str(i), (w - 90, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(img, label, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if i in mem_by_frame:
            st, fc, ft = mem_by_frame[i]
            cv2.putText(img, f"mem {weights + st + fc + ft:.0f} MB (state {st:.0f} MB)", (20, h - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        vw.write(img)
    vw.release()
    print("saved", OUT)


if __name__ == "__main__":
    main()
