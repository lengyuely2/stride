"""Export the group's STRIDE checkpoint and compare Android graphs with PyTorch."""
from pathlib import Path
import hashlib
import json
import subprocess
import types

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import yaml

from portable_attention import PortableAttention
from sam2.build_sam import build_sam2
import sam2
import sam2.modeling.backbones.timm as trunk

ANDROID = Path(__file__).resolve().parents[1]
STRIDE = ANDROID.parent
WEIGHTS = STRIDE / "models/edgetam_distilled.pt"
OUT = ANDROID / "models/stride-distilled"
OUT.mkdir(exist_ok=True)


class ImageEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([.485, .456, .406]))
        self.register_buffer("std", torch.tensor([.229, .224, .225]))

    def forward(self, rgb):
        image = ((rgb - self.mean) / self.std).permute(0, 3, 1, 2).contiguous()
        high1, high2, raw = self.model.forward_image(image)["backbone_fpn"]
        raw = raw.permute(0, 2, 3, 1)
        return raw, high1, high2, raw + self.model.no_mem_embed.reshape(1, 1, 1, -1)


class Decoder(nn.Module):
    def __init__(self, model, multimask):
        super().__init__()
        self.model = model
        self.multimask = multimask

    def forward(self, features, high1, high2, coords, labels):
        prompts = {"point_coords": coords * 1024, "point_labels": labels.int()}
        heads = self.model._forward_sam_heads(features.permute(0, 3, 1, 2), prompts,
                    high_res_features=[high1, high2], multimask_output=self.multimask)
        return heads[3], heads[2].amax(dim=1), heads[5], heads[6]


def portable_points(self, points, labels, pad):
    points = points + 0.5
    if pad:
        points = torch.cat((points, torch.zeros_like(points[:, :1])), dim=1)
        labels = torch.cat((labels, -torch.ones_like(labels[:, :1])), dim=1)
    emb = self.pe_layer.forward_with_coords(points, self.input_image_size)
    emb = torch.where((labels == -1).unsqueeze(-1), self.not_a_point_embed.weight, emb)
    for i, embedding in enumerate(self.point_embeddings):
        emb = emb + (labels == i).unsqueeze(-1) * embedding.weight
    return emb


class MemoryEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def features_and_positions(self, raw, prob):
        m = self.model
        masks = prob * m.sigmoid_scale_for_mem_enc + m.sigmoid_bias_for_mem_enc
        encoded = m.memory_encoder(raw, masks, skip_mask_sigmoid=True)
        return m.spatial_perceiver(encoded["vision_features"], encoded["vision_pos_enc"][0])

    def forward(self, raw, prob):
        return self.features_and_positions(raw, prob)[0]


def export(name, module, args, inputs, outputs, dynamic=None):
    print("Exporting", name, flush=True)
    torch.onnx.export(module.eval(), args, str(OUT / (name + ".onnx")), opset_version=17,
                      input_names=inputs, output_names=outputs, dynamic_axes=dynamic)


def load_frame(name):
    path = Path(__file__).resolve().parent / "fixtures" / name
    rgb = np.array(Image.open(path).convert("RGB").resize((1024, 1024)), dtype=np.float32)
    return torch.from_numpy(rgb / 255)[None]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main():
    config = "configs/edgetam.yaml"
    assert yaml.safe_load((Path(sam2.__file__).resolve().parent / config).read_text()) == yaml.safe_load((STRIDE / "models/edgetam.yaml").read_text())
    create = trunk.create_model
    trunk.create_model = lambda *a, **kw: create(*a, **{**kw, "pretrained": False})
    model = build_sam2(config, ckpt_path=None, device="cpu").eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"], strict=True)
    encoder, mem, attention = ImageEncoder(model).eval(), MemoryEncoder(model).eval(), PortableAttention(model).eval()
    img = load_frame("0000.jpg")
    raw, h1, h2, initial = encoder(img)
    pts = torch.tensor([[[.305, .35], [.305, .65]]])
    labels = torch.ones(1, 2)
    one, two = Decoder(model, True).eval(), Decoder(model, False).eval()
    args1 = (initial, h1, h2, pts[:, :1], labels[:, :1])
    args2 = (initial, h1, h2, pts, labels)
    ref1, ref2 = one(*args1), two(*args2)
    prob = (F.interpolate(ref2[0], (1024, 1024), mode="bilinear", align_corners=False) > 0).float()
    memargs = (raw.permute(0, 3, 1, 2), prob)
    features, pos = mem.features_and_positions(*memargs)
    temporal = model.maskmem_tpos_enc.reshape(-1, 64)
    pos.numpy().astype("<f4").tofile(OUT / "spatial_positions.bin")
    temporal.numpy().astype("<f4").tofile(OUT / "temporal_positions.bin")
    img_next = load_frame("0015.jpg")
    raw_next, n1, n2, _ = encoder(img_next)
    def original_attention(raw, features, positions, pointers):
        memory = torch.cat((features.reshape(-1, 64), pointers)).unsqueeze(1)
        pe = torch.cat((positions.reshape(-1, 64), torch.zeros_like(pointers))).unsqueeze(1)
        return model.memory_attention(curr=[raw.reshape(1, 4096, 256).transpose(0, 1)],
                    curr_pos=[attention.current_pos.transpose(0, 1)], memory=memory, memory_pos=pe,
                    num_obj_ptr_tokens=len(pointers), num_spatial_mem=len(features)).transpose(0, 1).reshape_as(raw)
    attargs = (raw_next, features, pos + temporal[6], ref2[2].reshape(4, 64))
    conditioned = original_attention(*attargs)
    blank_xy, blank_labels = torch.zeros_like(pts[:, :1]), -torch.ones_like(labels[:, :1])
    ref_next = one(conditioned, n1, n2, blank_xy, blank_labels)
    model.sam_prompt_encoder._embed_points = types.MethodType(portable_points, model.sam_prompt_encoder)
    export("encoder", encoder, (img,), ["rgb"], ["raw", "high1", "high2", "initial"])
    dec_inputs = ["features", "high1", "high2", "coords", "labels"]
    dec_outputs = ["mask", "score", "pointer", "object_logit"]
    export("decoder_single", one, args1, dec_inputs, dec_outputs)
    export("decoder_pair", two, args2, dec_inputs, dec_outputs)
    export("memory_encoder", mem, memargs, ["raw_nchw", "mask_probability"], ["stored"])
    export("memory_attention", attention, attargs, ["image_features", "spatial_memory", "spatial_positions", "object_pointers"],
           ["conditioned_features"], {"spatial_memory": {0:"frames"}, "spatial_positions": {0:"frames"}, "object_pointers": {0:"tokens"}})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_cpu_mem_arena = False
    sessions = {}
    def run(name, *args):
        if name not in sessions:
            sessions[name] = ort.InferenceSession(str(OUT / (name + ".onnx")), options, providers=["CPUExecutionProvider"])
        session = sessions[name]
        feed = {key.name: np.ascontiguousarray(x) for key,x in zip(session.get_inputs(),args)}
        return session.run(None, feed)
    def compare(expected, actual, mask=False):
        expected = expected.numpy()
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        if mask:
            a,b = expected > 0, actual > 0
            assert a.sum() > 30, "Parity test requires a visible target"
            iou = int((a & b).sum()) / int((a | b).sum())
            assert iou > .95, iou
            return {"iou": iou, "reference_pixels": int(a.sum()), "export_pixels": int(b.sum())}
        rmse = float(np.sqrt(np.mean((expected-actual)**2)))
        assert rmse < .005, rmse
        return rmse
    print("Checking reference parity", flush=True)
    eraw, eh1, eh2, einit = run("encoder", img)
    report = {"encoder_rmse":[compare(a,b) for a,b in zip((raw,h1,h2,initial),(eraw,eh1,eh2,einit))]}
    for mode, reference, clicks, lbl in [("single", ref1, args1[-2], args1[-1]), ("pair", ref2, pts, labels)]:
        pred = run("decoder_"+mode, einit, eh1, eh2, clicks, lbl)
        report["prompt_"+mode] = compare(reference[0], pred[0], mask=True)
        for a,b in zip(reference[1:],pred[1:]): compare(a,b)
    eprob = (F.interpolate(torch.from_numpy(pred[0]),(1024,1024),mode="bilinear",align_corners=False)>0).float()
    stored, = run("memory_encoder", eraw.transpose(0,3,1,2), eprob)
    report["memory_encoder_rmse"] = compare(features, stored)
    r, n1, n2, _ = run("encoder", img_next)
    pos_real = np.fromfile(OUT/"spatial_positions.bin","<f4").reshape(1,512,64) + temporal[6].numpy()
    c, = run("memory_attention", r, stored, pos_real, pred[2].reshape(4,64))
    report["attention_rmse"] = compare(conditioned,c)
    out = run("decoder_single", c,n1,n2,blank_xy,blank_labels)
    report["next_frame"] = compare(ref_next[0], out[0], mask=True)
    for size in [3,7]:
        args = (raw_next,features.repeat(size,1,1),attargs[2].repeat(size,1,1),attargs[3].repeat(size,1))
        report["bank_"+str(size)+"_rmse"] = compare(original_attention(*args),run("memory_attention",*args)[0])
    manifest = {"model":"STRIDE distilled EdgeTAM","source_commit":subprocess.check_output(["git","-C",str(STRIDE),"rev-parse","HEAD"],text=True).strip(),
           "checkpoint":WEIGHTS.name, "checkpoint_sha256":sha(WEIGHTS), "parity":report,
           "assets":{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.suffix in {".onnx",".bin"}}}
    (OUT/"stride-model.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest,indent=2),flush=True)


if __name__ == "__main__":
    main()
