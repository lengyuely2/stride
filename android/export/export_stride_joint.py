"""Additional mobile STRIDE graphs for whole-object clicks, corrections and joint memory."""
import json
import types
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
import torch.nn.functional as F
from export_stride import (ImageEncoder, MemoryEncoder, STRIDE, WEIGHTS, OUT,
                           build_sam2, load_frame, portable_points, sha, trunk)
import sys
sys.path.insert(0, str(STRIDE))
import run_tracker  # Same Perceiver batch reshape as the team's two-object tracker.


class JointHeads(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, features, h1, h2, xy, labels, previous, use_prior):
        m = self.m
        p = m.sam_prompt_encoder
        sparse, no_mask = p((xy * 1024, labels.int()), None, None)
        dense = torch.where(use_prior > 0, p._embed_masks(previous.clamp(-32, 32)), no_mask)
        masks, scores, tokens, obj = m.sam_mask_decoder.predict_masks(
            image_embeddings=features.permute(0,3,1,2), image_pe=p.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            repeat_image=False, high_res_features=[h1,h2])
        single, single_score = m.sam_mask_decoder._dynamic_multimask_via_stability(masks,scores)
        masks = torch.cat((single,masks[:,1:]),1)
        masks = torch.where(obj[...,None,None] > 0,masks,-1024.)
        ptr = torch.where(obj[...,None] > 0,m.obj_ptr_proj(tokens),m.no_obj_ptr)
        return masks, torch.cat((single_score,scores[:,1:]),1), ptr, obj


class JointMemory(MemoryEncoder):
    def forward(self, raw, low, is_click):
        high=F.interpolate(low,size=(1024,1024),mode='bilinear',align_corners=False)
        high=self.model._apply_non_overlapping_constraints(high)
        prob=torch.where(is_click>0,(high>0).float(),high.sigmoid())
        return self.features_and_positions(raw.permute(0,3,1,2).expand(2,-1,-1,-1),prob)[0]


@torch.no_grad()
def main():
    m=build_sam2('configs/edgetam.yaml',None,device='cpu').eval()
    m.load_state_dict(torch.load(WEIGHTS,weights_only=True,map_location='cpu')['model'],strict=True)
    frame=load_frame("0000.jpg")
    raw,h1,h2,pix=ImageEncoder(m)(frame)
    xy=torch.tensor([[[.70,.55],[.7,.6],[.7,.5],[.3,.45]]])
    labels=torch.tensor([[1.,1.,1.,0.]])
    zero=torch.zeros((1,1,256,256));flag=torch.zeros(1)
    p=m.sam_prompt_encoder
    p._embed_points=types.MethodType(portable_points,p)
    heads=JointHeads(m).eval()
    mem=JointMemory(m).eval()
    inputs=['features','high1','high2','coords','labels','previous','use_prior']
    path=OUT.parent/'stride-joint'
    path.mkdir(exist_ok=True)
    def export(name,module,args,ins,outs,dynamic=None):
        torch.onnx.export(module,args,str(path/(name+'.onnx')),opset_version=17,input_names=ins,output_names=outs,dynamic_axes=dynamic)
    args=(pix,h1,h2,xy,labels,zero,flag)
    export('joint_heads',heads,args,inputs,['masks','scores','pointers','object_logit'],
           {'coords':{1:'points'},'labels':{1:'points'}})
    low=heads(*args)[0][:,:2].transpose(0,1).contiguous()
    export('joint_memory',mem,(raw,low,flag),['raw','low','is_click'],['stored'])
    opt=ort.SessionOptions();opt.intra_op_num_threads=4
    def session(name):return ort.InferenceSession(str(path/(name+'.onnx')),opt,providers=['CPUExecutionProvider'])
    sess=session('joint_heads');other=session('joint_memory');checks={}
    for n,prior in [(1,0),(2,1),(4,0),(4,1)]:
        xy_n=xy[:,:n];lbl=labels[:,:n].clone()
        if n==2:lbl[0,1]=0
        flag=torch.tensor([float(prior)]); prev=low[:1]
        args=(pix,h1,h2,xy_n,lbl,prev,flag)
        y=sess.run(None,dict(zip(inputs,[v.numpy() for v in args])))
        ref=m._forward_sam_heads(pix.permute(0,3,1,2),{'point_coords':xy_n*1024,'point_labels':lbl.int()},
                                 mask_inputs=prev.clamp(-32,32) if prior else None,high_res_features=[h1,h2],multimask_output=n==1)
        k=1+int(np.argmax(y[1][0,1:])) if n==1 else 0
        rmse=float(np.sqrt(np.mean((ref[3].numpy()[0,0]-y[0][0,k])**2)))
        assert rmse<.01,rmse
        assert np.max(abs(ref[5].numpy()-y[2][:,k]))<.005
        checks[f'points_{n}_prior_{prior}']=rmse
    for is_click in [0.,1.]:
        flag=torch.tensor([is_click])
        val=other.run(None,dict(raw=raw.numpy(),low=low.numpy(),is_click=flag.numpy()))[0]
        assert np.max(abs(val-mem(raw,low,flag).numpy()))<.005
    manifest={'source_checkpoint_sha256':sha(WEIGHTS),'parity_rmse':checks,'assets':{p.name:sha(p) for p in path.glob('*.onnx')}}
    (path/'stride-joint.json').write_text(json.dumps(manifest,indent=2));print(manifest,flush=True)

if __name__=='__main__':
    main()
