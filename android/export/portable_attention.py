"""Real-valued rotary embeddings for the mobile memory attention graph."""
import torch
from torch import nn
import torch.nn.functional as F


class PortableAttention(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.ma = model.memory_attention
        with torch.no_grad():
            backbone = model.forward_image(torch.zeros(1, 3, 1024, 1024))
            _, _, pos, _ = model._prepare_backbone_features(backbone)
        self.register_buffer('current_pos', pos[-1].transpose(0, 1).contiguous())
        for i, layer in enumerate(self.ma.layers):
            for name, attention in [('self', layer.self_attn), ('cross', layer.cross_attn_image)]:
                q = attention.compute_cis(end_x=64, end_y=64)
                self.register_buffer(f'{name}_q_cos_{i}', q.real.float())
                self.register_buffer(f'{name}_q_sin_{i}', q.imag.float())
            k = layer.cross_attn_image.freqs_cis_k
            self.register_buffer(f'cross_k_cos_{i}', k.real.float())
            self.register_buffer(f'cross_k_sin_{i}', k.imag.float())

    @staticmethod
    def rotate(x, cos, sin):
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even*cos-odd*sin, even*sin+odd*cos), dim=-1).flatten(-2)

    def attention(self, module, q, k, v, i, cross=False, spatial_frames=None):
        q, k, v = module.q_proj(q), module.k_proj(k), module.v_proj(v)
        q = module._separate_heads(q, module.num_heads)
        k = module._separate_heads(k, module.num_heads)
        v = module._separate_heads(v, module.num_heads)
        kind = 'cross' if cross else 'self'
        q = self.rotate(q, getattr(self, f'{kind}_q_cos_{i}'), getattr(self, f'{kind}_q_sin_{i}'))
        if cross:
            n = spatial_frames * 512
            spatial = k[:, :, :n].reshape(1, module.num_heads, spatial_frames, 512, -1)
            global_keys, local_keys = spatial[..., :256, :], spatial[..., 256:, :]
            local_keys = self.rotate(local_keys, getattr(self,f'cross_k_cos_{i}'),getattr(self,f'cross_k_sin_{i}'))
            spatial = torch.cat((global_keys, local_keys), dim=-2).flatten(2, 3)
            k = torch.cat((spatial, k[:, :, n:]), dim=-2)
        else:
            k = self.rotate(k, getattr(self,f'self_q_cos_{i}'),getattr(self,f'self_q_sin_{i}'))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return module.out_proj(module._recombine_heads(out))

    def forward(self, image_features, spatial_memory, spatial_positions, object_pointers):
        # Float NHWC matches the existing TFLite image encoder output.
        current = image_features.reshape(1,4096,256)
        memory = torch.cat((spatial_memory.reshape(1,-1,64),object_pointers.reshape(1,-1,64)),dim=1)
        positions = torch.cat((spatial_positions.reshape(1,-1,64),torch.zeros_like(object_pointers).reshape(1,-1,64)),dim=1)
        output = current + .1*self.current_pos
        for i, layer in enumerate(self.ma.layers):
            x = layer.norm1(output)
            q = x+self.current_pos if layer.pos_enc_at_attn else x
            output = output+self.attention(layer.self_attn,q,q,x,i)
            x = layer.norm2(output)
            q = x+self.current_pos if layer.pos_enc_at_cross_attn_queries else x
            k = memory+positions if layer.pos_enc_at_cross_attn_keys else memory
            output = output+self.attention(layer.cross_attn_image,q,k,memory,i,True,spatial_memory.shape[0])
            x = layer.norm3(output)
            output = output+layer.linear2(layer.activation(layer.linear1(x)))
        return self.ma.norm(output).reshape(1,64,64,256)
