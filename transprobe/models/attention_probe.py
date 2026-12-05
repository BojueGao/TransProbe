"""One-block attention intervention, using the frozen original CLIP parameters.

At blocks 6/12/18/24 replace QK attention by VV, then apply that block's
original residual and MLP. The factual stream is never modified; interventions
do not accumulate across blocks. This differs from cumulative DPAM surgery.
"""
from transprobe.common import ROOT
from transprobe.models.backbone import FrozenCLIP
import torch
from torch import nn
from torch.nn import functional as F
LAYERS=(6,12,18,24)

class AttentionProbe(nn.Module):
    def __init__(self,micro_batch=16,size=518):
        super().__init__();self.backbone=FrozenCLIP(size=size);self.values={};self.null=False;self.micro_batch=micro_batch
        for layer in LAYERS:
            block=self.backbone.clip.visual.transformer.resblocks[layer-1]
            block.register_forward_hook(self.hook(layer))
        self.requires_grad_(False).eval()
    def hook(self,layer):
        def capture(block,inputs,outputs):
            native=outputs[0]
            if self.null:altered=native
            else:
                x=inputs[0];z=block.ln_1(x);n,b,d=z.shape;h=block.attn.num_heads
                weight=block.attn.in_proj_weight[2*d:];bias=block.attn.in_proj_bias[2*d:]
                v=F.linear(z,weight,bias).permute(1,0,2).reshape(b,n,h,d//h).transpose(1,2)
                context=F.scaled_dot_product_attention(v,v,v,dropout_p=0.)
                context=context.transpose(1,2).reshape(b,n,d).permute(1,0,2)
                y=x+block.ls_1(block.attn.out_proj(context))
                altered=y+block.ls_2(block.mlp(block.ln_2(y)))
            visual=self.backbone.clip.visual
            self.values[layer]=F.normalize(visual.ln_post(altered.permute(1,0,2)[:,1:])@visual.proj,dim=-1)
        return capture
    @torch.no_grad()
    def forward(self,images,null=False,include_global=False):
        count=len(images);assert 1<=count<=self.micro_batch
        if count<self.micro_batch:images=torch.cat([images,images[-1:].expand(self.micro_batch-count,-1,-1,-1)],0)
        self.null=null;self.values={};native=self.backbone(images)
        altered=torch.stack([self.values[k] for k in LAYERS],1)
        self.null=False
        result=dict(native=native[:count],intervened=altered[:count])
        if include_global:result['global']=F.normalize(self.backbone.last_global[:count],dim=-1)
        return result
