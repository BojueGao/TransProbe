"""Exact, checkpoint-free building blocks extracted from the v28 lineage.
Constructors here never load task-trained weights.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

def norm(x): return F.normalize(x,dim=-1,eps=1e-6)

class VisualAdapter(nn.Module):
    """Bounded output-feature residual; exact identity at zero initialization."""
    def __init__(self,hidden=64):
        super().__init__()
        self.down=nn.ModuleList([nn.Sequential(nn.LayerNorm(768),nn.Linear(768,hidden),nn.GELU()) for _ in range(4)])
        self.context=nn.Sequential(nn.Linear(4*hidden,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU())
        self.up=nn.ModuleList([nn.Linear(hidden,768) for _ in range(4)])
        for layer in self.up:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    def forward(self,features):
        h=torch.stack([m(features[:,i]) for i,m in enumerate(self.down)],1)
        b,l,n,d=h.shape;g=math.isqrt(n);assert g*g==n
        spatial=h.reshape(b*l,n,d).transpose(1,2).reshape(b*l,d,g,g)
        local=[F.avg_pool2d(spatial,k,1,k//2,count_include_pad=False).flatten(2).transpose(1,2).reshape_as(h) for k in [3,7]]
        c=h+self.context(torch.cat([h,h-local[0],h-local[1],h-h.mean(1,keepdim=True)],-1))
        delta=.25*torch.tanh(torch.stack([m(c[:,i]) for i,m in enumerate(self.up)],1))/math.sqrt(768)
        # Unit-sphere displacement plus the original numerical normalization residual.
        # Algebraically identity when delta=0; retains the inherited FP32 input values.
        adapted=features+(norm(features+delta)-norm(features))
        return adapted,delta

class TextAdapter(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,64),nn.GELU());self.up=nn.Linear(64,768)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,text):
        delta=.1*self.up(self.down(text))/math.sqrt(768)
        return norm(text+delta),delta

class Evidence(nn.Module):
    def __init__(self):
        super().__init__();self.neural_amp=True
        self.activation=nn.Sequential(nn.Linear(3072,256),nn.GELU(),nn.Linear(256,1))
        self.correction=nn.Sequential(nn.Linear(3072,256),nn.GELU(),nn.Linear(256,768))
        self.condition=nn.Linear(1536,1,bias=False)
        self.cue_logits=nn.Parameter(torch.zeros(3));self.log_scale=nn.Parameter(torch.tensor(math.log(8.)));self.bias=nn.Parameter(torch.tensor(-2.))
        nn.init.zeros_(self.activation[-1].weight);nn.init.zeros_(self.activation[-1].bias);nn.init.zeros_(self.condition.weight)
    def forward(self,p,text,bank,mode,temperature):
        direction=norm(text[:,1]-text[:,0])
        if mode=='hybrid':
            u=bank[None].expand(len(p),-1,-1);d=direction[:,None].expand_as(u)
            probes=norm(u+.3*torch.sigmoid(self.condition(torch.cat([u,d],-1)))*d)
        else:probes=direction[:,None]
        left=p[:,:,None].expand(-1,-1,probes.shape[1],-1);right=probes[:,None].expand_as(left)
        h=torch.cat([left,right,left*right,(left-right).abs()],-1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.neural_amp and p.is_cuda):
            activation=self.activation(h).squeeze(-1).float();raw=self.correction(h).float()
        if mode=='direct':
            adjusted=norm(p+.1*torch.tanh(raw[:,:,0])/math.sqrt(768))
            score=temperature*torch.einsum('bnd,bd->bn',adjusted,text[:,1]-text[:,0])+activation[:,:,0]
            return score,activation.sigmoid(),torch.ones_like(activation)
        gate=activation.sigmoid();response=norm(right+.5*norm(raw));step=.1*gate
        cosine=(left*response).sum(-1)
        length=torch.sqrt((1+2*step*cosine+step.square()).clamp_min(1e-8))
        length_minus_one=(2*step*cosine+step.square())/(length+1)
        alignment=(response*right).sum(-1)
        response_text=(response*direction[:,None,None]).sum(-1);patch_text=(p*direction[:,None]).sum(-1)[...,None]
        gain=(step*response_text-length_minus_one*patch_text)/(.2*length)
        w=self.cue_logits.softmax(0);per_probe=w[0]*gate+w[1]*gate*alignment+w[2]*gain
        score=(per_probe/.1).softmax(-1)*per_probe
        allocation=((left.detach()*right.detach()).sum(-1)/.1).softmax(-1)
        return self.log_scale.exp().clamp(1.,40.)*score.sum(-1)+self.bias,gate,allocation

def block(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.GroupNorm(8,cout,affine=False),nn.GELU())

class SharedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=block(80,48)
        self.near=nn.Conv2d(48,48,3,padding=1,groups=48,bias=False)
        self.far=nn.Conv2d(48,48,3,padding=2,dilation=2,groups=48,bias=False)
        self.mix=block(96,32)
        self.up=nn.Conv2d(32,128,1,bias=False)
        self.refine=nn.Sequential(nn.PixelShuffle(2),nn.GELU(),nn.Conv2d(32,32,3,padding=1,groups=32,bias=False),nn.GELU(),nn.Conv2d(32,1,1,bias=False))
        with torch.no_grad():
            initial=torch.empty(32,32,1,1);nn.init.kaiming_uniform_(initial,a=math.sqrt(5));self.up.weight.copy_(initial.repeat_interleave(4,0))
        nn.init.zeros_(self.refine[-1].weight)
    def forward(self,r):
        x=self.input(r);x=self.mix(torch.cat([self.near(x),self.far(x)],1))
        return self.refine(self.up(x))

def pack_response(r):
    # Remove spatially constant descriptor statistics, including global magnitude
    # mean/std, before learning. Both interventions share the same 80-channel head.
    r=r-r.mean((2,3),keepdim=True)
    return torch.stack([torch.cat([r[:,:64],r[:,128:144]],1),torch.cat([r[:,64:128],r[:,144:160]],1)],1)

def reverse_direction(packed):
    s=torch.ones(80,device=packed.device,dtype=packed.dtype)
    s[:32]=-1;s[67:70]=-1
    return packed*s[None,None,:,None,None]

