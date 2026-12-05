"""Constrained semantic adaptation and affinity-only evidence propagation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from transprobe.models.blocks import VisualAdapter,norm
from transprobe.common import config
from transprobe.tensor_ops import resize,shift
from transprobe.models.control_head import ControlHead,localization

class StateAnchors(nn.Module):
    def __init__(self):
        super().__init__();self.offset=nn.Parameter(torch.zeros(2,768))
    def forward(self,text):
        delta=config()['text_residual_bound']*self.offset.tanh()/math.sqrt(768)
        return norm(text+delta.repeat(2,1)[None])

class BaseModel(nn.Module):
    def __init__(self):
        super().__init__();self.visual=VisualAdapter(hidden=config()['visual_hidden']);self.text=StateAnchors()
        self.layer_logits=nn.Parameter(torch.zeros(4));self.log_temperature=nn.Parameter(torch.tensor(math.log(20.)))
        self.pixel_bias=nn.Parameter(torch.zeros(()));self.image_log_scale=nn.Parameter(torch.zeros(()));self.image_bias=nn.Parameter(torch.zeros(()))
    def forward(self,features,text):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=features.is_cuda):f,delta=self.visual(features.float())
        t=self.text(text.float());fraction=config()['generic_state_fraction']
        direction=norm((1-fraction)*norm(t[:,1]-t[:,0])+fraction*norm(t[:,3]-t[:,2]))
        by_layer=torch.einsum('blnd,bd->bln',f.float(),direction)
        patch=self.log_temperature.exp().clamp(1,100)*(by_layer*self.layer_logits.softmax(0)[None,:,None]).sum(1)+self.pixel_bias
        # Image supervision calibrates its own head, never changes localization gradients.
        top=patch.detach().topk(math.ceil(.01*patch.shape[1]),dim=1).values.mean(1)
        image=self.image_log_scale.exp().clamp(.05,20)*top+self.image_bias
        return dict(base_patch=patch,image_logits=image)
    def optimizer(self,cfg):
        return torch.optim.AdamW([
            dict(params=self.visual.parameters(),lr=cfg['base_lrs']['visual']),
            dict(params=self.text.parameters(),lr=cfg['base_lrs']['text']),
            dict(params=[p for n,p in self.named_parameters() if not n.startswith(('visual.','text.'))],lr=cfg['base_lrs']['other'])],weight_decay=cfg['base_weight_decay'])

class StaticModel(nn.Module):
    """Positive neighbor transport; cannot invent scores from raw feature content."""
    offsets=[(0,0)]+[(d*y,d*x) for d in [1,2] for y in [-1,0,1] for x in [-1,0,1] if (y,x)!=(0,0)]
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3100);self.register_buffer('projection',torch.linalg.qr(torch.randn(768,32),mode='reduced').Q)
        self.layer_logits=nn.Parameter(torch.zeros(4));self.log_precision=nn.Parameter(torch.tensor(math.log(10.)))
        self.spatial_raw=nn.Parameter(torch.tensor(0.));self.mix_raw=nn.Parameter(torch.full((2,),-2.))
    @torch.no_grad()
    def geometry(self,f):
        z=norm(f.float()@self.projection).permute(0,1,3,2).reshape(-1,32,37,37)
        z=F.normalize(resize(z,74),dim=1).reshape(len(f),4,32,74,74)
        return torch.stack([(1-(z*shift(z,dy,dx)).sum(2)).clamp(0,2) for dy,dx in self.offsets],2)
    def forward(self,f,text,base_patch):
        distances=self.geometry(f)
        distance=(distances*self.layer_logits.softmax(0)[None,:,None,None,None]).sum(1)
        lengths=distance.new_tensor([abs(y)+abs(x) for y,x in self.offsets])[None,:,None,None]
        valid=torch.cat([shift(torch.ones_like(distance[:,:1]),y,x) for y,x in self.offsets],1)>0
        log_affinity=-self.log_precision.exp().clamp(.1,100)*distance-F.softplus(self.spatial_raw)*lengths
        weights=log_affinity.masked_fill(~valid,float('-inf')).softmax(1)
        original=resize(base_patch,74);p=original
        for mix in self.mix_raw:
            neighbors=torch.cat([shift(p,y,x) for y,x in self.offsets],1)
            transport=(neighbors*weights).sum(1,keepdim=True)
            alpha=.5*mix.sigmoid();p=(1-alpha)*p+alpha*transport
        # Reconstruct the transported map before the final resize. Adding a
        # resized74 residual to a separately resized37 anchor can overshoot.
        return resize(p,518)-resize(base_patch,518)
