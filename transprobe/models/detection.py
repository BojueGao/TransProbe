"""Independent global/local semantic detection; never reads localization weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from transprobe.models.blocks import VisualAdapter,norm
from transprobe.common import config
from transprobe.training.losses import balanced_mean
from transprobe.tensor_ops import resize

class GlobalAdapter(nn.Module):
    def __init__(self):
        super().__init__();h=config()['detection_hidden']
        self.down=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,h),nn.GELU())
        self.up=nn.Linear(h,768);nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,g):
        delta=config()['detection_residual_bound']*self.up(self.down(g)).tanh()/math.sqrt(768)
        return g+(norm(g+delta)-norm(g))

class DetectionModel(nn.Module):
    def __init__(self):
        super().__init__();self.global_visual=GlobalAdapter();self.local_visual=VisualAdapter(hidden=config()['detection_hidden'])
        self.state_offset=nn.Parameter(torch.zeros(2,768))
        self.layer_logits=nn.Parameter(torch.zeros(4));self.pool_logits=nn.Parameter(torch.zeros(3))
        self.log_temperature=nn.Parameter(torch.full((2,),math.log(config()['detection_temperature_initial'])))
        self.bias=nn.Parameter(torch.zeros(2));self.mix_raw=nn.Parameter(torch.zeros(()))
    def forward(self,g,f,text):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=f.is_cuda):
            global_features=self.global_visual(g.float());local_features,_=self.local_visual(f.float())
        anchors=norm(text[:,2:4].float()+config()['detection_residual_bound']*self.state_offset.tanh()[None]/math.sqrt(768))
        direction=anchors[:,1]-anchors[:,0]
        temperature=self.log_temperature.exp().clamp(*config()['detection_temperature_bounds'])
        global_logits=temperature[0]*torch.einsum('bd,bd->b',global_features.float(),direction)+self.bias[0]
        by_layer=torch.einsum('blnd,bd->bln',local_features.float(),direction)
        patch=temperature[1]*(by_layer*self.layer_logits.softmax(0)[None,:,None]).sum(1)+self.bias[1]
        size=math.isqrt(patch.shape[1]);grid=patch.reshape(-1,1,size,size)
        pools=[];count=math.ceil(config()['detection_local_top_fraction']*patch.shape[1])
        for kernel in config()['detection_local_pool_kernels']:
            value=grid if kernel==1 else F.avg_pool2d(grid,kernel,1,kernel//2,count_include_pad=False)
            pools.append(value.flatten(1).topk(count,dim=1).values.mean(1))
        local_logits=(torch.stack(pools,1)*self.pool_logits.softmax(0)[None]).sum(1)
        low,high=config()['detection_global_weight_bounds'];weight=low+(high-low)*self.mix_raw.sigmoid()
        return dict(global_logits=global_logits,local_logits=local_logits,image_logits=weight*global_logits+(1-weight)*local_logits,patch_logits=patch)
    def optimizer(self,cfg):
        groups=[dict(params=list(self.global_visual.parameters())+list(self.local_visual.parameters()),lr=cfg['detection_lrs']['visual']),
                dict(params=[self.state_offset],lr=cfg['detection_lrs']['text']),
                dict(params=[p for n,p in self.named_parameters() if n!='state_offset' and not n.startswith(('global_visual.','local_visual.'))],lr=cfg['detection_lrs']['other'])]
        return torch.optim.AdamW(groups,weight_decay=cfg['detection_weight_decay'])

@torch.no_grad()
def styled_global(g,plan):
    strength=plan['strength'].flatten(1)[:,0,None]
    return norm((1-strength)*g.float()+strength*g[plan['donors']].float()).half()

def supervised(out,batch):
    image=torch.stack([F.binary_cross_entropy_with_logits(out[k],batch['label']) for k in ['image_logits','global_logits','local_logits']]).mean()
    target=batch['mask'].float();logits=resize(out['patch_logits'],target.shape[-1]);axes=(1,2,3)
    bce=balanced_mean(F.binary_cross_entropy_with_logits(logits,target,reduction='none'),target)
    p=logits.sigmoid();positive=target.sum(axes)
    dice=((1-(2*(p*target).sum(axes)+1)/(p.sum(axes)+positive+1))*(positive>0)).mean()*2
    return image+config()['detection_patch_weight']*(bce+dice),dict(image_bce=image,patch_bce=bce,patch_dice=dice)

def detection_loss(clean,batch,augmented):
    left,terms=supervised(clean,batch);right,_=supervised(augmented,batch)
    stable=torch.stack([(clean[k].detach().sigmoid()-augmented[k].sigmoid()).square().mean() for k in ['image_logits','global_logits','local_logits']]).mean()
    return .5*(left+right)+config()['detection_consistency_weight']*stable,dict(**terms,style_consistency=stable)

@torch.no_grad()
def read_detection(model,g,f,text,micro=16):
    values=[model(g[s:s+micro],f[s:s+micro],text[s:s+micro]) for s in range(0,len(f),micro)]
    return {name:torch.cat([r[name] for r in values]) for name in values[0]}
