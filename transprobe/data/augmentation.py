"""Source-only weak feature-statistic augmentation; target inference has none."""
import torch
from torch.nn import functional as F
from transprobe.common import config

@torch.no_grad()
def style_plan(features,categories,labels):
    x=features.float();mean=x.mean(2,keepdim=True);std=x.var(2,keepdim=True,unbiased=False).add(1e-5).sqrt()
    donors=[]
    for index,(c,y) in enumerate(zip(categories,labels)):
        candidates=[j for j,(cc,yy) in enumerate(zip(categories,labels)) if cc!=c and yy==y]
        donors.append(candidates[int(torch.randint(len(candidates),(1,)))] if candidates else index)
    donors=torch.tensor(donors,device=x.device)
    cfg=config();beta=torch.distributions.Beta(cfg['style_beta'],cfg['style_beta'])
    strength=cfg['style_max_strength']*beta.sample((len(x),1,1,1)).to(x.device)
    strength=strength*(torch.rand((len(x),1,1,1),device=x.device)<cfg['style_probability'])
    scale=((1-strength)*std+strength*std[donors])/std
    offset=(1-strength)*mean+strength*mean[donors]-scale*mean
    return dict(scale=scale,offset=offset,donors=donors,strength=strength)

@torch.no_grad()
def styled(features,plan,start=0,stop=None):
    return F.normalize(features.float()*plan['scale'][start:stop]+plan['offset'][start:stop],dim=-1).half()
