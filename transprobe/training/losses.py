import torch
from torch.nn import functional as F
from transprobe.tensor_ops import resize
from transprobe.common import config

def balanced_mean(value,target):
    axes=(1,2,3);pos=target.sum(axes);neg=(1-target).sum(axes)
    positive=(value*target).sum(axes)/pos.clamp_min(1)
    negative=(value*(1-target)).sum(axes)/neg.clamp_min(1)
    return ((positive*(pos>0)+negative*(neg>0))/((pos>0).float()+(neg>0).float())).mean()

def region_loss(logits,batch):
    score=resize(logits,72).flatten(1);losses=[]
    for start in range(0,len(score),4):
        s=score[start:start+4];occ=batch['fine_occupancy'][start:start+4];neg=occ<=0
        valid=batch['fine_region_valid'][start:start+4];weights=batch['fine_region_weights'][start:start+4]
        if not neg.any() or not valid.any():losses.append(s.sum()*0);continue
        scale=(torch.quantile(s[neg].detach(),.9)-torch.quantile(s[neg].detach(),.1)).clamp_min(.5)
        s=s/scale
        threshold=torch.quantile(s[neg],s.new_tensor([.99,.97,.95,.9,.8,.7]))
        recall=torch.sigmoid((s[None]-threshold[:,None,None])/.15)
        coverage=torch.einsum('tbn,brn->tbr',recall,weights).mean(0)
        losses.append((1-coverage)[valid].mean())
    return torch.stack(losses).mean()

def segmentation(logits,batch):
    target=batch['mask'].float();logits=resize(logits,target.shape[-1]);axes=(1,2,3)
    ce=F.binary_cross_entropy_with_logits(logits,target,reduction='none');bce=balanced_mean(ce,target)
    p=logits.sigmoid();positive=target.sum(axes)
    dice=((1-(2*(p*target).sum(axes)+1)/(p.sum(axes)+positive+1))*(positive>0)).mean()*2
    region=region_loss(logits,batch)
    return bce+dice+config()['region_loss_weight']*region,dict(pixel_bce=bce,dice=dice,region=region)

def consistency(clean,augmented,batch):
    target=batch['mask'].float();size=target.shape[-1]
    difference=(resize(clean.detach(),size).sigmoid()-resize(augmented,size).sigmoid()).square()
    return balanced_mean(difference,target)

def base_loss(clean,batch,augmented=None):
    loss,terms=segmentation(clean['base_patch'],batch)
    image=F.binary_cross_entropy_with_logits(clean['image_logits'],batch['label'])
    terms['image_bce']=image;loss=loss+image
    if augmented is not None:
        other,other_terms=segmentation(augmented['base_patch'],batch)
        other=other+F.binary_cross_entropy_with_logits(augmented['image_logits'],batch['label'])
        stable=consistency(clean['base_patch'],augmented['base_patch'],batch)
        loss=.5*(loss+other)+config()['style_consistency_weight']*stable
        terms.update(style_segmentation=other,style_consistency=stable)
    return loss,terms

def refinement_loss(clean,augmented,batch):
    left,terms=segmentation(clean,batch);right,_=segmentation(augmented,batch)
    stable=consistency(clean,augmented,batch)
    return .5*(left+right)+config()['style_consistency_weight']*stable,dict(**terms,style_consistency=stable)
