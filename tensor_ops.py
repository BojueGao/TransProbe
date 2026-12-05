import math
from torch.nn import functional as F

def resize(x,size):
    if x.ndim==2:x=x.reshape(len(x),1,math.isqrt(x.shape[1]),-1)
    return F.interpolate(x,size=(size,size),mode='bilinear',align_corners=False)

def shift(x,dy,dx):
    h,w=x.shape[-2:]
    return F.pad(x,(max(dx,0),max(-dx,0),max(dy,0),max(-dy,0)))[...,max(-dy,0):max(-dy,0)+h,max(-dx,0):max(-dx,0)+w]
