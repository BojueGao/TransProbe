"""Aligned full-image and overlapping local-window frozen CLIP evidence."""
import math
import torch
from torch.nn import functional as F
from transprobe.common import config,rng_state,restore_rng
from transprobe.models.attention_probe import AttentionProbe
from transprobe.data.augmentation import styled
from transprobe.tensor_ops import resize

def spatial(features,size):
    b,l,n,d=features.shape;g=math.isqrt(n)
    return resize(features.float().permute(0,1,3,2).reshape(b*l,d,g,g),size).reshape(b,l,d,size,size)

def tokens(canvas):
    return F.normalize(canvas.float(),dim=2).flatten(3).transpose(2,3).contiguous().half()

def crop_weight(size,device):
    axis=torch.sin(torch.pi*(torch.arange(size,device=device,dtype=torch.float32)+.5)/size).square()
    return (axis[:,None]*axis[None]).clamp_min(config()['window_blend_floor'])[None,None]

class WindowFeatures:
    def __init__(self):
        cfg=config();before=rng_state()
        self.reader=AttentionProbe(cfg['clip_micro_batch'],size=cfg['window_input_size']).cuda().eval()
        restore_rng(before)

    @torch.no_grad()
    def __call__(self,images,f,i,text,base,plan=None,start=0,stop=None):
        cfg=config();b=len(f);g=cfg['control_grid'];side=cfg['window_canvas_crop_size'];crop=cfg['window_crop_size']
        weight=crop_weight(side,f.device);den=f.new_zeros((1,1,g,g),dtype=torch.float32)
        fields={k:torch.zeros(b,4,768,g,g,device=f.device) for k in (['f','i','sf','si'] if plan is not None else ['f','i'])}
        maps={k:torch.zeros(b,1,g,g,device=f.device) for k in (['clean','style'] if plan is not None else ['clean'])}
        for row,(y,gy) in enumerate(zip(cfg['window_offsets'],cfg['window_canvas_offsets'])):
            for col,(x,gx) in enumerate(zip(cfg['window_offsets'],cfg['window_canvas_offsets'])):
                window=F.interpolate(images[:,:,y:y+crop,x:x+crop].float(),size=(cfg['window_input_size'],)*2,mode='bicubic',align_corners=False,antialias=True)
                got=self.reader(window.to(f.device,non_blocking=True));cf=got['native'].half();ci=got['intervened'].half()
                assert cf.shape==(b,4,cfg['window_feature_grid']**2,768)
                source={'f':cf,'i':ci};patches={'clean':base(cf.float(),text)['base_patch']}
                if plan is not None:
                    source.update(sf=styled(cf,plan,start,stop),si=styled(ci,plan,start,stop))
                    patches['style']=base(source['sf'].float(),text)['base_patch']
                for key,value in source.items():fields[key][...,gy:gy+side,gx:gx+side].add_(spatial(value,side)*weight[:,None])
                for key,value in patches.items():maps[key][...,gy:gy+side,gx:gx+side].add_(resize(value,side)*weight)
                den[...,gy:gy+side,gx:gx+side].add_(weight)
                del got,cf,ci,source,patches
        assert torch.all(den>0)
        full={'f':f,'i':i}
        if plan is not None:full.update(sf=styled(f,plan,start,stop),si=styled(i,plan,start,stop))
        result={key:(tokens(spatial(full[key],g)),tokens(fields.pop(key)/den[:,None])) for key in list(fields)}
        result.update(window_patch=maps['clean']/den,coverage_min=float(den.min()))
        if plan is not None:result['style_window_patch']=maps['style']/den
        return result

def shared_anchor(global_static,window_patch):
    alpha=config()['window_anchor_fraction']
    return (1-alpha)*global_static+alpha*resize(window_patch,518)
