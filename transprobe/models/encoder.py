import torch
from transprobe.models.attention_probe import AttentionProbe
from transprobe.common import config

class Encoder:
    def __init__(self,categories):
        self.micro=config()['clip_micro_batch'];self.probe=AttentionProbe(self.micro).cuda().eval();self.clip=self.probe.backbone
        raw=self.clip.endpoints(sorted(set(categories)|{'object'}))
        self.text={c:torch.cat([raw[c],raw['object']],0) for c in categories};self.probe.disabled=False
    @torch.no_grad()
    def __call__(self,images,categories,intervene=True,return_global=False):
        f=[];i=[];g=[]
        for start in range(0,len(images),self.micro):
            value=self.probe(images[start:start+self.micro].cuda(non_blocking=True),null=not intervene,include_global=return_global)
            f.append(value['native'].half())
            if intervene:i.append(value['intervened'].half())
            if return_global:g.append(value['global'].half())
        result=(torch.cat(f),torch.cat(i) if i else None,torch.stack([self.text[c] for c in categories]).cuda())
        return (*result,torch.cat(g)) if return_global else result

@torch.no_grad()
def read_base(base,f,text,micro=16):
    rows=[base(f[k:k+micro].float(),text[k:k+micro]) for k in range(0,len(f),micro)]
    return {name:torch.cat([r[name] for r in rows]) for name in rows[0]}

@torch.no_grad()
def read_static(static,f,text,patch,micro=16):
    return torch.cat([static(f[k:k+micro],text[k:k+micro],patch[k:k+micro]) for k in range(0,len(f),micro)])
