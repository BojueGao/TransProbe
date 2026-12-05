import math
import torch
from torch import nn
from torch.nn import functional as F
from transprobe.tensor_ops import resize

class ControlHead(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.feature=nn.Linear(768,16,bias=False);self.response=nn.Linear(768,16,bias=False)
        self.spatial=nn.Conv2d(16,16,3,padding=1,groups=16,bias=False)
        self.readout=nn.Conv2d(16,1,1,bias=False);nn.init.zeros_(self.readout.weight)
    @staticmethod
    def normalize(x):
        x=x.float();x=x-x.mean(2,keepdim=True)
        return x/(x.square().mean(-1,keepdim=True)+1e-4).sqrt()
    def forward(self,f,intervened,wrong=None):
        if self.arm=='A_static':left=right=f
        elif self.arm=='B_intervened':left=right=intervened
        elif self.arm=='C_concat':left,right=f,intervened
        else:
            left=f;right=intervened.float()-f.float()
            if wrong=='image':right=right.reshape(-1,4,4,1369,768).roll(2,1).flatten(0,1)
            elif wrong=='spatial':right=right.reshape(-1,4,37,37,768).roll((11,17),(2,3)).flatten(2,3)
            elif wrong=='zero':right=torch.zeros_like(right)
        a=self.feature(self.normalize(left));b=self.response(self.normalize(right))
        h=torch.tanh(a+b) if self.arm=='C_concat' else torch.tanh(a)*torch.tanh(b)
        x=h.permute(0,1,3,2).reshape(len(f)*4,16,37,37)
        value=self.readout(x+F.gelu(self.spatial(x))).reshape(len(f),4,1,37,37).mean(1)
        delta=.75*torch.tanh(value/.75)
        return delta-delta.mean((2,3),keepdim=True)

def localization(base,static=None,delta=None,size=72):
    out=resize(base,size)
    if static is not None:out=out+resize(static,size)
    if delta is not None:out=out+resize(delta,size)
    return out
