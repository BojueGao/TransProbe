"""Matched two-view heads. D retains raw paired-response magnitude and mean."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from transprobe.common import config

class WindowHead(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.feature=nn.Linear(768,16,bias=False);self.response=nn.Linear(768,16,bias=False)
        self.spatial=nn.Conv2d(16,16,3,padding=1,groups=16,bias=False)
        self.readout=nn.Conv2d(16,1,1,bias=False);nn.init.zeros_(self.readout.weight)
        self.layer_logits=nn.Parameter(torch.zeros(4));self.view_logits=nn.Parameter(torch.zeros(2))

    @staticmethod
    def content(x):
        return x.float()*math.sqrt(768)

    @staticmethod
    def direction(x):
        x=x.float();x=x-x.mean(2,keepdim=True)
        return x/(x.square().mean(-1,keepdim=True)+1e-4).sqrt()

    def forward(self,facts,interventions,wrong=None):
        predictions=[];grid=config()['control_grid']
        for f,i in zip(facts,interventions):
            if self.arm=='A_static':left=right=self.content(f)
            elif self.arm=='B_intervened':left=right=self.content(i)
            elif self.arm=='C_concat':left,right=self.content(f),self.content(i)
            else:
                left=self.content(f);response=i.float()-f.float()
                if wrong=='zero':response=torch.zeros_like(response)
                elif wrong=='spatial':response=response.reshape(len(f),4,grid,grid,768).roll((13,23),(2,3)).flatten(2,3)
                elif wrong=='image':response=response.reshape(-1,4,4,grid*grid,768).roll(2,1).flatten(0,1)
                right=self.direction(response) if self.arm=='E_direction' else response*math.sqrt(768)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=f.is_cuda):
                a=self.feature(left);b=self.response(right)
                h=torch.tanh(a+b) if self.arm=='C_concat' else torch.tanh(a)*torch.tanh(b)
                x=h.permute(0,1,3,2).reshape(len(f)*4,16,grid,grid)
                out=self.readout(x+F.gelu(self.spatial(x))).float().reshape(len(f),4,1,grid,grid)
            predictions.append((out*self.layer_logits.softmax(0)[None,:,None,None,None]).sum(1))
        value=(torch.stack(predictions,1)*self.view_logits.softmax(0)[None,:,None,None,None]).sum(1)
        bound=config()['control_residual_bound']
        return bound*torch.tanh(value/bound)
