"""Frozen AA-CLIP backbone, using original CLIP attention and QuickGELU."""
from pathlib import Path
import sys
import types
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parent/'vendor/aa_clip'
sys.path.insert(0, str(BASE))
from model.clip import create_model, _MODEL_CONFIGS
from model.tokenizer import tokenize


def no_weights(self, *args, **kwargs):
    kwargs['need_weights'] = False
    return nn.MultiheadAttention.forward(self, *args, **kwargs)


class FrozenCLIP(nn.Module):
    def __init__(self, device='cuda', size=518):
        super().__init__()
        # AA-CLIP's factory otherwise reconstructs the OpenAI weights with GELU.
        _MODEL_CONFIGS['ViT-L-14-336']['quick_gelu'] = True
        self.clip = create_model('ViT-L-14-336', img_size=size,
                                 pretrained='openai', precision='fp32', device='cpu')
        for module in self.clip.modules():
            if isinstance(module, nn.MultiheadAttention):
                module.forward = types.MethodType(no_weights, module)
        self.clip.requires_grad_(False).eval().to(device)
        self.eval()

    @torch.no_grad()
    def forward(self, images):
        self.last_global, tokens = self.clip.encode_image(images, [6,12,18,24])
        return torch.stack([F.normalize(self.clip.visual.ln_post(x[:,1:]) @ self.clip.visual.proj,
                                        dim=-1) for x in tokens], dim=1)

    @torch.no_grad()
    def endpoints(self, categories):
        result={}
        for category in categories:
            name=category.replace('_',' ')
            prompts=[f'A photo of a normal {name}', f'A photo of an abnormal {name}']
            token=tokenize(prompts).to(next(self.clip.parameters()).device)
            result[category]=F.normalize(self.clip.encode_text(token),dim=-1).cpu()
        return result
