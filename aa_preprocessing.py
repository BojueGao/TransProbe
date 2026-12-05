"""AA-CLIP visual-stage preprocessing, including joint image/mask geometry.

Reference: Mwxinnn/AA-CLIP, dataset/__init__.py, BaseDataset(text=False).
Tensor rotation/translation deliberately use NEAREST and fill=0, as upstream.
"""
import hashlib
import math
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def presentation_seed(seed, epoch, ident, presentation):
    value = f'{seed}:{epoch}:{ident}:{presentation}'.encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'little') % (2**63 - 1)


class AAClipPreprocessing:
    def __init__(self, training=True, size=518):
        self.training = training
        self.size = size
        color = [T.RandomApply([T.ColorJitter(**{key: 0.5})], p=0.7)
                 for key in ('brightness', 'contrast', 'saturation')] if training else []
        self.image = T.Compose(color + [
            T.Resize((size, size), InterpolationMode.BICUBIC), T.ToTensor(),
            T.Normalize(MEAN, STD)])
        self.mask = T.Compose([T.Resize((size, size), InterpolationMode.NEAREST), T.ToTensor()])
        self.geometry = T.Compose([
            T.RandomApply([T.RandomRotation(math.degrees(math.pi / 6),
                interpolation=InterpolationMode.NEAREST, fill=0)], p=0.5),
            T.RandomApply([T.RandomAffine(0, translate=(0.15, 0.15),
                interpolation=InterpolationMode.NEAREST, fill=0)], p=0.5),
            T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5)])

    def __call__(self, image, mask=None, seed=None):
        def apply():
            x = self.image(image.convert('RGB'))
            y = ((self.mask(mask.convert('L')) != 0).float() if mask is not None
                 else torch.zeros(1, self.size, self.size))
            if self.training:
                paired = self.geometry(torch.cat([x, y], dim=0))
                x, y = paired[:3], paired[3:]
            return x.contiguous(), y.contiguous()
        if seed is None:
            return apply()
        # CPU-only RNG scope: do not perturb CUDA/model RNG from loader workers.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return apply()
