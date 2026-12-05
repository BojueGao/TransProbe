"""Identical RGB presentations for all encoders; source-only training."""
from collections import Counter
import os
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from transprobe.data.aa_preprocessing import AAClipPreprocessing, MEAN, STD, presentation_seed
from transprobe.common import ROOT, read_json

_cache_path=Path.home()/'.cache/transprobe_v29_source/complete.json'
_cache=read_json(_cache_path) if _cache_path.is_file() else None
_target_cache_path=Path.home()/'.cache/transprobe_v29_targets/complete.json'
_target_paths=None

def image_file_path(path):
    global _target_paths
    path=Path(path)
    if _cache and os.environ.get('TRANSPROBE_DISABLE_SOURCE_CACHE')!='1':
        try:relative=path.relative_to(_cache['original_root'])
        except ValueError:pass
        else:return Path(_cache['cached_root'])/relative
    if os.environ.get('TRANSPROBE_DISABLE_TARGET_CACHE')!='1':
        if _target_paths is None and _target_cache_path.is_file():
            _target_paths={r['original']:r['cached'] for r in read_json(_target_cache_path)['files']}
        if _target_paths and str(path) in _target_paths:return Path(_target_paths[str(path)])
    return path

def rows_for(name, training=False):
    m=read_json(ROOT/f'manifests/{name}.json')
    if training:
        assert name=='VisA'
        return m['all']
    lookup={r['id']:r for r in m['all']}
    return [lookup[i] for i in m['test']]

def read_pil(path,mode='RGB'):
    path=image_file_path(path)
    try:
        with Image.open(path) as opened:return opened.convert(mode)
    except (UnidentifiedImageError,OSError):
        if Path(path).suffix.lower() not in {'.tif','.tiff'}:raise
        # Same TIFF fallback as v28/cache_tokens.py; OpenCV can lose color planes.
        import tifffile
        return Image.fromarray(tifffile.imread(path)).convert(mode)

def open_mask(row,image):
    if row.get('mask_path'):
        a=np.asarray(read_pil(Path(row['root'])/row['mask_path'],'L'))
        # Some masks are JPEG: obey the frozen manifest's threshold.
        a=(a>row.get('mask_threshold',0)).astype(np.uint8)*255
        return Image.fromarray(a)
    return Image.new('L',image.size,0)

class Images(Dataset):
    def __init__(self,rows,size=560,training=False,epoch=0):
        self.rows=rows;self.size=size;self.training=training;self.epoch=epoch
        self.augment=AAClipPreprocessing(training=True,size=size)
        counts=Counter((r['class_name'],r['label']) for r in rows)
        self.weights={k:len(rows)/(len(counts)*n) for k,n in counts.items()}
        self.mean=torch.tensor(MEAN)[:,None,None];self.std=torch.tensor(STD)[:,None,None]
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        image=read_pil(Path(row['root'])/row['image_path'])
        mask=open_mask(row,image)
        if self.training:
            x,y=self.augment(image,mask,seed=presentation_seed(0,self.epoch,row['id'],index))
            # AA-CLIP geometry uses normalized-zero padding. Undo only normalization,
            # so all three encoders receive identical RGB views and padding colors.
            x=(x*self.std+self.mean).clamp(0,1)
        else:
            x=TF.to_tensor(TF.resize(image,[self.size,self.size],InterpolationMode.BICUBIC))
            y=TF.pil_to_tensor(TF.resize(mask,[518,518],InterpolationMode.NEAREST)).float()/255
        return {'image':x.contiguous(),'mask':y.contiguous(),
                'label':float(row['label']),'weight':self.weights[(row['class_name'],row['label'])],
                'id':row['id'],'class_name':row['class_name']}
