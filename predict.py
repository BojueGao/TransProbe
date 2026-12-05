import argparse,json
from pathlib import Path
import numpy as np
import torch
from transprobe.models.predictor import Predictor
from transprobe.common import ROOT,NAMES,DETECTORS,config,sha,atomic_json
from transprobe.data.image_io import read_pil
from transprobe.data.aa_preprocessing import AAClipPreprocessing

def predict(images,category,arm,detector='global_local'):
    reader=Predictor([category]);transform=AAClipPreprocessing(training=False)
    x=torch.stack([transform(read_pil(path))[0] for path in images])
    scores,maps=reader(x,[category]*len(x),[arm])
    return scores[detector].cpu().numpy(),maps[arm][:,0].cpu().numpy()

def main():
    p=argparse.ArgumentParser();p.add_argument('--images',nargs='+',required=True);p.add_argument('--category',required=True)
    p.add_argument('--arm',choices=NAMES,default='D_response');p.add_argument('--detector',choices=DETECTORS,default='global_local');p.add_argument('--output',required=True);a=p.parse_args()
    scores,maps=predict(a.images,a.category,a.arm,a.detector);output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'prediction.npz',image_logits=scores,pixel_logits=maps)
    record=dict(images=a.images,category=a.category,arm=a.arm,detector=a.detector,image_logits=scores.tolist(),shape=list(maps.shape),target_labels_or_masks_used=False,threshold=None,checkpoint_sha256={s:sha(ROOT/f'runs/{s}/final.pt') for s in config()['stages']})
    atomic_json(output/'metadata.json',record);print(json.dumps(record),flush=True)

if __name__=='__main__':main()
