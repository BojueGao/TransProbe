"""Post-target source-only negative controls for the final paired head."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import numpy as np
import torch
from torch.utils.data import DataLoader
from transprobe.common import read_json,atomic_json
from transprobe.data.image_io import Images,rows_for
from transprobe.data.aa_preprocessing import MEAN,STD
from transprobe.models.predictor import Predictor
from transprobe.metrics.fast_metrics import category_metrics

assert read_json(root/'audit/completion_verification.json')['complete']
source=read_json(root/'results/source_diagnostic/diagnostic.json');chosen=source['ids'][:32]
lookup={r['id']:r for r in rows_for('VisA',True)};rows=[lookup[k] for k in chosen]
batch=next(iter(DataLoader(Images(rows,size=518),batch_size=32)))
reader=Predictor(sorted(set(batch['class_name'])))
images=(batch['image']-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
reference=None;results={}
for mode in ['correct','zero','spatial','image']:
    scores,maps=reader(images,batch['class_name'],['window_anchor','D_response'],wrong=None if mode=='correct' else mode)
    delta=maps['D_response']-maps['window_anchor']
    if mode=='zero':assert torch.count_nonzero(delta)==0
    if reference is None:reference=scores['global_local'].clone()
    else:assert torch.equal(reference,scores['global_local'])
    masks=batch['mask'][:,0].numpy()>0
    metrics=category_metrics(batch['label'].tolist(),scores['global_local'].cpu().tolist(),masks,maps['D_response'][:,0].cpu().numpy())
    results[mode]=dict(metrics=metrics,correction_rms=float(delta.square().mean().sqrt()),correction_mean=float(delta.mean()),correction_max_abs=float(delta.abs().max()))
    del scores,maps,delta
record=dict(role='post-target source32 subset of already-trained384; not validation or selection; changes response only,common anchor and detector fixed',ids=chosen,results=results,zero_response_returns_anchor_exactly=True,detection_unchanged=True)
atomic_json(root/'results/response_diagnostic.json',record);print(json.dumps(record),flush=True)
