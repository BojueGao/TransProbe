import json,time
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from transprobe.common import ROOT,NAMES,DETECTORS,TARGETS,config,sha,read_json,atomic_json
from transprobe.data.image_io import Images,rows_for
from transprobe.data.aa_preprocessing import MEAN,STD
from transprobe.metrics.fast_metrics import category_metrics
from transprobe.models.predictor import Predictor

@torch.no_grad()
def main():
    assert read_json(ROOT/'audit/v32_replay_verified.json')['passed']
    cfg=config();categories=sorted({r['class_name'] for d in TARGETS for r in rows_for(d)});reader=Predictor(categories)
    weights={stage:sha(ROOT/f'runs/{stage}/final.pt') for stage in cfg['stages']}
    for stage in cfg['stages']:assert weights[stage]==read_json(ROOT/f'runs/{stage}/complete.json')['final_sha256']
    mean=torch.tensor(MEAN)[:,None,None];std=torch.tensor(STD)[:,None,None]
    for dataset in TARGETS:
        grouped=defaultdict(list)
        for row in rows_for(dataset):grouped[row['class_name']].append(row)
        for category,rows in sorted(grouped.items()):
            folder=ROOT/'results/raw'/dataset/category.replace('/','_');folder.mkdir(parents=True,exist_ok=True);result_file=folder/'metrics.json'
            if result_file.exists():assert read_json(result_file)['checkpoint_sha256']==weights;continue
            pixel=not all(r.get('task')=='detection' for r in rows)
            loader=DataLoader(Images(rows,size=518),batch_size=cfg['eval_batch_size'],shuffle=False,num_workers=cfg['workers'],pin_memory=True,prefetch_factor=1)
            maps={name:np.lib.format.open_memmap(folder/(name+'.npy'),mode='w+',dtype=np.float32,shape=(len(rows),518,518)) for name in NAMES} if pixel else {}
            masks=np.lib.format.open_memmap(folder/'masks.npy',mode='w+',dtype=bool,shape=(len(rows),518,518)) if pixel else None
            scores={n:[] for n in DETECTORS};labels=[];ids=[];offset=0;started=time.time()
            for batch in loader:
                current,dense=reader((batch['image']-mean)/std,batch['class_name'],arms=NAMES if pixel else [])
                n=len(batch['id'])
                for name in DETECTORS:scores[name].extend(current[name].cpu().tolist())
                labels.extend(batch['label'].tolist());ids.extend(batch['id'])
                if pixel:
                    for name in NAMES:maps[name][offset:offset+n]=dense[name][:,0].cpu().numpy()
                    masks[offset:offset+n]=batch['mask'][:,0].numpy()>0
                offset+=n;del current,dense
            assert ids==[r['id'] for r in rows] and offset==len(rows) and all(np.isfinite(value).all() for value in scores.values())
            if pixel:
                masks.flush()
                for value in maps.values():value.flush()
            inference_seconds=time.time()-started
            atomic_json(folder/'scores.json',dict(ids=ids,labels=labels,image_scores=scores,checkpoint_sha256=weights))
            results={};metric_seconds={}
            for name in NAMES:
                torch.cuda.empty_cache();t=time.time();results[name]=category_metrics(labels,scores['global_local'],masks,maps.get(name,[]));metric_seconds[name]=time.time()-t
                print(json.dumps(dict(phase='metrics',dataset=dataset,category=category,arm=name,metrics=results[name])),flush=True)
            detection_results={n:category_metrics(labels,scores[n],None,[]) for n in DETECTORS}
            atomic_json(result_file,dict(dataset=dataset,category=category,images=len(rows),metrics=results,detection_metrics=detection_results,checkpoint_sha256=weights,protocol_sha256=sha(ROOT/'configs/protocol.json'),inference_seconds=inference_seconds,metric_seconds=metric_seconds))
            atomic_json(ROOT/'evaluation_status.json',dict(dataset=dataset,category=category,time=time.time()));del maps,masks;torch.cuda.empty_cache()
    atomic_json(ROOT/'audit/evaluation_complete.json',dict(datasets=TARGETS,arms=NAMES,checkpoint_sha256=weights,protocol_sha256=sha(ROOT/'configs/protocol.json'),time=time.time()))

if __name__=='__main__':main()
