"""Post-target seen-source fit check; not a validation set or selector."""
import hashlib,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from inference import Predictor
from transprobe.common import ROOT,NAMES,DETECTORS,config,sha,atomic_json
from transprobe.data.image_io import Images,rows_for
from transprobe.data.aa_preprocessing import MEAN,STD
from transprobe.metrics.fast_metrics import category_metrics

def main():
    assert (ROOT/'audit/evaluation_complete.json').exists()
    source=rows_for('VisA',True);classes=sorted({r['class_name'] for r in source});rows=[]
    for category in classes:
        choices={y:sorted([r for r in source if r['class_name']==category and r['label']==y],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:16] for y in [0,1]}
        assert all(len(v)==16 for v in choices.values())
        for k in range(0,16,2):rows.extend(choices[0][k:k+2]+choices[1][k:k+2])
    folder=ROOT/'results/source_diagnostic';folder.mkdir(parents=True,exist_ok=True)
    reader=Predictor(classes);maps={n:np.lib.format.open_memmap(folder/(n+'.npy'),mode='w+',dtype=np.float32,shape=(384,518,518)) for n in NAMES}
    masks=np.lib.format.open_memmap(folder/'masks.npy',mode='w+',dtype=bool,shape=(384,518,518));scores={n:[] for n in DETECTORS};labels=[];ids=[];offset=0;started=time.time()
    loader=DataLoader(Images(rows,size=518),batch_size=32,shuffle=False,num_workers=config()['workers'],pin_memory=True,prefetch_factor=1)
    mean=torch.tensor(MEAN)[:,None,None];std=torch.tensor(STD)[:,None,None]
    for batch in loader:
        current,dense=reader((batch['image']-mean)/std,batch['class_name']);n=len(batch['id'])
        for name in NAMES:maps[name][offset:offset+n]=dense[name][:,0].cpu().numpy()
        for name in DETECTORS:scores[name].extend(current[name].cpu().tolist())
        masks[offset:offset+n]=batch['mask'][:,0].numpy()>0;labels.extend(batch['label'].tolist());ids.extend(batch['id']);offset+=n
    assert ids==[r['id'] for r in rows] and offset==384
    for value in maps.values():value.flush()
    masks.flush();records=[];detection_records=[]
    for k,category in enumerate(classes):
        sel=slice(k*32,(k+1)*32)
        for name in NAMES:records.append(dict(category=category,arm=name,metrics=category_metrics(labels[sel],scores['global_local'][sel],masks[sel],maps[name][sel])))
        for name in DETECTORS:detection_records.append(dict(category=category,arm=name,metrics=category_metrics(labels[sel],scores[name][sel],None,[])))
    def means(names,records,metrics):return {n:{m:float(np.mean([r['metrics'][m] for r in records if r['arm']==n])) for m in metrics} for n in names}
    result=dict(role='post-target seen-source diagnostic, all these images used in training; NOT validation',no_selection=True,images=384,ids=ids,labels=labels,image_scores=scores,aggregates=means(NAMES,records,['I_AUROC','I_AP','P_AUROC','PRO']),detection_aggregates=means(DETECTORS,detection_records,['I_AUROC','I_AP']),records=records,detection_records=detection_records,seconds=time.time()-started,checkpoints={s:sha(ROOT/f'runs/{s}/final.pt') for s in config()['stages']},protocol_sha256=sha(ROOT/'configs/protocol.json'))
    atomic_json(folder/'diagnostic.json',result);print(result['detection_aggregates'],flush=True)

if __name__=='__main__':main()
