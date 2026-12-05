import hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate
from scipy.ndimage import label as components
from transprobe.data.aa_preprocessing import AAClipPreprocessing, presentation_seed
from transprobe.data.image_io import read_pil, open_mask, rows_for
from transprobe.common import config

def region_targets(mask,grid=72):
    labs,count=components(mask[0].numpy()>0,structure=np.ones((3,3),dtype=np.int8))
    occupancy=F.interpolate(mask[None].float(),(grid,grid),mode='area').flatten()
    weights=torch.empty(count,grid*grid)
    for k in range(count):
        mass=F.interpolate(torch.from_numpy((labs==k+1).astype(np.float32))[None,None],(grid,grid),mode='area').flatten()
        weights[k]=mass/mass.sum().clamp_min(1e-10)
    return occupancy,weights

class Source(Dataset):
    def __init__(self):
        self.rows=rows_for('VisA',True);assert len(self.rows)==config()['source_count']
        self.augment=AAClipPreprocessing(training=True)
    def __len__(self):return len(self.rows)
    def __getitem__(self,key):
        index,epoch,serial=key;r=self.rows[index]
        image=read_pil(Path(r['root'])/r['image_path']);mask=open_mask(r,image)
        image,mask=self.augment(image,mask,seed=presentation_seed(0,epoch,r['id'],serial))
        occupancy,weights=region_targets(mask)
        return dict(image=image,mask=mask,label=float(r['label']),id=r['id'],class_name=r['class_name'],
                    fine_occupancy=occupancy,region_weights=weights)

def collate(rows):
    n=max(1,max(len(x['region_weights']) for x in rows));items=[]
    for row in rows:
        r=dict(row);w=r.pop('region_weights')
        r['fine_region_weights']=F.pad(w,(0,0,0,n-len(w)))
        r['fine_region_valid']=torch.arange(n)<len(w);items.append(r)
    return default_collate(items)

class FullCoverageSchedule:
    """Pure CPU deterministic schedule, exactly replayable without worker state."""
    def __init__(self,rows):
        self.rows=rows;cfg=config();self.batches=[];self.coverage=[];self.orders=[]
        g=torch.Generator().manual_seed(0);classes=sorted({r['class_name'] for r in rows})
        pools={(c,y):[i for i,r in enumerate(rows) if r['class_name']==c and r['label']==y] for c in classes for y in (0,1)}
        queues={k:[] for k in pools};seen=set()
        def take(key):
            if not queues[key]:
                ids=pools[key];queues[key]=[ids[i] for i in torch.randperm(len(ids),generator=g).tolist()]
            return queues[key].pop()
        for epoch in range(cfg['epochs_per_stage']):
            category_order=[c for c in classes for _ in range(cfg['groups_per_class_per_epoch'])]
            category_order=[category_order[i] for i in torch.randperm(len(category_order),generator=g).tolist()]
            indices=[]
            for c in category_order: indices.extend([take((c,0)),take((c,0)),take((c,1)),take((c,1))])
            assert len(indices)==cfg['presentations_per_epoch']
            keys=[(idx,epoch,serial) for serial,idx in enumerate(indices)]
            self.batches.append([keys[j:j+cfg['batch_size']] for j in range(0,len(keys),cfg['batch_size'])])
            seen.update(indices);self.coverage.append(len(seen))
            self.orders.append(hashlib.sha256(json.dumps([rows[i]['id'] for i in indices]).encode()).hexdigest())
        assert len(seen)==len(rows),(len(seen),len(rows))

def gpu_targets(batch,start=0,stop=None):
    return {k:batch[k][start:stop].cuda(non_blocking=True) for k in ['mask','label','fine_occupancy','fine_region_weights','fine_region_valid']}
