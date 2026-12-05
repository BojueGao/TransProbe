import time,json
import torch
from torch.utils.data import DataLoader
from inference import Predictor
from transprobe.common import ROOT,atomic_json
from transprobe.data.image_io import Images,rows_for
from transprobe.data.aa_preprocessing import MEAN,STD

def main():
    assert (ROOT/'audit/evaluation_complete.json').exists()
    batch=next(iter(DataLoader(Images(rows_for('VisA',True)[:16],size=518),batch_size=16)));reader=Predictor(sorted(set(batch['class_name'])))
    x=(batch['image']-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None];results={}
    for name,arm,detect in [('global_static_fused','global_static',True),('window_anchor_fused','window_anchor',True),('A_fused','A_static',True),('B_fused','B_intervened',True),('D_fused','D_response',True),('E_fused','E_direction',True)]:
        reader(x,batch['class_name'],[arm],include_detection=detect);torch.cuda.synchronize();times=[]
        for _ in range(5):
            torch.cuda.synchronize();start=time.perf_counter();scores,maps=reader(x,batch['class_name'],[arm],include_detection=detect);torch.cuda.synchronize();times.append(time.perf_counter()-start)
            assert all(torch.isfinite(v).all() for v in [*scores.values(),*maps.values()])
        median=sorted(times)[2];results[name]=dict(batch16_seconds=times,median_seconds=median,images_per_second=16/median)
    result=dict(scope='model incl CPU-to-GPU copy; excludes I/O/preprocessing/loading; all modules resident; shared GPU timing',batch_size=16,warmups=1,repeats=5,results=results,parameters=dict(localization_base=sum(p.numel() for p in reader.base.parameters()),static=sum(p.numel() for p in reader.static.parameters()),control_each=sum(p.numel() for p in reader.heads['A_static'].parameters()),detection=sum(p.numel() for p in reader.detector.parameters())))
    atomic_json(ROOT/'audit/final_latency.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
