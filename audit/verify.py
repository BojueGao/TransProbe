import hashlib,json,math,sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
from transprobe.common import ROOT,NAMES,DETECTORS,TARGETS,config,read_json,atomic_json,sha,tensor_sha
from transprobe.data.image_io import rows_for

def main():
    total_images=checks=0;maximum_detection_error=0.
    replay={}
    for stage in config()['stages']:
        run=ROOT/'runs'/stage;done=read_json(run/'complete.json');assert sha(run/'final.pt')==done['final_sha256']
        final=torch.load(run/'final.pt',map_location='cpu',weights_only=False);epoch=torch.load(run/'epoch_10.pt',map_location='cpu',weights_only=False)
        assert final['epoch']==epoch['epoch']==10
        for n,state in final['models'].items():assert tensor_sha(state)==tensor_sha(epoch['models'][n])
        history=read_json(run/'history.json');assert len(history)==10;seen=set()
        for h in history:
            p=read_json(run/f"presentations_{h['epoch']:02d}.json");assert hashlib.sha256(json.dumps(p['ids']).encode()).hexdigest()==h['source_order_sha256'];seen.update(p['ids']);assert len(seen)==h['unique_source_cumulative']
        assert seen=={r['id'] for r in rows_for('VisA',True)}
        initial=torch.load(run/'initial.pt',map_location='cpu',weights_only=False)['models'];assert len({tensor_sha(s) for s in initial.values()})==1
        if stage!='controls':
            prior=read_json(ROOT/f'references/v32_{stage}_complete.json')['final_hashes']
            replay[stage]={name:tensor_sha(final['models'][name])==value for name,value in prior.items()}
    report=read_json(ROOT/'results/comparison.json')
    for dataset in TARGETS:
        expected=rows_for(dataset)
        for category in sorted({r['class_name'] for r in expected}):
            folder=ROOT/'results/raw'/dataset/category.replace('/','_');record=read_json(folder/'metrics.json');scores=read_json(folder/'scores.json');rows=[r for r in expected if r['class_name']==category]
            assert scores['ids']==[r['id'] for r in rows] and record['images']==len(rows);assert scores['labels']==[r['label'] for r in rows];total_images+=len(rows)
            prior_folder=ROOT.parent/'v32/results/raw'/dataset/category.replace('/','_')
            old_scores=read_json(prior_folder/'scores.json');old_metrics=read_json(prior_folder/'metrics.json')
            assert old_scores['ids']==scores['ids'] and old_scores['labels']==scores['labels']
            for detector in DETECTORS:
                error=float(np.max(np.abs(np.asarray(scores['image_scores'][detector])-np.asarray(old_scores['image_scores'][detector]))))
                maximum_detection_error=max(maximum_detection_error,error);assert error<1e-5,(dataset,category,detector,error)
            for metric,value in record['metrics']['global_static'].items():
                assert abs(value-old_metrics['metrics']['static'][metric])<1e-8,(dataset,category,metric)
            for n in NAMES:
                for metric,fn in [('I_AUROC',roc_auc_score),('I_AP',average_precision_score)]:
                    if metric in record['metrics'][n]:assert abs(100*fn(scores['labels'],scores['image_scores']['global_local'])-record['metrics'][n][metric])<1e-9;checks+=1
            for n in DETECTORS:
                for metric,fn in [('I_AUROC',roc_auc_score),('I_AP',average_precision_score)]:
                    if metric in record['detection_metrics'][n]:assert abs(100*fn(scores['labels'],scores['image_scores'][n])-record['detection_metrics'][n][metric])<1e-9;checks+=1
            if (folder/'masks.npy').exists():
                mask=np.load(folder/'masks.npy',mmap_mode='r');assert mask.shape==(len(rows),518,518)
                for name in NAMES:
                    maps=np.load(folder/(name+'.npy'),mmap_mode='r');assert maps.shape==mask.shape
                    for start in range(0,len(rows),16):assert np.isfinite(maps[start:start+16]).all()
                    del maps
        records=[read_json(p)['metrics'] for p in (ROOT/'results/raw'/dataset).glob('*/metrics.json')]
        for row in [r for r in report['rows'] if r['dataset']==dataset]:
            for name in NAMES:
                values=[r[name][row['metric']] for r in records if row['metric'] in r[name]];assert abs(math.fsum(values)/len(values)-row[name])<1e-9;checks+=1
        detection_records=[read_json(p)['detection_metrics'] for p in (ROOT/'results/raw'/dataset).glob('*/metrics.json')]
        for row in [r for r in report['detection_rows'] if r['dataset']==dataset]:
            for name in DETECTORS:
                values=[r[name][row['metric']] for r in detection_records if row['metric'] in r[name]];assert abs(math.fsum(values)/len(values)-row[name])<1e-9;checks+=1
    assert total_images==19115
    for row in report['aggregates']:
        for name in [k for k in row if k not in ['metric','datasets']]:
            values=[r[name] for r in report['rows'] if r['metric']==row['metric']];assert abs(math.fsum(values)/len(values)-row[name])<1e-9;checks+=1
    for row in report['detection_aggregates']:
        for name in [k for k in row if k not in ['metric','datasets']]:
            values=[r[name] for r in report['detection_rows'] if r['metric']==row['metric']];assert abs(math.fsum(values)/len(values)-row[name])<1e-9;checks+=1
    assert all(v for stage in replay.values() for v in stage.values())
    atomic_json(ROOT/'audit/completion_verification.json',dict(complete=True,images=total_images,metric_arithmetic_checks=checks,all_source_images_used_per_stage=True,identical_initial_base_and_control_tensors=True,final_epoch_exact=True,shared_detection_identical=True,replay_tensor_hashes=replay,all_v32_base_static_detection_tensors_reproduced=True,v32_detection_max_score_error=maximum_detection_error,global_static_metrics_match_v32=True,protocol_sha256=sha(ROOT/'configs/protocol.json')))
    print(json.dumps(read_json(ROOT/'audit/completion_verification.json')))

if __name__=='__main__':main()
