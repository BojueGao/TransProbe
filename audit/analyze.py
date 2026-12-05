"""Analyze completed fixed-epoch results without selecting another candidate."""
import json,sys,math
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import torch
from transprobe.common import read_json,atomic_json,config,NAMES,ARMS
verification=read_json(root/'audit/completion_verification.json');assert verification['complete']
assert read_json(root/'audit/post_status.json')['phase']=='complete'
r=read_json(root/'results/comparison.json');plan=read_json(root/'configs/analysis_plan.json')
source=read_json(root/'results/source_diagnostic/diagnostic.json');prior_source=read_json(root.parent/'v32/results/source_diagnostic/diagnostic.json')
assert source['ids']==prior_source['ids'] and source['labels']==prior_source['labels']
response=read_json(root/'results/response_diagnostic.json')
names=['v28','v31_D','v32_D',*NAMES]
summaries={n:{row['metric']:row[n] for row in r['aggregates']} for n in names}
def positive(baseline):return all(summaries['D_response'][m]>summaries[baseline][m] for m in ['P_AUROC','PRO'])
def substantial(baseline):
    c=r['comparisons']['D_response_minus_'+baseline]
    return all(c['macro_delta_pp'][m]>=.3 for m in ['P_AUROC','PRO']) and c['datasets_both_positive']>=6
judgments=dict(detection_retained=verification['all_v32_base_static_detection_tensors_reproduced'] and all(abs(summaries['D_response'][m]-summaries['v32_D'][m])<1e-8 for m in ['I_AUROC','I_AP']),
    localization_beats_v32=positive('v32_D'),localization_beats_v28=positive('v28'),
    probe_beats_A_and_B=positive('A_static') and positive('B_intervened'),probe_substantial_vs_A_and_B=substantial('A_static') and substantial('B_intervened'),
    probe_beats_C=positive('C_concat'),raw_response_beats_normalized=positive('E_direction'),
    window_anchor_improves=all(summaries['window_anchor'][m]>summaries['global_static'][m] for m in ['P_AUROC','PRO']))
judgments['primary_success']=judgments['detection_retained'] and judgments['localization_beats_v32'] and judgments['probe_beats_A_and_B']
saved=torch.load(root/'runs/controls/final.pt',map_location='cpu',weights_only=False)['models']
mixing={n:dict(view_weights=saved[n]['view_logits'].softmax(0).tolist(),layer_weights=saved[n]['layer_logits'].softmax(0).tolist()) for n in ARMS}
done={stage:read_json(root/f'runs/{stage}/complete.json') for stage in config()['stages']}
raw=[read_json(p) for p in (root/'results/raw').glob('*/*/metrics.json')]
timing=dict(training_seconds=sum(d['seconds'] for d in done.values()),stages={k:dict(seconds=v['seconds'],peak_reserved_mib=v['peak_reserved_mib']) for k,v in done.items()},shared_inference_seconds=sum(v['inference_seconds'] for v in raw),all_metric_seconds=sum(sum(v['metric_seconds'].values()) for v in raw))
result=dict(primary=plan['primary'],summaries=summaries,comparisons=r['comparisons'],detection_aggregates=r['detection_aggregates'],detection_comparisons=r['detection_comparisons'],domains=r['domains'],judgments=judgments,head_mixing=mixing,
    source_diagnostic=dict(same384_as_v32=True,role=source['role'],localization=source['aggregates'],detection=source['detection_aggregates'],prior_v32=prior_source['aggregates']),response_diagnostic=response,timing=timing,verification=verification,limitations=plan['limitations'],review_type='single-agent evidence self-check,not independent review')
atomic_json(root/'results/scientific_summary.json',result);print(json.dumps(dict(judgments=judgments,summaries=summaries,head_mixing=mixing,timing=timing)),flush=True)
