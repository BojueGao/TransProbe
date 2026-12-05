import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import sha,read_json,atomic_json
before=read_json(root/'audit/input_provenance.json')
for p,d in before['historical_weights'].items():assert sha(p)==d
assert sha(before['public_weight_path'])==before['public_sha256']
for rel,d in before['vendor_code'].items():assert sha(root/rel)==d
for rel,d in before['root_code'].items():assert sha(root/rel)==d
assert sha(root/'configs/protocol.json')==before['protocol_sha256']
assert sha(root/'configs/analysis_plan.json')==before['analysis_plan_sha256']
for stage in ['base','static','controls','detection']:
    record=read_json(root/f'runs/{stage}/config.json');assert record['protocol_sha256']==before['protocol_sha256'] and record['code_sha256']==before['root_code']
result=dict(all_historical_weights_unchanged=True,historical_hashes=before['historical_weights'],public_clip_unchanged=True,dependency_code_unchanged=True,recorded_training_code_unchanged=True,pre_evaluation_analysis_plan_unchanged=True)
atomic_json(root/'audit/input_preservation_final.json',result);print(json.dumps(result),flush=True)
