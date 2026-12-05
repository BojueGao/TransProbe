import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import torch
from transprobe.common import read_json,tensor_sha,atomic_json
checks={}
for stage in ['base','static','detection']:
    current=torch.load(root/f'runs/{stage}/final.pt',map_location='cpu',weights_only=False)
    expected=read_json(root/f'references/v32_{stage}_complete.json')['final_hashes']
    checks[stage]={name:tensor_sha(current['models'][name])==digest for name,digest in expected.items()}
assert all(value for stage in checks.values() for value in stage.values()),checks
atomic_json(root/'audit/v32_replay_verified.json',dict(passed=True,checks=checks,scope='Freshly trained public-CLIP source stages, no historical task initialization'))
print(json.dumps(checks),flush=True)
