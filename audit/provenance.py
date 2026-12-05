import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import sha,read_json,atomic_json,code_hashes

old=root.parent/'v32'
prior=read_json(old/'audit/input_preservation_final.json')['historical_hashes']
files={str(root.parent/relative):digest for relative,digest in prior.items()}
for stage in ['base','static','controls','detection']:
    p=old/f'runs/{stage}/final.pt';files[str(p)]=read_json(old/f'runs/{stage}/complete.json')['final_sha256']
for path,digest in files.items():assert sha(path)==digest
public=root/'vendor/aa_clip/model/ViT-L-14-336px.pt';digest=sha(public);assert digest=='3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'
vendors={str(p.relative_to(root)):sha(p) for p in (root/'vendor').rglob('*') if p.is_file() and p.suffix not in ['.pt','.pyc'] and '__pycache__' not in p.parts}
for rel,d in vendors.items():assert sha(old/rel)==d
record=dict(historical_weights=files,public_weight_path=str(public.resolve()),public_sha256=digest,vendor_code=vendors,protocol_sha256=sha(root/'configs/protocol.json'),analysis_plan_sha256=sha(root/'configs/analysis_plan.json'),root_code=code_hashes(),no_old_task_weights_used=True)
path=root/'audit/input_provenance.json'
if path.exists():assert read_json(path)==record,'Provenance changed after sealing'
else:atomic_json(path,record)
print(json.dumps(dict(preserved_historical_weights=len(files),public_weight_verified=True,vendor_files=len(vendors))),flush=True)
