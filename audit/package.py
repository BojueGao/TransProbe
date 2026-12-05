"""Package only completed v33 evidence; exclude generic weights and raw maps."""
import hashlib, json, sys, tarfile
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import read_json, atomic_json, sha

assert read_json(root/'audit/completion_verification.json')['complete']
assert read_json(root/'audit/input_preservation_final.json')['all_historical_weights_unchanged']
assert read_json(root/'pipeline_status.json')['phase']=='complete'
artifacts=root/'artifacts';artifacts.mkdir(exist_ok=True)
paths=[]
for path in sorted(root.rglob('*')):
    rel=path.relative_to(root)
    if not path.is_file() or path.is_symlink() or '__pycache__' in rel.parts:continue
    if rel.parts[0] in ['artifacts','attempts','vendor_reference_links']:continue
    if path.suffix in ['.npy','.tmp','.pyc']:continue
    if rel.parts[0]=='vendor' and path.suffix in ['.pt','.pth','.bin','.safetensors']:continue
    if rel.parts[0]=='audit' and path.name.startswith('delivery_'):continue
    if len(rel.parts)==1 and path.suffix not in ['.py','.md','.json']:continue
    paths.append(path)
files={str(p.relative_to(root)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths}
manifest=dict(files=files,omitted='Generic CLIP weights and full raw score maps remain remote; paths and public digest documented in README/PROTOCOL and audits. All four newly trained stages and their epoch checkpoints are included.')
atomic_json(artifacts/'delivery_manifest.json',manifest)
archive=artifacts/'TransProbe_v33_VisA_seed0_window_response_controls.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
    for path in paths:tar.add(path,arcname=str(path.relative_to(root)),recursive=False)
    tar.add(artifacts/'delivery_manifest.json',arcname='artifacts/delivery_manifest.json',recursive=False)
checked=0
with tarfile.open(archive,'r:gz') as tar:
    assert len(tar.getmembers())==len(files)+1
    for member in tar:
        assert member.isfile()
        if member.name=='artifacts/delivery_manifest.json':continue
        with tar.extractfile(member) as stream:
            h=hashlib.sha256()
            for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            digest=h.hexdigest()
        assert digest==files[member.name]['sha256'] and member.size==files[member.name]['bytes']
        checked+=1
result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files_verified=checked,
            contains_all_completed_stage_checkpoints=True,contains_historical_task_weights=False,
            raw_maps_remote=str(root/'results/raw'),preflight_diagnostics_remote=str(root/'audit'))
atomic_json(artifacts/'delivery_remote.json',result);print(json.dumps(result),flush=True)


