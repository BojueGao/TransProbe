import json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import config,read_json,sha,atomic_json
assert not (root/'audit/launch.json').exists(),'Launch record exists; inspect existing job before any restart'
assert read_json(root/'audit/preflight.json')['all_checks_passed']
assert read_json(root/'audit/geometry_verification.json')['passed']
assert read_json(root/'audit/data_integrity.json')['all_file_sha256_passed']
seal=read_json(root/'audit/input_provenance.json');assert seal['protocol_sha256']==sha(root/'configs/protocol.json')
for name,digest in seal['root_code'].items():assert sha(root/name)==digest
env=dict(os.environ,CUDA_VISIBLE_DEVICES=config()['gpu_uuids_allowed'][0],PYTHONUNBUFFERED='1')
with (root/'audit/controller.log').open('a',buffering=1) as log:
    process=subprocess.Popen([sys.executable,'-u',str(root/'audit/run_pipeline.py')],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(pid=process.pid,physical_gpu=0,gpu_uuid=env['CUDA_VISIBLE_DEVICES'],python=sys.executable,time=time.time())
atomic_json(root/'audit/launch.json',record);print(json.dumps(record),flush=True)
