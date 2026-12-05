"""Explicit authorized continuation; no flock or shared GPU reservation."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import read_json,atomic_json,sha
from gpu_resources import query
session=sys.argv[1];assert session.replace('_','').isalnum()
record_path=root/'audit/execution_history'/session;assert not record_path.exists(),'Session already registered; inspect it before any restart'
for path in Path('/proc').iterdir():
    if not path.name.isdigit() or int(path.name)==os.getpid():continue
    try:
        cmd=(path/'cmdline').read_bytes();cwd=(path/'cwd').resolve()
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    if cwd==root and any(token in cmd for token in [b'run_pipeline.py',b'run_gpu0.py',b'train.py',b'evaluate.py',b'finish_evidence.py',b'measure_entry.py']):
        raise RuntimeError('Existing experiment process: '+str(path.name)+' '+repr(cmd))
policy=read_json(root/'configs/execution_policy.json');uuid=policy['gpu_uuid']
gpu=query(uuid,'gpu','index,uuid,name,memory.used,memory.total')[0]
assert int(gpu[0])==0 and gpu[1]==uuid and float(gpu[4])==40960,gpu
seal=read_json(root/'audit/input_provenance.json')
assert sha(root/'configs/protocol.json')==seal['protocol_sha256'] and sha(root/'configs/analysis_plan.json')==seal['analysis_plan_sha256']
for name,digest in seal['root_code'].items():assert sha(root/name)==digest
stop=read_json(root/'audit/user_stop.json')
for name,digest in stop['new_checkpoint_hashes_unchanged'].items():assert sha(name)==digest
record_path.mkdir(parents=True)
for name in ['audit/launch.json','pipeline_status.json','audit/post_status.json','audit/current_resources.json']:
    p=root/name
    if p.exists():shutil.copy2(p,record_path/('before_'+p.name))
shutil.copy2(root/'runs/base/resume.pt',record_path/'base_resume_before.pt')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONUNBUFFERED='1')
with (root/'audit/controller.log').open('a',buffering=1) as log:
    process=subprocess.Popen([sys.executable,'-u',str(root/'audit/run_gpu0.py'),session],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(pid=process.pid,physical_gpu=0,gpu_uuid=uuid,gpu_name=gpu[2],server='A100-15',session=session,shared_gpu_lock=False,file_locks=False,python=sys.executable,time=time.time(),entry='audit/run_gpu0.py',resume_checkpoint_sha256=sha(record_path/'base_resume_before.pt'),resume_from='base epoch8 after saved step20',policy_sha256=sha(root/'configs/execution_policy.json'),unchanged_model_protocol_sha256=seal['protocol_sha256'],prelaunch_device_used_mib=float(gpu[3]),all_following_train_inference_on_same_gpu=True)
atomic_json(record_path/'launch.json',record);atomic_json(root/'audit/launch.json',record)
print(json.dumps(record),flush=True)
