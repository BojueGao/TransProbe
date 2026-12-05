import json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
state=root/'audit/post_status.json'
if state.exists():
    previous=json.loads(state.read_text())
    assert previous['phase'] not in ['complete'],previous
    assert not Path('/proc/'+str(previous['pid'])).exists(),previous
env=os.environ.copy()
env['CUDA_VISIBLE_DEVICES']=json.loads((root/'configs/protocol.json').read_text())['gpu_uuids_allowed'][0]
with (root/'audit/post_controller.log').open('a') as stream:
    proc=subprocess.Popen([sys.executable,'-u',str(root/'audit/finish_evidence.py')],cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,task='Post-completion diagnostics only; waits until main pipeline completes',time=time.time())),flush=True)
