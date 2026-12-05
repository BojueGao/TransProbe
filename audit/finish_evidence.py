"""Finish this run's already-authorized diagnostics after its pipeline completes."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import read_json,atomic_json,config

def status(phase,**extra):
    row=dict(phase=phase,pid=os.getpid(),time=time.time(),**extra)
    atomic_json(root/'audit/post_status.json',row);print(json.dumps(row),flush=True)

def main():
    lock=open(root/'audit/post.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in config()['gpu_uuids_allowed']
    status('waiting_for_pipeline')
    while True:
        state=read_json(root/'pipeline_status.json')
        if state['phase']=='complete':break
        if state['phase']=='failed':raise RuntimeError('Main pipeline failed: '+str(state))
        pid=state.get('pid')
        if not pid or not Path(f'/proc/{pid}').exists():raise RuntimeError('Main pipeline controller unavailable')
        time.sleep(45)
    jobs=[('inference_verification','audit/check_prediction.py','audit/inference_verification.json'),
          ('latency','tools/benchmark.py','audit/final_latency.json'),
          ('source_diagnostic','tools/diagnose_source.py','results/source_diagnostic/diagnostic.json'),
          ('preservation','audit/verify_preservation.py','audit/input_preservation_final.json')]
    for name,script,output in jobs:
        if (root/output).is_file():continue
        status(name)
        with (root/f'audit/post_{name}.log').open('a',buffering=1) as log:
            subprocess.run([sys.executable,'-u',str(root/script)],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert (root/output).is_file(),name
    status('complete',remaining='Read the results, finalize documentation, package and verify local delivery; no more training.')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('failed',error=str(exc));raise
