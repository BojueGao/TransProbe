import os,subprocess,sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transprobe.common import ROOT,atomic_json

env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-c7b53ba5-1c86-ce46-359d-fe5a95059c91',PYTHONUNBUFFERED='1')
with (ROOT/'audit/controller.log').open('a') as log:
    child=subprocess.Popen([sys.executable,'-u',str(ROOT/'audit/run_pipeline.py')],cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
atomic_json(ROOT/'audit/launch.json',dict(pid=child.pid,physical_gpu=2,gpu_uuid=env['CUDA_VISIBLE_DEVICES'],python=sys.executable))
print(child.pid,flush=True)
