import json,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parents[1]
def read(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None
pipeline=read(root/'pipeline_status.json') or {}
pid=pipeline.get('pid') or (read(root/'audit/launch.json') or {}).get('pid')
alive=False
if pid:
    try:alive=any(x in Path(f'/proc/{pid}/cmdline').read_bytes() for x in [b'run_pipeline.py',b'run_gpu0.py'])
    except FileNotFoundError:pass
phase=pipeline.get('phase','unknown')
snapshot=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),pipeline=pipeline,controller_alive=alive)
if pid and alive:
    try:snapshot['controller_process_state']=next(x for x in Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('State:'))
    except FileNotFoundError:pass
if phase.startswith('train_'):
    stage=phase.removeprefix('train_');state=read(root/'runs'/stage/'status.json')
    snapshot['training']=state
    if state:
        snapshot['seconds_since_progress']=round(time.time()-max(state.get('time',0),pipeline.get('time',0)),1)
        snapshot['training_status_precedes_current_phase']=state.get('time',0)<pipeline.get('time',0)
        try:snapshot['training_process_state']=next(x for x in Path(f"/proc/{state['pid']}/status").read_text().splitlines() if x.startswith('State:'))
        except FileNotFoundError:pass
elif phase=='evaluation':snapshot['evaluation']=read(root/'evaluation_status.json')
resources=read(root/'audit/current_resources.json')
if resources:snapshot['resources']={k:resources[k] for k in ['phase','elapsed_seconds','samples','sampling_errors','sampled_peaks_mib']}
if phase=='failed' or (not alive and phase!='complete'):
    step=pipeline.get('step',phase)
    for name in [step,'controller']:
        path=root/'audit'/f'{name}.log'
        if path.exists():snapshot[name+'_tail']='\n'.join(path.read_text(errors='replace').splitlines()[-30:])
print(json.dumps(snapshot),flush=True)
