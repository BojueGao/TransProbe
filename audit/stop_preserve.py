"""Honor the user's explicit stop request for this v33 run only."""
import hashlib,json,os,signal,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parents[1]
assert str(root)=='/home/ubuntu/MyDisk/TransProbe_optimization_20261110/v33'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,data):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(p)
def info(pid):
    p=Path('/proc')/str(pid)
    try:
        raw=(p/'stat').read_text();tail=raw[raw.rfind(')')+2:].split()
        return dict(pid=pid,state=tail[0],ppid=int(tail[1]),pgid=int(tail[2]),session=int(tail[3]),start_ticks=int(tail[19]),cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'),cwd=str((p/'cwd').resolve()))
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None
receipt=root/'audit/user_stop.json';assert not receipt.exists(),'Inspect the existing stop receipt before repeating'
pipeline=read(root/'pipeline_status.json');post=read(root/'audit/post_status.json');training=read(root/'runs/base/status.json')
main_pid=read(root/'audit/launch.json')['pid'];post_pid=post['pid']
groups={main_pid:'run_pipeline.py',post_pid:'finish_evidence.py'}
for pid,token in groups.items():
    p=info(pid);assert p and p['pgid']==pid and p['session']==pid and str(root) in p['cmd'] and token in p['cmd'],p
owned=[]
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    x=info(int(p.name))
    if x and x['pgid'] in groups:
        assert x['state']=='Z' or x['cwd']==str(root),(x,'Unexpected process in owned group')
        owned.append(x)
assert any(p['pid']==training['pid'] for p in owned),owned
checkpoints=sorted((root/'runs').rglob('*.pt'))
assert checkpoints and (root/'runs/base/epoch_07.pt').is_file() and (root/'runs/base/resume.pt').is_file()
weights={str(p):sha(p) for p in checkpoints}
historical=read(root/'audit/input_provenance.json')['historical_weights']
for p,d in historical.items():assert sha(Path(p))==d
r0=read(root/'audit/r0_attempt_preservation.json')
for name,item in r0['files'].items():
    if name.endswith('.pt'):assert sha(Path(r0['attempt'])/name)==item['sha256']
actions=[]
for pgid in groups:
    os.killpg(pgid,signal.SIGTERM);actions.append(dict(pgid=pgid,signal='SIGTERM'))
    os.killpg(pgid,signal.SIGCONT);actions.append(dict(pgid=pgid,signal='SIGCONT to deliver pending termination of stopped processes'))
def alive():
    found=[]
    for old in owned:
        now=info(old['pid'])
        if now and now['start_ticks']==old['start_ticks'] and now['state']!='Z':found.append(now)
    return found
deadline=time.time()+15
while alive() and time.time()<deadline:time.sleep(.5)
remaining=alive()
for p in remaining:
    assert p['pgid'] in groups and p['cwd']==str(root),p
    os.kill(p['pid'],signal.SIGKILL);actions.append(dict(pid=p['pid'],signal='SIGKILL after grace period'))
deadline=time.time()+10
while alive() and time.time()<deadline:time.sleep(.5)
assert not alive(),alive()
for p,d in weights.items():assert sha(Path(p))==d
for p,d in historical.items():assert sha(Path(p))==d
for name,item in r0['files'].items():
    if name.endswith('.pt'):assert sha(Path(r0['attempt'])/name)==item['sha256']
record=dict(reason='User explicitly requested ending this run and releasing GPU memory while retaining weights.',time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),previous_pipeline=pipeline,previous_post=post,last_training_progress=training,owned_processes_before=owned,actions=actions,all_owned_processes_exited=True,new_checkpoint_hashes_unchanged=weights,historical_weights_unchanged=len(historical),r0_partial_checkpoints_preserved=True,physical_gpu=0,gpu3_untouched=True,training_incomplete=True,target_evaluation_started=False)
write(receipt,record)
write(root/'pipeline_status.json',dict(phase='stopped_by_user',time=time.time(),previous_phase=pipeline['phase'],stop_receipt='audit/user_stop.json',training_completed=False,target_evaluation_completed=False))
write(root/'audit/post_status.json',dict(phase='stopped_by_user',time=time.time(),previous_pid=post_pid,stop_receipt='audit/user_stop.json'))
print(json.dumps(dict(stopped=True,owned_pids=[p['pid'] for p in owned],checkpoints_preserved=len(weights),historical_weights_preserved=len(historical),last_epoch=training['epoch'],last_step=training['step'],receipt=str(receipt))),flush=True)
