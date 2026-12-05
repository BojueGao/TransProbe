"""Preserve an early attempt before a pre-target comparison-fairness amendment."""
import json,os,signal,time,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
assert root.name=='v33' and not (root/'audit/evaluation_complete.json').exists()
assert not (root/'results/raw').exists(),'No target observations allowed before this amendment'
stopped=[]
for record,token in [('audit/launch.json',b'run_pipeline.py'),('audit/post_status.json',b'finish_evidence.py')]:
    data=json.loads((root/record).read_text());pid=data['pid']
    path=Path(f'/proc/{pid}/cmdline')
    if path.exists() and path.read_bytes():
        cmd=path.read_bytes();assert token in cmd and str(root).encode() in cmd and os.getpgid(pid)==pid,(pid,cmd)
        os.killpg(pid,signal.SIGTERM);stopped.append(pid)
for _ in range(30):
    if all(not Path(f'/proc/{p}/cmdline').exists() or not Path(f'/proc/{p}/cmdline').read_bytes() for p in stopped):break
    time.sleep(1)
else:raise RuntimeError('Owned controller has not exited; do not archive')
reason=dict(kind='pre-target protocol amendment',old_revision='r0',new_revision='r1',reason='Give factual/intervention/fusion controls full uncentered content information, matching paired head information access; D/E still compare raw versus normalized response. No target evaluated.',stopped_owned_groups=stopped,time=time.time(),partial_weights_preserved=True)
(root/'audit/fairness_amendment.json').write_text(json.dumps(reason,indent=2))
dest=root.parent/'v33_attempts'/'r0_centered_content_20261203'
dest.parent.mkdir(exist_ok=True);assert not dest.exists()
root.rename(dest)
print(json.dumps(dict(archived=str(dest),**reason)),flush=True)
