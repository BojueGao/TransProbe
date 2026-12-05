"""Replace the historical stopped-post status after the user's resumed launch."""
import json,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
launch=json.loads((root/'audit/launch.json').read_text());state=json.loads((root/'pipeline_status.json').read_text())
assert launch['entry']=='audit/run_gpu0.py' and state['pid']==launch['pid'] and state['phase'].startswith('train_')
assert b'run_gpu0.py' in Path(f"/proc/{launch['pid']}/cmdline").read_bytes()
post=json.loads((root/'audit/post_status.json').read_text());assert post['phase']=='stopped_by_user'
new=dict(phase='scheduled_in_active_controller',pid=launch['pid'],session=launch['session'],time=time.time(),controller='audit/run_gpu0.py',separate_waiting_process=False)
p=root/'audit/post_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(new,indent=2));q.replace(p)
print(json.dumps(new))
