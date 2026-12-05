"""Read-only process/GPU exit check after completed v33 evidence generation."""
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from transprobe.common import read_json, atomic_json
from gpu_resources import owned_pids, read_process, sample

pipeline = read_json(root / 'pipeline_status.json')
assert pipeline['phase'] == 'complete'
assert read_json(root / 'audit/completion_verification.json')['complete']
assert read_json(root / 'results/resource_summary.json')['all_nine_pre_resume_checkpoints_preserved']
policy = read_json(root / 'configs/execution_policy.json')
group = int(pipeline['pid'])
for _ in range(30):
    rows = [read_process(pid) for pid in owned_pids(group)]
    live = [p for p in rows if p and p['state'] not in {'Z', 'X'}]
    if not live:
        break
    time.sleep(1)
assert not live, ('Completed controller still has live processes', live)
gpu = sample(policy['gpu_uuid'], group)
assert gpu['own_gpu_pids'] == [] and gpu['own_process_memory_mib'] == 0
receipt = dict(
    observed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
    server=policy['server'], physical_gpu_index=0, gpu_uuid=policy['gpu_uuid'],
    completed_controller_process_group=group, all_owned_jobs_exited=True,
    owned_gpu_processes=gpu['own_gpu_pids'], live_owned_processes=live,
    resource_snapshot=gpu, no_processes_signaled=True,
)
atomic_json(root / 'audit/final_process_check.json', receipt)
print(receipt, flush=True)
