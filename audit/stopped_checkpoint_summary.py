"""Read preserved recovery metadata on CPU, without resuming any experiment."""
import hashlib,json
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1]
record=json.loads((root/'audit/user_stop.json').read_text())
assert record['all_owned_processes_exited']
p=root/'runs/base/resume.pt';saved=torch.load(p,map_location='cpu',weights_only=False)
result=dict(completed_epochs=saved['completed_epochs'],next_step_zero_based=saved['next_step'],saved_steps_in_current_epoch=saved['next_step'],saved_images_in_current_epoch=saved['epoch_images'],history_epochs=len(saved['history']),source_unique_seen=len(saved['seen_ids']),optimizer_state_retained='optimizers' in saved,rng_state_retained='rng' in saved,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),training_was_not_resumed=True)
assert result['sha256']==record['new_checkpoint_hashes_unchanged'][str(p)]
(root/'audit/stopped_checkpoint_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
