"""Summarize actual GPU0 timing and memory after the full resumed run finishes."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import torch
from transprobe.common import read_json,atomic_json,config,sha
assert read_json(root/'pipeline_status.json')['phase']=='complete'
assert read_json(root/'audit/completion_verification.json')['complete']
policy=read_json(root/'configs/execution_policy.json');sessions=[read_json(p) for p in sorted((root/'audit/resources').glob('*/session.json'))]
assert sessions and all(s['physical_gpu']==0 and s['gpu_uuid']==policy['gpu_uuid'] for s in sessions)
assert sessions[-1]['completed']
records=[x for s in sessions for x in s['records'] if not x.get('skipped_existing_output')]
def resource(phase):
    selected=[x for x in records if x['phase']==phase];assert selected,phase
    assert selected[-1]['returncode']==0,phase
    return dict(session_wall_seconds=sum(x['wall_seconds'] for x in selected),sampled_own_process_peak_mib=max(x['sampled_peaks_mib']['own_process_memory_mib'] for x in selected),sampled_whole_device_peak_mib=max(x['sampled_peaks_mib']['device_used_mib'] for x in selected),sampled_other_process_peak_mib=max(x['sampled_peaks_mib']['other_process_memory_mib'] for x in selected),sampling_errors=sum(x['sampling_errors'] for x in selected),samples=sum(x['samples'] for x in selected),torch_peak_allocated_mib=max((x.get('allocator',{}).get('torch_peak_allocated_mib') or 0) for x in selected),torch_peak_reserved_mib=max((x.get('allocator',{}).get('torch_peak_reserved_mib') or 0) for x in selected))
training={}
for stage in config()['stages']:
    done=read_json(root/f'runs/{stage}/complete.json');item=resource('train_'+stage)
    item.update(checkpoint_accounted_full_stage_training_seconds=done['seconds'],full_stage_training_peak_reserved_mib=done['peak_reserved_mib'],epochs=done['epochs'],source_unique=done['source_unique'],presentations=done['presentations'])
    training[stage]=item
evaluation=resource('evaluation');raw=[read_json(p) for p in (root/'results/raw').glob('*/*/metrics.json')]
evaluation.update(inference_pipeline_seconds=sum(x['inference_seconds'] for x in raw),timed_metric_seconds=sum(sum(x['metric_seconds'].values()) for x in raw),images=sum(x['images'] for x in raw))
assert evaluation['images']==19115
evaluation['per_dataset']={d:dict(images=sum(x['images'] for x in raw if x['dataset']==d),inference_pipeline_seconds=sum(x['inference_seconds'] for x in raw if x['dataset']==d),timed_metric_seconds=sum(sum(x['metric_seconds'].values()) for x in raw if x['dataset']==d)) for d in sorted({x['dataset'] for x in raw})}
previous=root/'audit/execution_history/gpu0_resume_01/base_resume_before.pt'
saved=torch.load(previous,map_location='cpu',weights_only=False)
stop=read_json(root/'audit/user_stop.json')
for name,digest in stop['new_checkpoint_hashes_unchanged'].items():
    original=Path(name)
    preserved=previous if original==root/'runs/base/resume.pt' else original
    assert sha(preserved)==digest,('Pre-resume weight not preserved',name)
before=dict(checkpoint_accounted_seconds=sum(h['seconds'] for h in saved['history'])+saved['epoch_seconds'],completed_epochs=saved['completed_epochs'],saved_steps_in_next_epoch=saved['next_step'],last_logged_step_before_stop=22,uncheckpointed_steps_recomputed=2,scope='Includes completed epochs and saved partial epoch only; excludes user-paused gap, r0/preflight and the two discarded updates.')
result=dict(server=policy['server'],physical_gpu_index=0,gpu_uuid=policy['gpu_uuid'],gpu_name=policy['gpu_name'],gpu_memory_total_mib=40960,shared_gpu_lock=False,active_controller_file_locks=False,policy=policy,training=training,total_checkpoint_accounted_training_seconds=sum(x['checkpoint_accounted_full_stage_training_seconds'] for x in training.values()),resumed_sessions_wall_seconds=sum(s['wall_seconds'] for s in sessions),resumed_sessions_sampled_process_peak_mib=max(x['sampled_peaks_mib']['own_process_memory_mib'] for x in records),evaluation=evaluation,diagnostics={phase:resource(phase) for phase in ['inference_verification','latency','source_diagnostic','response_diagnostic']},before_current_resume=before,sessions=[dict(session=s['session'],completed=s['completed'],wall_seconds=s['wall_seconds']) for s in sessions],measurement_notes=['Training-log cumulative duration excludes paused time, startup outside training loops, preflight/r0 and discarded unsaved updates.','Resumed-session wall time includes initialization, I/O, metrics and diagnostics; it is not the full historical run duration.','NVML own-process peak is sampled every5seconds for this controller process group; whole-device peak includes other jobs.','PyTorch max allocated/reserved are allocator counters, not total process/device memory.','Evaluation phase memory includes metric computation; latency diagnostic separately measures the resident batch16 inference process.'])
result['measurement_notes'][2]='NVML own-process peak uses a nominal5second interval plus query overhead for this controller process group; whole-device peak includes other jobs.'
result['measurement_notes'].extend(['The evaluator inference timer includes DataLoader startup/loading, preprocessing, forward passes, CPU transfers and map writes/flushes; it is not pure model-forward or GPU-kernel time.','Timed metric seconds cover the seven localization-readout metric calls. Additional detector-only metric calls, model loading and other setup/bookkeeping are included in the whole evaluation wall time but not in these two subtotals.','Detection-only datasets skip the dense/window paths; all localization readouts are produced only for datasets with pixel labels.'])
result['all_nine_pre_resume_checkpoints_preserved']=True
result['saved_pre_resume_checkpoint_path']=str(previous)
atomic_json(root/'results/resource_summary.json',result)
print(json.dumps(dict(server=result['server'],physical_gpu=0,training_hours=result['total_checkpoint_accounted_training_seconds']/3600,session_hours=result['resumed_sessions_wall_seconds']/3600,evaluation_wall_hours=evaluation['session_wall_seconds']/3600,inference_pipeline_hours=evaluation['inference_pipeline_seconds']/3600,process_peak_gib=result['resumed_sessions_sampled_process_peak_mib']/1024,training=training,evaluation=evaluation)),flush=True)
