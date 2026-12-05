"""No-lock controller for the authorized GPU0 continuation and evidence jobs."""
import json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import atomic_json,read_json,sha,config
from gpu_resources import sample

def main():
    session=sys.argv[1];policy=read_json(root/'configs/execution_policy.json');uuid=policy['gpu_uuid']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==uuid and policy['physical_gpu_index']==0
    assert not policy['shared_gpu_lock'] and not policy['file_locks_in_active_controller']
    assert os.getpgrp()==os.getpid()
    seal=read_json(root/'audit/input_provenance.json')
    assert sha(root/'configs/protocol.json')==seal['protocol_sha256'] and sha(root/'configs/analysis_plan.json')==seal['analysis_plan_sha256']
    for name,digest in seal['root_code'].items():assert sha(root/name)==digest
    check=read_json(root/'audit/preflight.json');assert check['all_checks_passed'] and check['protocol_sha256']==seal['protocol_sha256']
    resource_dir=root/'audit/resources'/session;resource_dir.mkdir(parents=True,exist_ok=True)
    assert not (resource_dir/'session.json').exists()
    session_start=time.time();records=[];pid=os.getpid();(root/'pipeline.pid').write_text(str(pid))
    jobs=[('train_'+s,'train.py',['--stage',s],root/f'runs/{s}/complete.json') for s in config()['stages']]
    jobs.insert(3,('replay_check','audit/replay_check.py',[],root/'audit/v32_replay_verified.json'))
    jobs += [('evaluation','evaluate.py',[],root/'audit/evaluation_complete.json'),('report','transprobe/metrics/report.py',[],root/'results/comparison.json'),('verification','audit/verify.py',[],root/'audit/completion_verification.json'),
        ('inference_verification','audit/check_prediction.py',[],root/'audit/inference_verification.json'),('latency','tools/benchmark.py',[],root/'audit/final_latency.json'),
        ('source_diagnostic','tools/diagnose_source.py',[],root/'results/source_diagnostic/diagnostic.json'),('preservation','audit/verify_preservation.py',[],root/'audit/input_preservation_final.json'),
        ('attempt_preservation','audit/attempt_preservation.py',[],None),('response_diagnostic','audit/check_response.py',[],root/'results/response_diagnostic.json'),('analysis','audit/analyze.py',[],root/'results/scientific_summary.json')]
    for phase,entry,args,output in jobs:
        if phase=='analysis':atomic_json(root/'audit/post_status.json',dict(phase='complete',pid=pid,time=time.time(),controller='audit/run_gpu0.py',session=session))
        if output is not None and output.is_file():
            records.append(dict(phase=phase,skipped_existing_output=True,output=str(output)));continue
        started=time.time();atomic_json(root/'pipeline_status.json',dict(phase=phase,pid=pid,session=session,time=started,physical_gpu=0,gpu_uuid=uuid,shared_gpu_lock=False))
        if phase not in ['train_base','train_static','train_detection','train_controls','replay_check','evaluation','report','verification']:
            atomic_json(root/'audit/post_status.json',dict(phase=phase,pid=pid,time=started,session=session)) if phase!='analysis' else None
        peaks=dict(own_process_memory_mib=0.,device_used_mib=0.,other_process_memory_mib=0.);samples=errors=0
        with (root/f'audit/{phase}.log').open('a',buffering=1) as log, (resource_dir/(phase+'_samples.jsonl')).open('a',buffering=1) as observations:
            process=subprocess.Popen([sys.executable,'-u',str(root/'audit/measure_entry.py'),session,phase,entry,*args],cwd=root,stdout=log,stderr=subprocess.STDOUT)
            while True:
                try:
                    obs=sample(uuid,pid);samples+=1
                    for key in peaks:peaks[key]=max(peaks[key],obs[key])
                    observations.write(json.dumps(obs)+'\n')
                    atomic_json(root/'audit/current_resources.json',dict(session=session,phase=phase,elapsed_seconds=time.time()-started,samples=samples,sampling_errors=errors,sampled_peaks_mib=peaks,latest=obs))
                except Exception as exc:
                    errors+=1;observations.write(json.dumps(dict(time=time.time(),telemetry_error=str(exc)))+'\n')
                if process.poll() is not None:break
                try:process.wait(timeout=policy['telemetry_sampling_seconds'])
                except subprocess.TimeoutExpired:pass
        record=dict(phase=phase,entry=entry,args=args,started_epoch=started,ended_epoch=time.time(),wall_seconds=time.time()-started,returncode=process.returncode,sampling_interval_seconds=policy['telemetry_sampling_seconds'],samples=samples,sampling_errors=errors,sampled_peaks_mib=peaks,physical_gpu=0,gpu_uuid=uuid,whole_device_peak_includes_other_jobs=True)
        allocator=resource_dir/(phase+'_allocator.json')
        if allocator.exists():record['allocator']=read_json(allocator)
        records.append(record);atomic_json(resource_dir/(phase+'.json'),record)
        atomic_json(resource_dir/'session.json',dict(session=session,physical_gpu=0,gpu_uuid=uuid,gpu_name=policy['gpu_name'],shared_gpu_lock=False,started_epoch=session_start,updated_epoch=time.time(),wall_seconds=time.time()-session_start,records=records,completed=False))
        if process.returncode:
            atomic_json(root/'pipeline_status.json',dict(phase='failed',step=phase,pid=pid,session=session,time=time.time(),returncode=process.returncode));raise SystemExit(process.returncode)
    atomic_json(resource_dir/'session.json',dict(session=session,physical_gpu=0,gpu_uuid=uuid,gpu_name=policy['gpu_name'],shared_gpu_lock=False,started_epoch=session_start,ended_epoch=time.time(),wall_seconds=time.time()-session_start,records=records,completed=True))
    atomic_json(root/'pipeline_status.json',dict(phase='complete',pid=pid,session=session,time=time.time(),physical_gpu=0,gpu_uuid=uuid,resource_report=str(resource_dir/'session.json')))

if __name__=='__main__':main()
