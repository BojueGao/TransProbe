"""Optional no-lock Linux stage wrapper; unchanged model code, cumulative 24h budget.

Without --execute this prints a plan only. Resource records belong to a NEW run;
historical completed receipts are kept under evidence/, never used as skip markers.
"""
import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
JOBS={
    'preflight':('preflight.py',[]),
    'base':('train.py',['--stage','base']),
    'static':('train.py',['--stage','static']),
    'detection':('train.py',['--stage','detection']),
    'replay_check':('audit/replay_check.py',[]),
    'controls':('train.py',['--stage','controls']),
    'evaluate':('evaluate.py',[]),
    'report':('report.py',[]),
    'benchmark':('tools/benchmark.py',[]),
}

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    tmp.replace(path)

def process_identity(pid):
    try:
        raw=(Path('/proc')/str(pid)/'stat').read_text()
        fields=raw[raw.rfind(')')+2:].split()
        return fields[19] if fields[0]!='Z' else None
    except (FileNotFoundError,ProcessLookupError):
        return None

def stop_child(process):
    # The wrapper creates this private process group; never signals other jobs.
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        os.killpg(process.pid,signal.SIGCONT)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=JOBS)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    cfg=read(ROOT/'execution_policy.json')
    entry,args=JOBS[a.stage]
    print(json.dumps(dict(stage=a.stage,entry=entry,args=args,execute=a.execute,
        physical_gpu=0,gpu_uuid=cfg['gpu_uuid'],shared_lock=False,budget_hours=24),indent=2),flush=True)
    if not a.execute:
        return
    if sys.platform!='linux':
        p.error('Execution and GPU resource sampling require Linux')
    os.environ['CUDA_VISIBLE_DEVICES']=cfg['gpu_uuid']
    os.environ['TRANSPROBE_DISABLE_SOURCE_CACHE']='1'
    os.environ['TRANSPROBE_DISABLE_TARGET_CACHE']='1'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    assert cfg['physical_gpu_index']==0
    spec=importlib.util.spec_from_file_location('gpu_resources',ROOT/'audit/gpu_resources.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gpu=mod.query(cfg['gpu_uuid'],'gpu','index,uuid,name,memory.used,memory.total')[0]
    assert int(gpu[0])==0 and gpu[1]==cfg['gpu_uuid']
    print(json.dumps(dict(gpu_before_start=gpu)),flush=True)
    ledger_path=ROOT/'audit/portable_budget.json'
    ledger=read(ledger_path) if ledger_path.exists() else dict(limit_seconds=86400,records=[])
    assert ledger['limit_seconds']==86400
    for record in ledger['records']:
        if not record.get('finished'):
            for key in ['wrapper','child']:
                ident=record.get(key,{})
                if ident and ident['start_ticks'] and process_identity(ident['pid'])==ident['start_ticks']:
                    raise RuntimeError('A stage from this same run is still alive; do not duplicate it')
            # Conservatively charge an unclean interruption up to this restart.
            # This avoids silently resetting the budget if the wrapper was killed.
            record.update(finished=True,unclean_interruption=True,
                charged_seconds=max(record.get('charged_seconds',0),time.time()-record['started_epoch']))
    used=sum(r.get('charged_seconds',0) for r in ledger['records'])
    write(ledger_path,ledger)
    remaining=86400-used
    if remaining<=0:
        raise RuntimeError('This independent run has exhausted its cumulative 24h budget')
    session=f'portable_{len(ledger["records"])+1:03d}_{a.stage}'
    started=time.time()
    record=dict(session=session,stage=a.stage,started_epoch=started,finished=False,
        wrapper=dict(pid=os.getpid(),start_ticks=process_identity(os.getpid())),
        child={},charged_seconds=0,physical_gpu=0,gpu_uuid=cfg['gpu_uuid'],sampled_peak_mib=0)
    ledger['records'].append(record)
    write(ledger_path,ledger)
    log=ROOT/'audit'/f'{session}.log'
    resources=ROOT/'audit/resources'/session
    resources.mkdir(parents=True,exist_ok=False)
    process=None
    try:
        with log.open('w',buffering=1) as output,(resources/'samples.jsonl').open('w',buffering=1) as samples:
            process=subprocess.Popen([sys.executable,'-u',str(ROOT/'audit/measure_entry.py'),
                session,a.stage,entry,*args],cwd=ROOT,env=os.environ.copy(),
                stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            record['child']=dict(pid=process.pid,start_ticks=process_identity(process.pid))
            write(ledger_path,ledger)
            while True:
                observation=mod.sample(cfg['gpu_uuid'],process.pid)
                samples.write(json.dumps(observation)+'\n')
                record['sampled_peak_mib']=max(record['sampled_peak_mib'],observation['own_process_memory_mib'])
                record['charged_seconds']=time.time()-started
                write(ledger_path,ledger)
                if process.poll() is not None:
                    break
                if record['charged_seconds']>=remaining:
                    record['budget_exhausted']=True
                    stop_child(process)
                    break
                try:
                    process.wait(timeout=min(5,max(.1,remaining-record['charged_seconds'])))
                except subprocess.TimeoutExpired:
                    pass
            record['returncode']=process.returncode
    except BaseException as exc:
        record['error']=repr(exc)
        if process is not None:
            stop_child(process)
        raise
    finally:
        record.update(finished=True,charged_seconds=time.time()-started,ended_epoch=time.time())
        allocator=resources/f'{a.stage}_allocator.json'
        if allocator.exists():
            record['allocator']=read(allocator)
        write(ledger_path,ledger)
        write(resources/'stage_summary.json',record)
        print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
    if record.get('returncode')!=0 or record.get('budget_exhausted'):
        raise SystemExit(record.get('returncode') or 1)

if __name__=='__main__':
    main()
