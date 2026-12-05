import os,subprocess,sys,time,fcntl
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transprobe.common import ROOT,config,read_json,atomic_json,sha

def main():
    lock=open(ROOT/'pipeline.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in config()['gpu_uuids_allowed']
    (ROOT/'audit').mkdir(exist_ok=True);(ROOT/'pipeline.pid').write_text(str(os.getpid()))
    checks=read_json(ROOT/'audit/preflight.json');assert checks['all_checks_passed'] and checks['protocol_sha256']==sha(ROOT/'configs/protocol.json')
    seal=read_json(ROOT/'audit/input_provenance.json')
    assert seal['protocol_sha256']==sha(ROOT/'configs/protocol.json') and seal['analysis_plan_sha256']==sha(ROOT/'configs/analysis_plan.json')
    for name,digest in seal['root_code'].items():assert sha(ROOT/name)==digest
    commands=[('train_'+stage,['train.py','--stage',stage]) for stage in config()['stages']]
    commands.insert(3,('replay_check',['audit/replay_check.py']))
    commands += [('evaluation',['evaluate.py']),('report',['-m','transprobe.metrics.report']),('verification',['audit/verify.py'])]
    for name,args in commands:
        atomic_json(ROOT/'pipeline_status.json',dict(phase=name,pid=os.getpid(),time=time.time()))
        with (ROOT/f'audit/{name}.log').open('a',buffering=1) as log:
            result=subprocess.run([sys.executable,'-u',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            atomic_json(ROOT/'pipeline_status.json',dict(phase='failed',step=name,returncode=result.returncode,time=time.time()))
            raise SystemExit(result.returncode)
    atomic_json(ROOT/'pipeline_status.json',dict(phase='complete',time=time.time()))

if __name__=='__main__':main()
