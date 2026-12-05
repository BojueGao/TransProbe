"""Execute unchanged scientific code and record its CUDA allocator peaks."""
import json,os,runpy,sys,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parents[1]
session,phase,entry,*args=sys.argv[1:]
target=(root/entry).resolve();assert target.is_relative_to(root) and target.is_file()
sys.path.insert(0,str(root));sys.path.insert(0,str(target.parent))
sys.argv=[str(target),*args];started=time.time();ok=False
try:
    runpy.run_path(str(target),run_name='__main__');ok=True
finally:
    torch=sys.modules.get('torch');allocated=reserved=None
    if torch is not None and torch.cuda.is_initialized():
        allocated=torch.cuda.max_memory_allocated()/2**20;reserved=torch.cuda.max_memory_reserved()/2**20
    result=dict(session=session,phase=phase,entry=entry,args=args,success=ok,started_epoch=started,ended_epoch=time.time(),wall_seconds=time.time()-started,pid=os.getpid(),gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),torch_peak_allocated_mib=allocated,torch_peak_reserved_mib=reserved,time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'))
    out=root/'audit/resources'/session/(phase+'_allocator.json');out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(out)
    print(json.dumps(dict(resource_allocator=result)),flush=True)
