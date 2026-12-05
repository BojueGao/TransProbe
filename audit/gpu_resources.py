"""Sample only this controller's process group; whole-device use is separate."""
import csv,io,json,os,subprocess,time
from pathlib import Path
def read_process(pid):
    try:
        raw=(Path('/proc')/str(pid)/'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
        return dict(pid=int(pid),state=fields[0],pgid=int(fields[2]))
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None
def owned_pids(pgid):
    found=set()
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            p=read_process(path.name)
            if p and p['pgid']==pgid:found.add(p['pid'])
    return found
def query(uuid,kind,fields):
    result=subprocess.run(['nvidia-smi','-i',uuid,'--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15,check=True)
    return [[x.strip() for x in row] for row in csv.reader(io.StringIO(result.stdout)) if row]
def sample(uuid,pgid):
    members=owned_pids(pgid);apps=query(uuid,'compute-apps','pid,used_memory');owned=[];other=[]
    for values in apps:
        if len(values)!=2:continue
        pid,memory=values
        if not pid.isdigit():continue
        row=dict(pid=int(pid),used_mib=float(memory))
        (owned if int(pid) in members else other).append(row)
    gpu=query(uuid,'gpu','index,uuid,name,memory.used,memory.total,utilization.gpu')[0]
    assert int(gpu[0])==0 and gpu[1]==uuid,gpu
    return dict(time=time.time(),physical_gpu=0,gpu_uuid=uuid,gpu_name=gpu[2],own_process_memory_mib=sum(x['used_mib'] for x in owned),own_gpu_pids=[x['pid'] for x in owned],other_process_memory_mib=sum(x['used_mib'] for x in other),device_used_mib=float(gpu[3]),device_total_mib=float(gpu[4]),device_gpu_utilization_percent=float(gpu[5]))
