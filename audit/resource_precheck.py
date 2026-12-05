"""Check resource reporting and preserved inputs without training or loading CUDA."""
import json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from gpu_resources import sample
from transprobe.common import read_json,sha,atomic_json
policy=read_json(root/'configs/execution_policy.json');record=sample(policy['gpu_uuid'],os.getpgrp())
assert record['physical_gpu']==0 and record['own_process_memory_mib']==0,record
seal=read_json(root/'audit/input_provenance.json')
for name,digest in seal['root_code'].items():assert sha(root/name)==digest,name
assert sha(root/'configs/protocol.json')==seal['protocol_sha256']
stop=read_json(root/'audit/user_stop.json')
for name,digest in stop['new_checkpoint_hashes_unchanged'].items():assert sha(name)==digest
record.update(passed=True,training_code_and_model_protocol_unchanged=True,checkpoint_hashes_verified=True,lock_free_active_entry='audit/run_gpu0.py',telemetry_owned_pid_filter_checked=True)
atomic_json(root/'audit/resource_precheck.json',record);print(json.dumps(record),flush=True)
