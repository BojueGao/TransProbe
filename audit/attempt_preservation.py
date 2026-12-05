"""Seal or verify the complete pre-target r0 attempt without loading its weights."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from transprobe.common import sha,read_json,atomic_json
attempt=root.parent/'v33_attempts/r0_centered_content_20261203'
assert attempt.is_dir() and not (attempt/'results/raw').exists()
amendment=read_json(attempt/'audit/fairness_amendment.json')
files={str(p.relative_to(attempt)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(attempt.rglob('*')) if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts}
assert any(name.endswith('.pt') for name in files),'Expected preserved partial training checkpoints'
record=dict(attempt=str(attempt),files=files,amendment=amendment,no_targets_evaluated=True)
path=root/'audit/r0_attempt_preservation.json'
if path.exists():assert record==read_json(path),'Archived r0 attempt changed'
else:atomic_json(path,record)
print(json.dumps(dict(passed=True,files=len(files),checkpoints=sum(n.endswith('.pt') for n in files),archived_attempt=str(attempt))))
