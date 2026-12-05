"""The two unsaved batches must replay exactly after loading optimizer and RNG."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1];found={21:[],22:[]}
for line in (root/'audit/train_base.log').read_text().splitlines():
    try:r=json.loads(line)
    except json.JSONDecodeError:continue
    if r.get('phase')=='training' and r.get('epoch')==8 and r.get('step') in found:found[r['step']].append(r)
for step,rows in found.items():
    assert len(rows)==2,(step,len(rows))
    assert rows[0]['terms']==rows[1]['terms'],(step,'Loss/gradient mismatch after resume')
record=dict(passed=True,epoch=8,repeated_steps=[21,22],all_loss_and_gradient_terms_bit_exact=True,optimizer_and_rng_recovery_confirmed=True)
(root/'audit/resume_numerical_verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
