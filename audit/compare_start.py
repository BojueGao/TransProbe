import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def rows(path):
    output=[]
    with path.open() as stream:
        for line in stream:
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r.get('phase')=='training':output.append(r)
            if len(output)==5:break
    return output
records={}
for stage in ['base','static','detection']:
    path=root/f'audit/train_{stage}.log'
    if not path.exists():continue
    a=rows(path);b=rows(root.parent/f'v32/audit/train_{stage}.log')
    checks=[]
    for x,y in zip(a,b):
        assert x['epoch']==y['epoch'] and x['step']==y['step'] and x['images']==y['images']
        assert x['terms']==y['terms'],(stage,x['step'],x['terms'],y['terms'])
        checks.append(x['step'])
    records[stage]=checks
print(json.dumps(dict(first_source_training_terms_exactly_match_v32=records)))
