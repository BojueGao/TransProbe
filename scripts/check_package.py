"""CPU-only package/source validation; optional installed-dependency checks."""
import argparse
import ast
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',action='store_true',help='Also check installed versions and core imports; no CUDA allocation')
    p.add_argument('--weights',action='store_true',help='Also require the public CLIP checkpoint')
    a=p.parse_args()
    source=json.loads((ROOT/'provenance/SOURCE_PROVENANCE.json').read_text(encoding='utf8'))
    errors=[]
    for rel,record in source['copied_files'].items():
        path=ROOT/rel
        if rel.startswith('manifests/'):
            # Setup may change roots, but no IDs, ordering, labels or split membership.
            orig=json.loads((ROOT/'configs/original_manifests'/path.name).read_text(encoding='utf8'))
            new=json.loads(path.read_text(encoding='utf8'))
            for obj in [orig,new]:
                obj.pop('root',None)
                for row in obj['all']:
                    row.pop('root',None)
            if orig != new:
                errors.append(f'Manifest semantics changed: {rel}')
        elif not path.is_file() or digest(path)!=record.get('repository_sha256', record['sha256']):
            errors.append(f'Source hash mismatch: {rel}')
    py=list(ROOT.rglob('*.py'))
    for path in py:
        if '.venv' not in path.parts:
            ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
    cfg=json.loads((ROOT/'configs/protocol.json').read_text(encoding='utf8'))
    assert cfg['engineering_revision']=='r1' and cfg['seed']==0 and not cfg['validation']
    assert cfg['source_count']==10821 and cfg['epochs_per_stage']==10
    versions={}
    if a.runtime:
        runtime=json.loads((ROOT/'environment/runtime_experiment.json').read_text(encoding='utf8'))
        for name,expected in runtime['packages'].items():
            try:
                actual=metadata.version(name)
            except metadata.PackageNotFoundError:
                actual=None
            versions[name]=dict(expected=expected,actual=actual)
            if actual!=expected:
                errors.append(f'Environment mismatch: {name}: {actual} != {expected}')
        # Imports only, no model/weights/torch.cuda initialization.
        import torch, torchvision, scipy, sklearn, PIL, ftfy, regex, tifffile, pkg_resources
    if a.weights:
        public=json.loads((ROOT/'configs/public_clip.json').read_text(encoding='utf8'))
        path=ROOT/public['destination']
        if not path.is_file() or digest(path)!=public['sha256']:
            errors.append('Public CLIP is missing or has a different SHA256')
    print(json.dumps(dict(passed=not errors,version='v33 r1',python_sources=len(py),
                         copied_files=len(source['copied_files']),versions=versions,errors=errors),ensure_ascii=False,indent=2))
    if errors:
        raise SystemExit(1)

if __name__=='__main__':
    main()
