"""Configure dataset roots / public CLIP only; never loads or trains a model."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def configure(mapping_path, apply):
    mapping = read(Path(mapping_path))
    originals = sorted((ROOT/'configs/original_manifests').glob('*.json'))
    names = {p.stem for p in originals}
    if set(mapping) != names:
        raise ValueError(f'Data roots must contain exactly: {sorted(names)}')
    if apply and any((ROOT/'runs').glob('*/config.json')):
        raise RuntimeError('Training has started; do not change manifests in this run directory')
    changes = []
    for path in originals:
        value = mapping[path.stem]
        root = PurePosixPath(value) if value.startswith('/') else Path(value).expanduser()
        if not root.is_absolute():
            raise ValueError(f'Use an absolute data root for {path.stem}: {root}')
        data = read(path)
        if 'root' in data:
            data['root'] = str(root)
        for row in data['all']:
            row['root'] = str(root)
        current = ROOT/'manifests'/path.name
        changes.append(dict(dataset=path.stem, root=str(root), rows=len(data['all'])))
        if apply:
            # Preserve the exact original bytes when no path changes are needed.
            if data == read(path):
                shutil.copyfile(path, current)
            else:
                current.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(applied=apply, datasets=changes),ensure_ascii=False,indent=2))

def check_data():
    missing = []
    checked = set()
    counts = {}
    for path in sorted((ROOT/'manifests').glob('*.json')):
        data = read(path)
        lookup = {r['id']:r for r in data['all']}
        rows = data['all'] if path.stem == 'VisA' else [lookup[k] for k in data['test']]
        counts[path.stem] = len(rows)
        for row in rows:
            for field in ['image_path','mask_path']:
                if row.get(field):
                    p = Path(row['root'])/row[field]
                    if str(p) not in checked:
                        checked.add(str(p))
                        if not p.is_file():
                            missing.append(str(p))
    print(json.dumps(dict(dataset_images=counts, files_checked=len(checked),
                         missing_count=len(missing), missing_examples=missing[:20]),indent=2))
    if missing:
        raise SystemExit(1)

def install_clip(source, link):
    cfg = read(ROOT/'configs/public_clip.json')
    source = Path(source).expanduser().resolve(strict=True)
    if sha(source) != cfg['sha256']:
        raise ValueError('Not the recorded public CLIP checkpoint: SHA256 mismatch')
    target = ROOT/cfg['destination']
    if target.exists():
        if sha(target) != cfg['sha256']:
            raise RuntimeError('Refuse to overwrite an existing different checkpoint')
    elif link:
        target.symlink_to(source)
    else:
        shutil.copyfile(source,target)
    print(json.dumps(dict(public_clip=str(target),sha256=sha(target),link=target.is_symlink())))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-roots',help='JSON mapping for all 15 datasets')
    p.add_argument('--apply',action='store_true',help='Apply dataset-root changes; otherwise print only')
    p.add_argument('--check-data',action='store_true',help='Check source/all and target/test file existence')
    p.add_argument('--clip',help='Path to the public OpenAI CLIP checkpoint (not a task checkpoint)')
    p.add_argument('--link',action='store_true',help='Symlink public checkpoint instead of copying')
    a=p.parse_args()
    if a.apply and not a.data_roots:
        p.error('--apply requires --data-roots')
    if a.link and not a.clip:
        p.error('--link requires --clip')
    if not any([a.data_roots,a.check_data,a.clip]):
        p.print_help()
        return
    if a.data_roots:
        configure(a.data_roots,a.apply)
    if a.clip:
        install_clip(a.clip,a.link)
    if a.check_data:
        check_data()

if __name__=='__main__':
    main()
