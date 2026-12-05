"""Read-only byte integrity and source/target image-identity audit."""
import hashlib,json,os,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.nice(10)
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
started=time.time();source=read(Path.home()/'.cache/transprobe_v29_source/complete.json')
targets=read(Path.home()/'.cache/transprobe_v29_targets/complete.json')
count=0;size=0;source_hashes={};target_hashes={}
for entry in source['files']:
    p=Path(source['cached_root'])/entry['relative_path']
    assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],p
    source_hashes[entry['relative_path']]=entry['sha256'];count+=1;size+=entry['bytes']
for entry in targets['files']:
    p=Path(entry['cached'])
    assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],p
    target_hashes[entry['original']]=entry['sha256'];count+=1;size+=entry['bytes']
source_rows=read(root/'manifests/VisA.json')['all'];source_images={source_hashes[r['image_path']] for r in source_rows}
manifest_hashes={};overlap=[];target_counts={}
for path in sorted((root/'manifests').glob('*.json')):
    manifest_hashes[path.name]=sha(path)
    assert sha(root.parent/'v28/manifests'/path.name)==manifest_hashes[path.name]
    if path.stem=='VisA':continue
    m=read(path);lookup={r['id']:r for r in m['all']};rows=[lookup[i] for i in m['test']]
    target_counts[path.stem]=len(rows)
    for r in rows:
        key=str(Path(r['root'])/r['image_path']);digest=target_hashes[key]
        if digest in source_images:overlap.append(dict(dataset=path.stem,id=r['id'],sha256=digest))
assert not overlap,overlap
result=dict(cached_files_checked=count,cached_bytes_checked=size,all_file_sha256_passed=True,
    source_images=len(source_rows),target_images=sum(target_counts.values()),target_counts=target_counts,
    source_target_exact_image_byte_overlap=overlap,manifest_sha256=manifest_hashes,
    manifests_identical_to_v28=True,seconds=time.time()-started)
(root/'audit/data_integrity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
