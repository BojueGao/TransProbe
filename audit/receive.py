"""Verify a completed remote archive and extract only inside this v33 folder."""
import hashlib,json,shutil,tarfile
from pathlib import Path,PurePosixPath
root=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
artifacts=root/'artifacts';receipt=json.loads((artifacts/'delivery_remote.json').read_text(encoding='utf8'))
archive=artifacts/Path(receipt['archive']).name
assert archive.stat().st_size==receipt['bytes'] and sha(archive)==receipt['sha256']
def destination(name):
    relative=PurePosixPath(name)
    assert not relative.is_absolute() and '..' not in relative.parts and ':' not in name
    out=root.joinpath(*relative.parts).resolve();assert out.is_relative_to(root.resolve())
    return out
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers();assert len({m.name for m in members})==len(members)
    assert all(m.isfile() for m in members)
    manifest=json.load(tar.extractfile('artifacts/delivery_manifest.json'));files=manifest['files']
    assert len(members)==len(files)+1
    for member in members:
        destination(member.name)
        if member.name=='artifacts/delivery_manifest.json':continue
        h=hashlib.sha256()
        with tar.extractfile(member) as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
        assert h.hexdigest()==files[member.name]['sha256'] and member.size==files[member.name]['bytes']
with tarfile.open(archive,'r:gz') as tar:
    for member in tar:
        out=destination(member.name);out.parent.mkdir(parents=True,exist_ok=True)
        expected=files.get(member.name)
        if expected and out.is_file() and out.stat().st_size==expected['bytes'] and sha(out)==expected['sha256']:continue
        temp=out.with_name(out.name+'.receive-tmp')
        with tar.extractfile(member) as src,temp.open('wb') as dst:shutil.copyfileobj(src,dst)
        temp.replace(out)
for relative,record in files.items():
    path=destination(relative)
    assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256']
completion=json.loads((root/'audit/completion_verification.json').read_text(encoding='utf8'));assert completion['complete']
for stage in ['base','static','controls','detection']:
    cfg=json.loads((root/f'runs/{stage}/config.json').read_text(encoding='utf8'))
    for relative,digest in cfg['code_sha256'].items():assert sha(root/relative)==digest
result=dict(complete=True,archive=str(archive),archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],
    archived_files_verified=len(files),extracted_files_verified=len(files),
    extraction_confined_to=str(root),remote_completion_verification=completion,
    frozen_training_code_hashes_verified=True)
(artifacts/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(result,ensure_ascii=False),flush=True)
