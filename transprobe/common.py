import hashlib, json, os, random
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
TARGETS = ['HeadCT','BrainMRI','Br35H','MVTec','MPDD','BTAD','SDD','DTD-S','ISIC','ColonDB','ClinicDB','Kvasir','TN3K','DAGM']
ARMS = ['A_static','B_intervened','C_concat','D_response','E_direction']
NAMES = ['global_static','window_anchor',*ARMS]
DETECTORS = ['legacy','global','local','global_local']

def read_json(path): return json.loads(Path(path).read_text(encoding='utf8'))
def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)
write_json=atomic_json
def checkpoint(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024*1024),b''):h.update(data)
    return h.hexdigest()
def code_hashes():
    """Record the entry points and implementation modules for resume checks."""
    paths = [*ROOT.glob("*.py"), *(ROOT / "transprobe").rglob("*.py")]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def tensor_sha(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def config(): return read_json(ROOT/'configs/protocol.json')
def setup(seed=0):
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    allowed=config()['gpu_uuids_allowed']
    assert visible in allowed, ('Use an explicitly allowed physical GPU UUID',visible)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.70,0)
def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
