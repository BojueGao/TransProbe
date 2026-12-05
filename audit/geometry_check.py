"""Check both x/y coordinate mappings with the exact deployed stitching code."""
import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import torch
from torch.nn import functional as F
from transprobe.common import setup,atomic_json,sha
from transprobe.models.window_features import WindowFeatures
from transprobe.tensor_ops import resize
setup()
class Reader:
    def __call__(self,x):
        values=resize(x[:,:2],32).flatten(2).transpose(1,2)
        value=F.pad(values,(0,766))[:,None].expand(-1,4,-1,-1)
        return dict(native=value,intervened=value)
class Base:
    def __init__(self,axis):self.axis=axis
    def __call__(self,f,t):return dict(base_patch=f[:,0,:,self.axis])
axis=(torch.arange(518,dtype=torch.float32)+.5)/518
x=torch.zeros(1,3,518,518);x[:,0]=axis[None,:];x[:,1]=axis[:,None]
feature=torch.zeros(1,4,1369,768,device='cuda',dtype=torch.float16)
fake=object.__new__(WindowFeatures);fake.reader=Reader();errors={}
for channel in [0,1]:
    out=fake(x,feature,feature,None,Base(channel));expected=resize(x[:,channel:channel+1].cuda(),74)
    error=float((out['window_patch']-expected).abs().max());assert error<.02
    errors[str(channel)]=error;assert out['coverage_min']>0
result=dict(passed=True,axis_errors=errors,all_pixels_covered=True,protocol_sha256=sha(root/'configs/protocol.json'))
atomic_json(root/'audit/geometry_verification.json',result);print(json.dumps(result))
