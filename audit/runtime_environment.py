import importlib.metadata as metadata,json,platform,sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1]
packages={}
for name in ['torch','torchvision','numpy','scipy','scikit-learn','Pillow','timm','ftfy','regex']:
    try:packages[name]=metadata.version(name)
    except metadata.PackageNotFoundError:packages[name]=None
result=dict(python=sys.version,platform=platform.platform(),packages=packages,cuda_build=torch.version.cuda,cudnn=torch.backends.cudnn.version())
(root/'audit/runtime_environment.json').write_text(json.dumps(result,indent=2));print(result)
