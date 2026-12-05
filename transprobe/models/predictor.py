"""Label-free final prediction. Detection sees full images only."""
import torch
from transprobe.common import ARMS,NAMES,config,setup
from transprobe.models.encoder import Encoder,read_base,read_static
from transprobe.models.localization import BaseModel,StaticModel,localization
from transprobe.training.replay_train import load_frozen
from transprobe.models.detection import DetectionModel,read_detection
from transprobe.models.window_features import WindowFeatures,shared_anchor
from transprobe.models.window_head import WindowHead
from transprobe.tensor_ops import resize

class Predictor:
    def __init__(self,categories):
        setup();self.base=load_frozen('base',BaseModel());self.static=load_frozen('static',StaticModel())
        self.detector=load_frozen('detection',DetectionModel())
        self.heads={n:load_frozen('controls',WindowHead(n),n) for n in ARMS}
        self.encoder=Encoder(categories);self.windows=WindowFeatures()

    @torch.no_grad()
    def __call__(self,images,categories,arms=None,include_detection=True,wrong=None):
        arms=NAMES if arms is None else arms;assert all(n in NAMES for n in arms)
        pixel=bool(arms);need_window=any(n!='global_static' for n in arms)
        f,i,text,g=self.encoder(images,categories,intervene=need_window,return_global=True)
        out=read_base(self.base,f,text);scores={'legacy':out['image_logits']};maps={}
        if include_detection:
            det=read_detection(self.detector,g,f,text)
            scores.update(global_local=det['image_logits'],local=det['local_logits']);scores['global']=det['global_logits']
        if not pixel:return scores,maps
        full=localization(out['base_patch'],read_static(self.static,f,text,out['base_patch']),size=518)
        if 'global_static' in arms:maps['global_static']=full
        if need_window:
            pieces={name:[] for name in arms if name!='global_static'}
            for start in range(0,len(f),config()['control_micro_batch']):
                stop=min(start+config()['control_micro_batch'],len(f))
                evidence=self.windows(images[start:stop],f[start:stop],i[start:stop],text[start:stop],self.base)
                anchor=shared_anchor(full[start:stop],evidence['window_patch'])
                for name in pieces:
                    value=anchor if name=='window_anchor' else anchor+resize(self.heads[name](evidence['f'],evidence['i'],wrong=wrong),518)
                    pieces[name].append(value)
                del evidence
            maps.update({name:torch.cat(values) for name,values in pieces.items()})
        return scores,maps
