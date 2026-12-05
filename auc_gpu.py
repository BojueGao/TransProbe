"""Exact integer pair-count AUROC on GPU, with every float32 score bit retained."""
import numpy as np,torch
def codes(values):
    bits=values.view(torch.int32).to(torch.int64)&0xffffffff
    bits=torch.where(values==0,0,bits)
    return torch.where((bits&0x80000000)!=0,(~bits)&0xffffffff,bits^0x80000000)
@torch.no_grad()
def pixel_auroc(masks,maps):
    values=np.asarray(maps,dtype=np.float32).ravel();truth=np.asarray(masks,dtype=bool).ravel();chunk=4_000_000
    assert np.isfinite(values).all() and truth.any() and not truth.all()
    counts=torch.zeros(65536,device='cuda',dtype=torch.int64)
    for start in range(0,len(values),chunk):
        v=torch.from_numpy(values[start:start+chunk]).cuda();code=codes(v);counts+=torch.bincount(code>>16,minlength=65536)
    active=counts>0;prefix=active.to(torch.int64).cumsum(0)-1;bins=int(active.sum())*65536
    if bins>536_870_912:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(truth,values))
    positive=torch.zeros(bins,device='cuda',dtype=torch.int64);negative=torch.zeros_like(positive)
    for start in range(0,len(values),chunk):
        v=torch.from_numpy(values[start:start+chunk]).cuda();y=torch.from_numpy(truth[start:start+chunk]).cuda();code=codes(v)
        index=prefix[code>>16]*65536+(code&65535)
        positive+=torch.bincount(index[y],minlength=bins)
        negative+=torch.bincount(index[~y],minlength=bins)
    below=0;total_positive=0;numerator_twice=0
    for start in range(0,bins,1_000_000):
        p=positive[start:start+1_000_000];n=negative[start:start+1_000_000];prior=n.cumsum(0)-n+below
        numerator_twice+=int((p*(2*prior+n)).sum());below+=int(n.sum());total_positive+=int(p.sum())
    return numerator_twice/(2*total_positive*below)
