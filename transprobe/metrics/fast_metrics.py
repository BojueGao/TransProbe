"""Exact AUROC from float32 score counts; legacy PRO definition is unchanged."""
import time,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from transprobe.metrics.core import pro_pair,category_metrics as reference_metrics

def ordered_codes(values):
    values=np.asarray(values,dtype=np.float32)
    bits=np.where(values==0,np.uint32(0),values.view(np.uint32))
    return np.where(bits & np.uint32(0x80000000),~bits,bits ^ np.uint32(0x80000000))

def pixel_auroc(masks,maps):
    low=int(ordered_codes(np.array([maps.min()],dtype=np.float32))[0]);high=int(ordered_codes(np.array([maps.max()],dtype=np.float32))[0])
    bins=high-low+1
    # Fallback has exactly the same semantics for unusually wide score ranges.
    if bins>8_000_000:
        from transprobe.metrics.auc_gpu import pixel_auroc as exact_gpu_auc
        return exact_gpu_auc(masks,maps)
    positives=np.zeros(bins,dtype=np.int64);negatives=np.zeros(bins,dtype=np.int64)
    for start in range(0,len(maps),16):
        codes=(ordered_codes(maps[start:start+16])-np.uint32(low)).ravel().astype(np.int64)
        truth=masks[start:start+16].ravel()
        positives+=np.bincount(codes[truth],minlength=bins)
        negatives+=np.bincount(codes[~truth],minlength=bins)
    below=np.cumsum(negatives,dtype=np.float64)-negatives
    return float(np.dot(positives.astype(np.float64),below+.5*negatives)/(int(positives.sum())*int(negatives.sum())))

def category_metrics(labels,image_scores,masks,maps,verify=False):
    result={};started=time.perf_counter()
    if len(set(labels))==2:
        result['I_AUROC']=100*roc_auc_score(labels,image_scores);result['I_AP']=100*average_precision_score(labels,image_scores)
    if masks is None:return result
    masks=np.asarray(masks,dtype=bool);maps=np.asarray(maps,dtype=np.float32)
    assert masks.shape==maps.shape and np.isfinite(maps).all()
    if masks.any() and not masks.all():
        result['P_AUROC']=100*pixel_auroc(masks,maps)
        corrected,legacy=pro_pair(masks,maps);result.update(PRO=100*corrected,PRO_legacy=100*legacy)
    elapsed=time.perf_counter()-started
    if verify:
        start=time.perf_counter();reference=reference_metrics(labels,image_scores,masks,maps);old_seconds=time.perf_counter()-start
        assert result.keys()==reference.keys()
        errors={k:abs(result[k]-reference[k]) for k in result};assert max(errors.values(),default=0)<1e-9,errors
        return result,dict(fast_seconds=elapsed,reference_seconds=old_seconds,max_error_pp=max(errors.values(),default=0))
    return result
