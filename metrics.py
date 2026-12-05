"""Exact pixel AUROC and the supplement's 200-threshold, 8-connected PRO."""
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, average_precision_score


def category_metrics(labels,image_scores,masks,maps):
    result={}
    if len(set(labels))==2:
        result['I_AUROC']=100*roc_auc_score(labels,image_scores)
        result['I_AP']=100*average_precision_score(labels,image_scores)
    if masks is None:return result
    masks=np.asarray(masks,dtype=bool);maps=np.asarray(maps,dtype=np.float32)
    assert masks.shape==maps.shape and np.isfinite(maps).all()
    if masks.any() and not masks.all():
        result['P_AUROC']=100*roc_auc_score(masks.reshape(-1),maps.reshape(-1))
        corrected,legacy=pro_pair(masks,maps)
        result['PRO']=100*corrected
        result['PRO_legacy']=100*legacy
    return result


def pro_pair(masks,maps,n_thresholds=200):
    thresholds=np.linspace(float(maps.min()),float(maps.max()),n_thresholds)
    background_hist=np.zeros(n_thresholds+1,dtype=np.int64)
    region_hist=np.zeros(n_thresholds+1,dtype=np.float64)
    regions=0;background=0
    for mask,scores in zip(masks,maps):
        index=np.searchsorted(thresholds,scores,side='left')
        background_hist+=np.bincount(index[~mask],minlength=n_thresholds+1)
        background+=int((~mask).sum())
        components,count=label(mask,structure=np.ones((3,3),dtype=np.int8))
        if count:
            sizes=np.bincount(components.ravel())
            ids=components[mask]
            region_hist+=np.bincount(index[mask],weights=1.0/sizes[ids],minlength=n_thresholds+1)
            regions+=count
    if not regions or not background:return float('nan'),float('nan')
    fpr=np.cumsum(background_hist[::-1])[::-1][1:]/background
    overlaps=np.cumsum(region_hist[::-1])[::-1][1:]/regions
    keep=fpr<0.3;fpr=fpr[keep];overlaps=overlaps[keep]
    if len(fpr)<2 or fpr.max()==fpr.min():return 0.0,0.0
    assert np.all(np.diff(fpr)<=0) and np.all(np.diff(overlaps)<=1e-12)
    x=(fpr-fpr.min())/(fpr.max()-fpr.min())
    # Reverse the complete threshold sweep, including the order within tied FPRs.
    corrected=float(np.trapz(overlaps[::-1],x[::-1]))
    order=np.argsort(fpr,kind='stable')
    legacy=float(np.trapz(overlaps[order],x[order]))
    return corrected,legacy


def pro(masks,maps,n_thresholds=200):
    return pro_pair(masks,maps,n_thresholds)[0]
