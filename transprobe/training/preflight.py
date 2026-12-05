"""Source-only geometry, amplitude, gradients, lineage and resource checks."""
import gc,json,time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transprobe.common import ROOT,ARMS,setup,config,sha,tensor_sha,atomic_json,read_json,rng_state,restore_rng
from transprobe.data.dataset import Source,FullCoverageSchedule,collate,gpu_targets
from transprobe.models.encoder import Encoder
from transprobe.models.localization import BaseModel,StaticModel,localization
from transprobe.models.detection import DetectionModel,detection_loss,styled_global
from transprobe.data.augmentation import style_plan,styled
from transprobe.training.losses import base_loss,refinement_loss
from transprobe.models.window_head import WindowHead
from transprobe.models.window_features import WindowFeatures,shared_anchor
from transprobe.tensor_ops import resize
from transprobe.metrics.fast_metrics import category_metrics

def main():
    setup();cfg=config();base=BaseModel().cuda()
    assert tensor_sha(base.state_dict())==read_json(ROOT/'references/v32_base_complete.json')['initial_hashes']['base']
    setup();detector=DetectionModel().cuda()
    assert tensor_sha(detector.state_dict())==read_json(ROOT/'references/v32_detection_complete.json')['initial_hashes']['detection']
    static=StaticModel().cuda()
    source=Source();schedule=FullCoverageSchedule(source.rows)
    assert schedule.coverage[-1]==10821 and all(len(k)==9744//128+1 for k in schedule.batches)
    batch=next(iter(DataLoader(source,batch_sampler=[schedule.batches[0][0]],collate_fn=collate,num_workers=2)))
    before=rng_state();encoder=Encoder(sorted({r['class_name'] for r in source.rows}));windows=WindowFeatures();restore_rng(before)
    start=time.perf_counter();f,i,text,g=encoder(batch['image'],batch['class_name'],return_global=True);torch.cuda.synchronize();full_seconds=time.perf_counter()-start
    assert f.shape==(128,4,1369,768) and i.shape==f.shape
    plan=style_plan(f,batch['class_name'],batch['label'].tolist());target=gpu_targets(batch,0,16);ff=f[:16];ii=i[:16];tt=text[:16];sf=styled(ff,plan,0,16)
    loss,_=base_loss(base(ff.float(),tt),target,base(sf.float(),tt));loss.backward()
    assert float(base.visual.up[0].weight.grad.norm())>0
    base.zero_grad(set_to_none=True);base.requires_grad_(False);static.requires_grad_(False)
    out=detector(g[:16],ff,tt);out['image_logits'].sum().backward()
    det_grad={n:sum(float(p.grad.float().square().sum()) for p in module.parameters() if p.grad is not None) for n,module in [('global',detector.global_visual),('local',detector.local_visual)]}
    assert all(v>0 for v in det_grad.values()) and all(p.grad is None for p in base.parameters())
    detector.zero_grad(set_to_none=True);detector.requires_grad_(False)
    start=time.perf_counter();e=windows(batch['image'][:16],ff,ii,tt,base,plan,0,16);torch.cuda.synchronize();window_seconds=time.perf_counter()-start
    assert all(x.shape==(16,4,74*74,768) and torch.isfinite(x).all() for k in ['f','i','sf','si'] for x in e[k])
    assert e['coverage_min']>0
    with torch.no_grad():
        clean=base(ff.float(),tt);aug=base(sf.float(),tt)
        full=localization(clean['base_patch'],static(ff,tt,clean['base_patch']),size=518)
        sfull=localization(aug['base_patch'],static(sf,tt,aug['base_patch']),size=518)
        anchor=shared_anchor(full,e['window_patch']);sanchor=shared_anchor(sfull,e['style_window_patch'])
    initial=WindowHead(ARMS[0]).state_dict();initial_hash=tensor_sha(initial);checks={};head_started=time.perf_counter()
    for arm in ARMS:
        model=WindowHead(arm).cuda();model.load_state_dict(initial)
        assert sum(p.numel() for p in model.parameters())==24742 and tensor_sha(model.state_dict())==initial_hash
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['control_lr'],weight_decay=cfg['control_weight_decay'])
        d=model(e['f'],e['i']);sd=model(e['sf'],e['si']);assert torch.count_nonzero(d)==0
        loss,_=refinement_loss(anchor+resize(d,518),sanchor+resize(sd,518),target)
        assert torch.isfinite(loss);loss.backward();grad=float(model.readout.weight.grad.norm());assert grad>0
        opt.step();opt.zero_grad(set_to_none=True)
        second=model(e['f'],e['i']);risk,_=refinement_loss(anchor+resize(second,518),sanchor+resize(model(e['sf'],e['si']),518),target)
        risk.backward();projection_grad=float(model.response.weight.grad.norm());assert projection_grad>0
        record=dict(parameters=24742,initial_hash=initial_hash,readout_gradient=grad,response_projection_gradient=projection_grad,finite_loss=float(loss.detach()))
        if arm in ['D_response','E_direction']:
            assert torch.count_nonzero(model(e['f'],e['f']))==0
            assert torch.count_nonzero(model(e['f'],e['i'],wrong='zero'))==0
            shuffled=model(e['f'],e['i'],wrong='spatial')
            record['spatial_shuffle_output_difference']=float((second-shuffled).abs().mean());assert record['spatial_shuffle_output_difference']>0
            half=tuple(a.float()+.5*(b.float()-a.float()) for a,b in zip(e['f'],e['i']))
            record['half_response_output_difference']=float((second-model(e['f'],half)).abs().mean())
            if arm=='D_response':assert record['half_response_output_difference']>1e-8
        checks[arm]=record
        del model,opt,d,sd,loss,risk,second
    torch.cuda.synchronize();head_seconds=time.perf_counter()-head_started
    assert all(p.grad is None for p in encoder.probe.parameters()) and all(p.grad is None for p in windows.reader.parameters())
    # Geometry check with a synthetic coordinate field, through the actual crop/stitch implementation.
    class CoordinateReader:
        def __call__(self,x):
            values=resize(x[:,:2],32).flatten(2).transpose(1,2)
            features=F.pad(values,(0,766))[:,None].expand(-1,4,-1,-1)
            return dict(native=features,intervened=features)
    class CoordinateBase:
        def __call__(self,x,t):return dict(base_patch=x[:,0,:,0])
    fake=object.__new__(WindowFeatures);fake.reader=CoordinateReader()
    axis=(torch.arange(518,dtype=torch.float32)+.5)/518
    ramp=torch.zeros(1,3,518,518);ramp[:,0]=axis[None,:];ramp[:,1]=axis[:,None]
    mapped=fake(ramp,ff[:1],ff[:1],tt[:1],CoordinateBase())
    truth=resize(ramp[:,:1].cuda(),74);geometry_error=float((mapped['window_patch']-truth).abs().max());assert geometry_error<.02,geometry_error
    assert all(torch.equal(a,b) for a,b in zip(mapped['f'],mapped['i']))
    constant=fake(torch.ones_like(ramp),ff[:1],ff[:1],tt[:1],CoordinateBase())
    constant_error=float((constant['window_patch']-1).abs().max());assert constant_error<1e-6
    # Image-batch padding changes neither the native stream nor a replayed detector's readout.
    with torch.no_grad():
        one=encoder(batch['image'][:1],batch['class_name'][:1],return_global=True)
        feature_error=float((one[0]-f[:1]).abs().max());assert feature_error<1e-5
        score_error=float((detector(one[3],one[0],one[2])['image_logits']-detector(g[:1],f[:1],text[:1])['image_logits']).abs().max());assert score_error<1e-5
    gen=np.random.default_rng(0);mask=gen.random((4,20,20))>.9;maps=np.round(gen.normal(size=mask.shape),2).astype(np.float32)
    _,metrics=category_metrics([0,0,1,1],[.1,.2,.8,.9],mask,maps,verify=True)
    public=sha(ROOT/'vendor/aa_clip/model/ViT-L-14-336px.pt');assert public=='3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'
    record=dict(all_checks_passed=True,protocol_sha256=sha(ROOT/'configs/protocol.json'),source_only=True,no_task_checkpoint_loaded=True,source_coverage=schedule.coverage,
        base_and_detector_initial_hashes_match_v32=True,matched_heads=checks,detector_image_gradient=det_grad,
        geometry_max_error=geometry_error,constant_map_error=constant_error,null_intervention_exact=True,
        batch1_native_error=feature_error,batch1_detector_error=score_error,metric_reference=metrics,
        full128_seconds=full_seconds,window16_four_crops_seconds=window_seconds,five_heads16_two_backward_passes_seconds=head_seconds,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,public_clip_sha256=public)
    atomic_json(ROOT/'audit/preflight.json',record);print(json.dumps(record),flush=True)

if __name__=='__main__':main()
