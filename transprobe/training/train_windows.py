"""Train five independent matched heads on identical full/window evidence."""
import hashlib,json,math,os,time
import torch
from torch.utils.data import DataLoader
from transprobe.common import ROOT,ARMS,setup,config,sha,tensor_sha,read_json,atomic_json,checkpoint,rng_state,restore_rng,code_hashes
from transprobe.data.dataset import Source,FullCoverageSchedule,collate,gpu_targets
from transprobe.models.encoder import Encoder
from transprobe.models.localization import BaseModel,StaticModel,localization
from transprobe.training.replay_train import load_frozen,status
from transprobe.data.augmentation import style_plan,styled
from transprobe.training.losses import refinement_loss
from transprobe.tensor_ops import resize
from transprobe.models.window_features import WindowFeatures,shared_anchor
from transprobe.models.window_head import WindowHead

def main(max_steps=None):
    setup();cfg=config();stage='controls';run=ROOT/'runs'/stage;run.mkdir(exist_ok=True,parents=True)
    if (run/'complete.json').exists():assert sha(run/'final.pt')==read_json(run/'complete.json')['final_sha256'];return
    source=Source();schedule=FullCoverageSchedule(source.rows)
    settings=dict(stage=stage,protocol_sha256=sha(ROOT/'configs/protocol.json'),source_manifest_sha256=sha(ROOT/'manifests/VisA.json'),initial_source_orders=schedule.orders,source_coverage=schedule.coverage,code_sha256=code_hashes())
    if (run/'config.json').exists():assert read_json(run/'config.json')==settings
    else:atomic_json(run/'config.json',settings)
    initial=WindowHead(ARMS[0]).state_dict();models={n:WindowHead(n).cuda() for n in ARMS}
    for model in models.values():model.load_state_dict(initial);assert sum(p.numel() for p in model.parameters())==cfg['control_parameters_each']
    initial_hashes={n:tensor_sha(m.state_dict()) for n,m in models.items()};assert len(set(initial_hashes.values()))==1
    optimizers={n:torch.optim.AdamW(m.parameters(),lr=cfg['control_lr'],weight_decay=cfg['control_weight_decay']) for n,m in models.items()}
    base=load_frozen('base',BaseModel());static=load_frozen('static',StaticModel())
    frozen={n:tensor_sha(m.state_dict()) for n,m in [('base',base),('static',static)]}
    before=rng_state();encoder=Encoder(sorted({r['class_name'] for r in source.rows}));windows=WindowFeatures();restore_rng(before)
    first=resume_step=0;history=[];epoch_sums={};epoch_images=0;epoch_seconds=0;epoch_ids=[];seen_ids=set()
    if (run/'resume.pt').exists():
        saved=torch.load(run/'resume.pt',map_location='cpu',weights_only=False);assert saved['protocol_sha256']==settings['protocol_sha256']
        for n,m in models.items():m.load_state_dict(saved['models'][n]);optimizers[n].load_state_dict(saved['optimizers'][n])
        first=saved['completed_epochs'];resume_step=saved['next_step'];history=saved['history'];restore_rng(saved['rng'])
        epoch_sums=saved['epoch_sums'];epoch_images=saved['epoch_images'];epoch_seconds=saved['epoch_seconds'];epoch_ids=saved['epoch_ids'];seen_ids=set(saved['seen_ids'])
    elif not (run/'initial.pt').exists():checkpoint(run/'initial.pt',dict(models={n:m.state_dict() for n,m in models.items()},protocol_sha256=settings['protocol_sha256']))
    def save_resume(completed,next_step,sums,images,seconds):
        checkpoint(run/'resume.pt',dict(models={n:m.state_dict() for n,m in models.items()},optimizers={n:o.state_dict() for n,o in optimizers.items()},completed_epochs=completed,next_step=next_step,history=history,rng=rng_state(),epoch_sums=sums,epoch_images=images,epoch_seconds=seconds,epoch_ids=epoch_ids,seen_ids=sorted(seen_ids),protocol_sha256=settings['protocol_sha256']))
    for epoch in range(first,cfg['epochs_per_stage']):
        factor=.1+.9*(1+math.cos(math.pi*epoch/(cfg['epochs_per_stage']-1)))/2
        for opt in optimizers.values():
            for group in opt.param_groups:group['lr']=cfg['control_lr']*factor
        offset=resume_step if epoch==first else 0
        loader=DataLoader(source,batch_sampler=schedule.batches[epoch][offset:],collate_fn=collate,num_workers=cfg['workers'],pin_memory=True,prefetch_factor=1,generator=torch.Generator().manual_seed(epoch))
        sums=epoch_sums if offset else {};images=epoch_images if offset else 0;elapsed_before=epoch_seconds if offset else 0
        if not offset:epoch_ids=[]
        epoch_started=time.time()
        for step,batch in enumerate(loader,start=offset):
            f,i,text=encoder(batch['image'],batch['class_name']);n=len(f);plan=style_plan(f,batch['class_name'],batch['label'].tolist())
            batch_terms={name:{} for name in models}
            for opt in optimizers.values():opt.zero_grad(set_to_none=True)
            for start in range(0,n,cfg['control_micro_batch']):
                stop=min(start+cfg['control_micro_batch'],n);ff=f[start:stop];ii=i[start:stop];tt=text[start:stop];target=gpu_targets(batch,start,stop)
                with torch.no_grad():
                    evidence=windows(batch['image'][start:stop],ff,ii,tt,base,plan,start,stop)
                    sf=styled(ff,plan,start,stop);out=base(ff.float(),tt);aug=base(sf.float(),tt)
                    full=localization(out['base_patch'],static(ff,tt,out['base_patch']),size=518)
                    sfull=localization(aug['base_patch'],static(sf,tt,aug['base_patch']),size=518)
                    anchor=shared_anchor(full,evidence['window_patch']);sanchor=shared_anchor(sfull,evidence['style_window_patch'])
                for name,model in models.items():
                    delta=model(evidence['f'],evidence['i']);sd=model(evidence['sf'],evidence['si'])
                    loss,terms=refinement_loss(anchor+resize(delta,518),sanchor+resize(sd,518),target)
                    assert torch.isfinite(loss),(name,epoch,step)
                    (loss*(stop-start)/n).backward()
                    for key,value in dict(total=loss,correction_rms=delta.square().mean().sqrt(),**terms).items():batch_terms[name][key]=batch_terms[name].get(key,0)+float(value.detach())*(stop-start)/n
                    del delta,sd,loss,terms
                del evidence,sf,out,aug,full,sfull,anchor,sanchor,target
            for name,model in models.items():
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm'],error_if_nonfinite=True)
                optimizers[name].step();batch_terms[name]['gradient_norm']=float(norm)
            images+=n;epoch_ids.extend(batch['id']);seen_ids.update(batch['id'])
            for name,terms in batch_terms.items():
                for key,value in terms.items():sums[name+'/'+key]=sums.get(name+'/'+key,0)+value*n
            seconds=elapsed_before+time.time()-epoch_started
            status(stage,phase='training',epoch=epoch+1,step=step+1,steps=len(schedule.batches[epoch]),images=images,images_per_second=images/max(seconds,1e-6),terms=batch_terms,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            if (step+1)%5==0 or max_steps and step+1>=max_steps:save_resume(epoch,step+1,sums,images,seconds)
            if max_steps and step+1>=max_steps:return
            del f,i,text,plan,batch
        assert images==cfg['presentations_per_epoch']
        actual_order=hashlib.sha256(json.dumps(epoch_ids).encode()).hexdigest();assert actual_order==schedule.orders[epoch] and len(seen_ids)==schedule.coverage[epoch]
        atomic_json(run/f'presentations_{epoch+1:02d}.json',dict(ids=epoch_ids,sha256=actual_order))
        for name,module in [('base',base),('static',static)]:assert tensor_sha(module.state_dict())==frozen[name]
        record=dict(epoch=epoch+1,images=images,unique_source_cumulative=schedule.coverage[epoch],source_order_sha256=schedule.orders[epoch],seconds=elapsed_before+time.time()-epoch_started,terms={k:v/images for k,v in sums.items()},lr_factor=factor)
        history.append(record);atomic_json(run/'history.json',history)
        checkpoint(run/f'epoch_{epoch+1:02d}.pt',dict(models={n:m.state_dict() for n,m in models.items()},epoch=epoch+1,protocol_sha256=settings['protocol_sha256']))
        save_resume(epoch+1,0,{},0,0);resume_step=0;status(stage,phase='epoch_complete',**record)
    checkpoint(run/'final.pt',torch.load(run/f"epoch_{cfg['epochs_per_stage']:02d}.pt",map_location='cpu',weights_only=False))
    final_hashes={n:tensor_sha(m.state_dict()) for n,m in models.items()};assert all(initial_hashes[n]!=final_hashes[n] for n in models)
    assert seen_ids=={r['id'] for r in source.rows}
    atomic_json(run/'complete.json',dict(stage=stage,epochs=cfg['epochs_per_stage'],selection='fixed_final_epoch',final_sha256=sha(run/'final.pt'),initial_hashes=initial_hashes,final_hashes=final_hashes,frozen_hashes=frozen,source_unique=schedule.coverage[-1],presentations=sum(h['images'] for h in history),seconds=sum(h['seconds'] for h in history),peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,protocol_sha256=settings['protocol_sha256'],validation=False))
    status(stage,phase='complete')

if __name__=='__main__':main()
