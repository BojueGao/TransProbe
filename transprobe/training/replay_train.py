import argparse,hashlib,json,math,os,time
import torch
from torch.utils.data import DataLoader
from transprobe.common import ROOT,ARMS,config,setup,atomic_json,checkpoint,sha,tensor_sha,rng_state,restore_rng,read_json,code_hashes
from transprobe.data.dataset import Source,FullCoverageSchedule,collate,gpu_targets
from transprobe.models.encoder import Encoder,read_base,read_static
from transprobe.models.localization import BaseModel,StaticModel,ControlHead,localization
from transprobe.training.losses import base_loss,refinement_loss
from transprobe.data.augmentation import style_plan,styled
from transprobe.models.detection import DetectionModel,detection_loss,styled_global

def status(stage,**extra):
    row=dict(stage=stage,pid=os.getpid(),time=time.time(),**extra)
    atomic_json(ROOT/'runs'/stage/'status.json',row);print(json.dumps(row),flush=True)

def load_frozen(stage,model,key=None):
    path=ROOT/f'runs/{stage}/final.pt';done=read_json(ROOT/f'runs/{stage}/complete.json');assert sha(path)==done['final_sha256']
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['epoch']==config()['epochs_per_stage'] and saved['protocol_sha256']==sha(ROOT/'configs/protocol.json')
    model.load_state_dict(saved['models'][key or stage]);return model.cuda().requires_grad_(False).eval()

def main(stage,max_steps=None):
    setup();cfg=config();run=ROOT/'runs'/stage;run.mkdir(parents=True,exist_ok=True)
    if (run/'complete.json').exists():assert sha(run/'final.pt')==read_json(run/'complete.json')['final_sha256'];return
    source=Source();schedule=FullCoverageSchedule(source.rows)
    settings=dict(stage=stage,protocol_sha256=sha(ROOT/'configs/protocol.json'),source_manifest_sha256=sha(ROOT/'manifests/VisA.json'),
                  initial_source_orders=schedule.orders,source_coverage=schedule.coverage,code_sha256=code_hashes())
    if (run/'config.json').exists():assert read_json(run/'config.json')==settings,'Code/configuration changed during run'
    else:atomic_json(run/'config.json',settings)
    if stage=='base':
        initial=BaseModel().state_dict();models={n:BaseModel().cuda() for n in ['base_clean','base']}
        for m in models.values():m.load_state_dict(initial)
        optimizers={n:m.optimizer(cfg) for n,m in models.items()};base=static=None
    elif stage=='static':
        models={'static':StaticModel().cuda()};optimizers={'static':torch.optim.AdamW(models['static'].parameters(),lr=cfg['static_lr'],weight_decay=cfg['static_weight_decay'])}
        base=load_frozen('base',BaseModel());static=None
    elif stage=='detection':
        models={'detection':DetectionModel().cuda()};optimizers={'detection':models['detection'].optimizer(cfg)};base=static=None
    else:
        initial=ControlHead(ARMS[0]).state_dict();models={n:ControlHead(n).cuda() for n in ARMS[:3]}
        with torch.random.fork_rng(devices=[0]):models['B_intervened']=ControlHead('B_intervened').cuda()
        for m in models.values():m.load_state_dict(initial)
        assert all(sum(p.numel() for p in m.parameters())==cfg['control_parameters_each'] for m in models.values())
        optimizers={n:torch.optim.AdamW(m.parameters(),lr=cfg['control_lr'],weight_decay=cfg['control_weight_decay']) for n,m in models.items()}
        base=load_frozen('base',BaseModel());static=load_frozen('static',StaticModel())
    initial_hashes={n:tensor_sha(m.state_dict()) for n,m in models.items()}
    if len(models)>1:assert len(set(initial_hashes.values()))==1
    frozen={n:tensor_sha(m.state_dict()) for n,m in [('base',base),('static',static)] if m is not None}
    base_lrs={n:[g['lr'] for g in opt.param_groups] for n,opt in optimizers.items()}
    before=rng_state();encoder=Encoder(sorted({r['class_name'] for r in source.rows}));restore_rng(before)
    first=0;resume_step=0;history=[];epoch_seconds=0;epoch_sums={};epoch_images=0;epoch_ids=[];seen_ids=set()
    if (run/'resume.pt').exists():
        saved=torch.load(run/'resume.pt',map_location='cpu',weights_only=False);assert saved['protocol_sha256']==settings['protocol_sha256']
        for n,m in models.items():m.load_state_dict(saved['models'][n]);optimizers[n].load_state_dict(saved['optimizers'][n])
        first=saved['completed_epochs'];resume_step=saved['next_step'];history=saved['history'];restore_rng(saved['rng'])
        epoch_sums=saved['epoch_sums'];epoch_images=saved['epoch_images'];epoch_seconds=saved['epoch_seconds'];epoch_ids=saved['epoch_ids'];seen_ids=set(saved['seen_ids'])
    elif not (run/'initial.pt').exists():checkpoint(run/'initial.pt',dict(models={n:m.state_dict() for n,m in models.items()},protocol_sha256=settings['protocol_sha256']))
    def save_resume(completed,next_step,sums,images,seconds):
        checkpoint(run/'resume.pt',dict(models={n:m.state_dict() for n,m in models.items()},optimizers={n:o.state_dict() for n,o in optimizers.items()},completed_epochs=completed,next_step=next_step,history=history,rng=rng_state(),epoch_sums=sums,epoch_images=images,epoch_seconds=seconds,epoch_ids=epoch_ids,seen_ids=sorted(seen_ids),protocol_sha256=settings['protocol_sha256']))
    for epoch in range(first,cfg['epochs_per_stage']):
        for m in models.values():m.train()
        factor=.1+.9*(1+math.cos(math.pi*epoch/(cfg['epochs_per_stage']-1)))/2
        for n,opt in optimizers.items():
            for group,lr in zip(opt.param_groups,base_lrs[n]):group['lr']=lr*factor
        offset=resume_step if epoch==first else 0
        loader=DataLoader(source,batch_sampler=schedule.batches[epoch][offset:],collate_fn=collate,num_workers=cfg['workers'],pin_memory=True,prefetch_factor=1,generator=torch.Generator().manual_seed(epoch))
        sums=epoch_sums if offset else {};images=epoch_images if offset else 0;elapsed_before=epoch_seconds if offset else 0
        if not offset:epoch_ids=[]
        epoch_started=time.time()
        for step,batch in enumerate(loader,start=offset):
            encoded=encoder(batch['image'],batch['class_name'],intervene=stage=='controls',return_global=stage=='detection')
            f,i,text=encoded[:3];g=encoded[3] if stage=='detection' else None;n=len(f)
            plan=style_plan(f,batch['class_name'],batch['label'].tolist());sg=styled_global(g,plan) if g is not None else None;batch_terms={name:{} for name in models}
            for opt in optimizers.values():opt.zero_grad(set_to_none=True)
            micro=cfg[{'base':'base_micro_batch','static':'static_micro_batch','controls':'control_micro_batch','detection':'detection_micro_batch'}[stage]]
            for start in range(0,n,micro):
                stop=min(start+micro,n);ff=f[start:stop];tt=text[start:stop];target=gpu_targets(batch,start,stop)
                sf=styled(ff,plan,start,stop);ii=i[start:stop] if i is not None else None
                si=styled(ii,plan,start,stop) if ii is not None else None
                if stage in ['static','controls']:
                    with torch.no_grad():
                        anchor=base(ff.float(),tt);aug_anchor=base(sf.float(),tt)
                        ac=static(ff,tt,anchor['base_patch']) if static is not None else None
                        sac=static(sf,tt,aug_anchor['base_patch']) if static is not None else None
                for name,model in models.items():
                    if stage=='base':
                        out=model(ff.float(),tt);aug=model(sf.float(),tt) if name=='base' else None
                        loss,terms=base_loss(out,target,aug)
                    elif stage=='detection':
                        out=model(g[start:stop],ff,tt);aug=model(sg[start:stop],sf,tt)
                        loss,terms=detection_loss(out,target,aug)
                    else:
                        delta=model(ff,tt,anchor['base_patch']) if stage=='static' else model(ff,ii)
                        sd=model(sf,tt,aug_anchor['base_patch']) if stage=='static' else model(sf,si)
                        clean=localization(anchor['base_patch'],delta if stage=='static' else ac,None if stage=='static' else delta,size=518)
                        aug=localization(aug_anchor['base_patch'],sd if stage=='static' else sac,None if stage=='static' else sd,size=518)
                        loss,terms=refinement_loss(clean,aug,target);terms['correction_rms']=delta.square().mean().sqrt()
                    assert torch.isfinite(loss),(stage,name,epoch,step)
                    (loss*(stop-start)/n).backward()
                    for key,value in dict(total=loss,**terms).items():batch_terms[name][key]=batch_terms[name].get(key,0)+float(value.detach())*(stop-start)/n
            for name,model in models.items():
                grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg['gradient_clip_norm'],error_if_nonfinite=True)
                optimizers[name].step();batch_terms[name]['gradient_norm']=float(grad)
            images+=n;epoch_ids.extend(batch['id']);seen_ids.update(batch['id'])
            for name,terms in batch_terms.items():
                for key,value in terms.items():sums[name+'/'+key]=sums.get(name+'/'+key,0)+value*n
            seconds=elapsed_before+time.time()-epoch_started
            status(stage,phase='training',epoch=epoch+1,step=step+1,steps=len(schedule.batches[epoch]),images=images,images_per_second=images/max(seconds,1e-6),terms=batch_terms,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            if (step+1)%10==0 or max_steps and step+1>=max_steps:save_resume(epoch,step+1,sums,images,seconds)
            if max_steps and step+1>=max_steps:return
            del encoded,f,i,text,g,sg,batch,plan
        assert images==cfg['presentations_per_epoch']
        actual_order=hashlib.sha256(json.dumps(epoch_ids).encode()).hexdigest();assert actual_order==schedule.orders[epoch] and len(seen_ids)==schedule.coverage[epoch]
        atomic_json(run/f'presentations_{epoch+1:02d}.json',dict(ids=epoch_ids,sha256=actual_order))
        for name,module in [('base',base),('static',static)]:
            if module is not None:assert tensor_sha(module.state_dict())==frozen[name]
        record=dict(epoch=epoch+1,images=images,unique_source_cumulative=schedule.coverage[epoch],source_order_sha256=schedule.orders[epoch],seconds=elapsed_before+time.time()-epoch_started,terms={k:v/images for k,v in sums.items()},lr_factor=factor)
        history.append(record);atomic_json(run/'history.json',history)
        saved=dict(models={name:model.state_dict() for name,model in models.items()},epoch=epoch+1,protocol_sha256=settings['protocol_sha256'])
        checkpoint(run/f'epoch_{epoch+1:02d}.pt',saved);save_resume(epoch+1,0,{},0,0);resume_step=0;status(stage,phase='epoch_complete',**record)
    checkpoint(run/'final.pt',torch.load(run/f"epoch_{cfg['epochs_per_stage']:02d}.pt",map_location='cpu',weights_only=False))
    final_hashes={n:tensor_sha(m.state_dict()) for n,m in models.items()};assert all(initial_hashes[n]!=final_hashes[n] for n in models)
    assert seen_ids=={r['id'] for r in source.rows}
    atomic_json(run/'complete.json',dict(stage=stage,epochs=cfg['epochs_per_stage'],selection='fixed_final_epoch',final_sha256=sha(run/'final.pt'),initial_hashes=initial_hashes,final_hashes=final_hashes,frozen_hashes=frozen,source_unique=schedule.coverage[-1],presentations=sum(h['images'] for h in history),seconds=sum(h['seconds'] for h in history),peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,protocol_sha256=settings['protocol_sha256'],validation=False))
    status(stage,phase='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['base','static','controls','detection'],required=True);p.add_argument('--max-steps',type=int);a=p.parse_args();main(a.stage,a.max_steps)
