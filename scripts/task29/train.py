"""Restart from an epoch-boundary checkpoint. All participant arrays and weights stay on-server."""
import json
import os
import sys
import time
from pathlib import Path
import torch
from engine import (FC,OPS,RUN,N,BANKS,DATA,binding,build_model,configure,data,dump,evaluate,index,read,restore,sha,specification,update,w)

def link(src,dst):
    temp=dst.with_suffix('.incoming')
    temp.unlink(missing_ok=True)
    os.link(src,temp);os.replace(temp,dst)
def seal(dest,epoch,best_now,keep_each=False):
    last=dest/'last.pt'
    if keep_each or epoch%5==0:link(last,dest/f'epoch_{epoch:03}.pt')
    if best_now:link(last,dest/'best.pt')
def handoff(dest,c):
    path=dest/'epoch_020.pt';sources={}
    for s in c['scales']:
        bank='base' if s in ('Yeo7_strict','Yeo17_strict','CAB12') else 'fine' if s=='Schaefer100' else 'extra'
        sources[s]=dict(index=str(BANKS[bank]/'index.json'),sha256=sha(BANKS[bank]/'index.json'),key=s,root=str(BANKS[bank]))
    dump(FC/'handoff/mv_winner_seed11.json',dict(checkpoint=str(path),checkpoint_path=str(path),sha256=sha(path),winner=c['variant'],
            arm=c['variant'],epoch=20,seed=11,config=c,matrices=sources,scale_names=c['scales'],model_module=str(OPS/'engine.py'),model_factory='build_model',
            data_receipt_sha256=sha(DATA/'receipt.json'),protocol_sha256=binding()[1]))
def run(stage,arm,seed,shuffled=False):
    configure()
    train,val,cache,tables=data();seen=set();c=specification(arm,seed,shuffled)
    tag=f'{arm}_{seed}'+('_random' if shuffled else '')
    dest=RUN/stage/tag;dest.mkdir(parents=True,exist_ok=True)
    m=build_model(c).cuda();opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
    nparam=sum(p.numel() for p in m.parameters())
    history=[];best=None;flags={};last=dest/'last.pt'
    epochs=20 if stage=='confirm' else 10
    if last.exists():
        history,best,flags=restore(last,m,opt,c)
        for row in history:
            row['best_now']=bool(row['best_now'])
        seal(dest,len(history),history[-1]['best_now'],stage=='confirm')
    elif stage=='confirm' and seed==11 and not shuffled:
        source=RUN/'screen'/tag
        history,best,flags=restore(source/'last.pt',m,opt,c)
        assert len(history)==10
        for e in (5,10):
            link(source/f'epoch_{e:03}.pt',dest/f'epoch_{e:03}.pt')
            ed=dest/f'e{e:02}';ed.mkdir(exist_ok=True)
            for p in (source/f'e{e:02}').glob('*.private.npy'):link(p,ed/p.name)
        link(source/'best.pt',dest/'best.pt')
    for e in range(len(history)+1,epochs+1):
        start=time.monotonic();m.train()
        order=torch.randperm(N,generator=torch.Generator().manual_seed(11+e)).tolist()
        with (dest/f'steps_{e:02}.jsonl').open('w') as f:
            for pos,idx in enumerate(order,1):
                r=train[idx];t=(e-1)*N+pos
                rec=update(m,opt,r,list(w.views(r,DATA,seen)),c,e,t)
                if rec['event']:flags.setdefault(rec['event'],dict(epoch=e,step=t))
                if pos%50==0 or pos==N or rec['event']:
                    f.write(json.dumps(dict(epoch=e,step=t,**rec),allow_nan=False)+'\n');f.flush()
                if pos%200==0:
                    elapsed=time.monotonic()-start
                    dump(dest/'pace.json',dict(seconds=elapsed*N/pos,epoch=e,step=t,train_min=elapsed/60))
        h,v=evaluate(m,c,e,dest/f'e{e:02}',cache,tables,val,seen,e%5==0)
        if history and history[-1]['hcp']['E'][1]-h['E'][1]>5:flags.setdefault('drop_gt5',e)
        if e==epochs and h['E'][1]<21.76:flags['final_below_pca']=e
        better=bool(v is not None and (best is None or v['all']['MSE']<best))
        if better:best=v['all']['MSE']
        history.append(dict(epoch=e,hcp=h,v21=v,best_now=better,epoch_seconds=time.monotonic()-start,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
        w.save_state(last,m,opt,c,e*N,history,flags,best,binding())
        seal(dest,e,better,stage=='confirm')
        if stage=='confirm' and seed==11 and not shuffled and e==20:handoff(dest,c)
        dump(dest/'epochs.json',dict(config=c,parameters=nparam,history=history,flags=flags))
        dump(dest/'pace.json',dict(seconds=history[-1]['epoch_seconds'],epoch=e,step=e*N))
    if stage=='confirm' and seed==11 and not shuffled:handoff(dest,c)
    dump(dest/'epochs.json',dict(config=c,parameters=nparam,history=history,flags=flags))
    dump(dest/'completed.json',dict(epoch=epochs,final_sha256=sha(dest/f'epoch_{epochs:03}.pt'),best_sha256=sha(dest/'best.pt')))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4:] == ['random'])
