import gc
import inspect
import json
import statistics
import time
from pathlib import Path
import numpy as np
import torch
import engine as en
from engine import OPS,RUN,HIST,FC,N,DATA,read,sha,w,configure,data,specification,build_model,update,evaluate,dump

def check_control(cache,tables,val):
    root=HIST/'C5_11'
    historical=read(HIST/'aggregate/C5_11_epochs.json')
    release=read(OPS/'reference_code.json')
    mismatches=[str(p) for p,expected in release.items() if sha(FC/p)!=expected]
    c=specification('V0',11)
    p=root/'epoch_010.pt'; ck=torch.load(p,map_location='cpu',weights_only=False)
    if ck['binding'][0]!=sha(DATA/'receipt.json') or ck['config']!=en.config('C5') or ck['step']!=41130:mismatches.append('checkpoint corpus/configuration')
    if historical['parameters']['total']!=11302657:mismatches.append('parameter count')
    m=build_model(c).cuda();m.load_state_dict(ck['model']);del ck
    has={e:(root/f'epoch_{e:03}.pt').is_file() for e in (8,9)}
    scores={}
    for ep in ([8,9] if all(has.values()) else [])+[10]:
        if ep!=10 or all(has.values()):
            ck=torch.load(root/f'epoch_{ep:03}.pt',map_location='cpu',weights_only=False);m.load_state_dict(ck['model']);del ck
        dest=RUN/'control'/f'e{ep:02}'
        h,v=evaluate(m,c,ep,dest,cache,tables,val,set(),ep==10)
        scores[ep]=h['E'][1]
        if not np.allclose(h['E'],historical['history'][ep-1]['hcp']['E'],rtol=0,atol=1e-6):mismatches.append(f'HCP scores e{ep}')
        if ep==10:
            for name in ('e10.private.npy','internal.private.npy'):
                if not np.allclose(np.load(dest/name),np.load(root/'e10'/name),rtol=0,atol=1e-10):mismatches.append(name)
            if any(abs(z['E']-historical['history'][9]['v21'][k]['E'])>1e-6 for k,z in v.items()):mismatches.append('v21 cell scores')
    return dict(reuse=not mismatches,mismatches=mismatches,checkpoints_8_9=has,REST2=scores,history=historical['history'][9]['v21'],
                data_sha=sha(DATA/'receipt.json'),order='randperm(4113, generator(seed=11+epoch))',code_sha256=release,
                final_source_sha256=sha(p))
def main():
    configure();train,val,cache,tables=data()
    bound=read(OPS/'input_binding.json')
    for bank,folder in en.BANKS.items():assert sha(folder/'index.json')==bound[bank]
    control=check_control(cache,tables,val);dump(RUN/'preflight/control.json',control)
    seen=set();sample=torch.randperm(N,generator=torch.Generator().manual_seed(12)).tolist()[:32]
    cells=set()
    for r in train:
        keys={r['dataset']+'/'+a for a in r['atlases']+(['AAL116sphere'] if 'additional' in r else [])}
        if keys-cells:
            for a,fc,xyz in w.views(r,DATA,seen):
                cell=r['dataset']+'/'+a
                for arm in ['V4','K','KR']:
                    for s in en.SCALES[arm]:
                        for perm in ([False,True] if arm=='V4' or s=='Knowledge50' else [False]):
                            assert en.membership(cell,s,perm).shape==(len(fc),en.WIDTHS[s])
                cells.add(cell)
    assert len(cells)==26
    results={}
    for arm,shuffle in [('V0',False),('V1',False),('V2',False),('V3',False),('V4',False),('V4',True),('K',False),('KR',False)]:
        c=specification(arm,11,shuffle);m=build_model(c).cuda();opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
        torch.cuda.reset_peak_memory_stats();dur=[]; seen=set()
        for i,j in enumerate(sample,1):
            r=train[j];start=time.monotonic()
            rec=update(m,opt,r,list(w.views(r,DATA,seen)),c,1,i)
            assert rec['event'] is None and all(np.isfinite(rec[k]) for k in ('loss','lr','grad_norm_preclip'))
            torch.cuda.synchronize();dur.append(time.monotonic()-start)
        key=arm+('_random' if shuffle else '')
        results[key]=dict(updates=len(dur),sec_per_person=statistics.mean(dur),max_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                          process_MiB=w.process_mib(),parameters=sum(p.numel() for p in m.parameters()))
        dump(RUN/'preflight/progress.json',results);del m,opt;gc.collect();torch.cuda.empty_cache()
    dump(RUN/'preflight/ready.json',dict(cells=len(cells),smoke=results,control_reused=control['reuse']))
if __name__=='__main__':main()
