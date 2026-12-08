"""CPU-only: summarize sampled training losses and end-of-epoch validation attention."""
from pathlib import Path
import json
import numpy as np
import torch
from pipeline import RUN,PUB,put,read

def stats(x):
    return dict(mean=float(np.mean(x)),median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(np.max(x)))
def main():
    d=RUN/'screen/V1_11'
    h=read(d/'epochs.json')['history']
    ck=torch.load(d/'epoch_010.pt',weights_only=False,map_location='cpu',mmap=True)
    assert ck['step']==41130 and len(ck['history'])==10
    result={};chunks=[];matched={}
    for e in (8,9,10):
        log=[json.loads(s) for s in (d/f'steps_{e:02}.jsonl').read_text().splitlines()]
        assert log[-1]['step']==e*4113
        v=h[e-1]['hcp']
        np.testing.assert_array_equal(v['E'],ck['history'][e-1]['hcp']['E'])
        assert all(r['event'] is None and np.isfinite([r['loss'],r['grad_norm_preclip'],r['lr']]).all() for r in log)
        ent=[row[0] for row in v['attention_entropy_and_p95']]
        result[e]=dict(REST1=v['E'][0],REST2=v['E'][1],entropy=ent,concentration=[row[1] for row in v['attention_entropy_and_p95']],
            loss=stats([r['loss'] for r in log]),gradient=stats([r['grad_norm_preclip'] for r in log]),lr=sorted({r['lr'] for r in log}),points=len(log))
        if e>=9:
            # All four seed-11 screens share the person and mask at a given update.
            others=[[json.loads(line) for line in (RUN/f'screen/{arm}_11'/f'steps_{e:02}.jsonl').read_text().splitlines()] for arm in ('V2','V3','V4')]
            steps=np.array([r['step'] for r in log])
            for arm_log in others:np.testing.assert_array_equal(steps,[r['step'] for r in arm_log])
            baseline=np.median([[r['loss'] for r in arm_log] for arm_log in others],axis=0)
            ratio=np.array([r['loss'] for r in log])/baseline
            key=f'epoch{e}'
            for label,keep in [('all',np.ones(len(log),dtype=bool)),('before_peak',steps<39767),('from_peak',steps>=39767)]:
                if not keep.any():continue
                matched[key+'_'+label]=dict(n=int(keep.sum()),median_ratio=float(np.median(ratio[keep])),above_two=int((ratio[keep]>2).sum()),last_step=int(steps[keep][-1]))
            if e==10:
                for step in (39717,39767,39817):
                    i=int(np.flatnonzero(steps==step)[0])
                    matched[str(step)]=dict(loss=log[i]['loss'],grad=log[i]['grad_norm_preclip'],control_median=float(baseline[i]),ratio=float(ratio[i]))
            for i in range(0,len(log),10):
                group=log[i:i+10]
                chunks.append(dict(epoch=e,first=group[0]['step'],last=group[-1]['step'],loss=stats([r['loss'] for r in group]),gradient=stats([r['grad_norm_preclip'] for r in group])))
    put(PUB/'screen/v1_diagnostic_amend1.json',dict(epochs=result,windows=chunks,matched=matched,epoch9_checkpoint=(d/'epoch_009.pt').exists()))
if __name__=='__main__':main()
