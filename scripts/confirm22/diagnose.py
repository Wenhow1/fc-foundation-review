"""CPU-only aligned training diagnostics. Export bin summaries, never single-participant examples."""
import json
import csv
import sys
from pathlib import Path
import numpy as np
def summarize(root):
    rows=[]
    for e in range(1,11):
        def load(a):return [json.loads(l) for l in (root/a/f'steps_{e:02}.jsonl').read_text().splitlines()]
        base={r['step']:r for r in load('C0')}
        for arm in ('C1','C2','C3','C4','C5'):
            records=load(arm)
            for start in range(0,len(records),8):
                part=records[start:start+8]
                if start>0 and len(part)<4:continue
                def values(key):return np.array([q[key] for q in part],dtype=float)
                loss=values('loss');grad=values('grad_norm_preclip')
                delta=[q['loss']-base[q['step']]['loss'] for q in part]
                rows.append(dict(arm=arm,epoch=e,first=part[0]['step'],last=part[-1]['step'],n=len(part),loss=np.median(loss),loss_q90=np.percentile(loss,90),delta_C0=np.median(delta),grad=np.median(grad),grad_q90=np.percentile(grad,90),lr=part[-1]['lr'],nonfinite=sum(q['event'] is not None for q in part)))
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0],delimiter='\t',lineterminator='\n');writer.writeheader();writer.writerows(rows)
if __name__=='__main__':summarize(Path(sys.argv[1]))
