"""Descriptive within- and cross-atlas transfer on the downstream cohorts."""
import json
from pathlib import Path
import sys
import numpy as np
from report import distribution,table
from summary37 import estimates

def main(root):
    path=root/'shared';out=[]
    for task in ('asd','adhd','sz_cobre','sz_ucla','sz_pooled'):
        for model in ('raw','ckpt1'):
            folder=path/'private/fits'/task/model
            labels=[];scores={};seen=set()
            for i in range(5):
                with np.load(folder/f'fold{i}.npz') as z:
                    keys=z['keys'].tolist()
                    assert len(keys)==len(set(keys)) and not seen.intersection(keys)
                    seen.update(keys);labels.extend(z['y'])
                    for k in z.files:
                        if '>' in k:scores.setdefault(k,[]).append(z[k])
            y=np.asarray(labels);metrics={k:distribution(y,np.concatenate(v)) for k,v in scores.items()}
            for k,(m,s) in metrics.items():
                a,b=k.split('>')
                if a==b:continue
                for ref in (a+'>'+a,b+'>'+b):
                    n,t=metrics[ref];out.append(dict(task=task,model=model,readout=k,reference=ref,n=len(y),exposure='见过配对（队列含训练者），仅描述',**estimates(m-n,s-t)))
    table(path/'reports/transfer_two_references.tsv',out)
    fc=Path('/root/autodl-tmp/fc')
    manifest=json.loads((fc/'runs/task37/private/scans.json').read_text())['people']
    training={r['dataset']+'/'+r['id'] for r in json.loads((fc/'data/task21_scale/v21/index.private.json').read_text())
              if r['split']=='train' and len(r['atlases'])>=2 and (r['dataset'].startswith('HCP-') or r['dataset']+'/'+r['id'] in manifest)}
    assert len(training)==3003
    exposure=[]
    for task in ('asd','adhd','sz_cobre','sz_ucla','sz_pooled'):
        probe={r['key'] for r in json.loads((fc/f'runs/task30/private/{task}.json').read_text())}
        for kind,keys in [('冻结探针',probe),('同扫描诊断',probe.intersection(manifest))]:
            exposure.append(dict(task=task,analysis=kind,n=len(keys),paired_training=len(keys & training)))
    table(path/'reports/pair_exposure.tsv',exposure)
    (path/'reports/interpretation.md').write_text('本目录的下游认人、对齐度、直方图、迁移和分类阶段融合为见过配对的队列诊断。队列中有受试者以无标签形式参与了一致性训练。准入第 1 条只读未参训验证者的配对区间。冻结探针按原五折计入第 2 条。两种迁移差见 transfer_two_references.tsv。\n')
if __name__=='__main__':main(Path(sys.argv[1]))
