"""Export only the requested aggregate Task 20 readout after E20."""
from pathlib import Path
import sys

import numpy as np
from design_rest2_72 import read, save
from mask20 import ARMS, BASELINE

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'external16'))
from development_review15 import task_metrics


def main(tag):
    assert tag in ARMS
    e=D/'eval'/tag
    target=D/'eval'/BASELINE
    assert read(e/'complete.json')['seed']==read(target/'complete.json')['seed']==11
    partner=read(D.parent/'task10a'/(tag+'-E20-controls.json'))[BASELINE]
    reconstruction=read(e/'reconstruction.json')
    assert reconstruction['n']==191 and reconstruction['rest_n']==72
    disease={}
    for task,n in [('asd',757),('adhd',277),('ucla',171)]:
        f=task+'.private.json'
        row,ref=read(e/f),read(target/f)
        assert len(set(row['keys']))==n and all(row[k]==ref[k] for k in ('keys','fold','site','y'))
        metrics=task_metrics(row,row['p'])
        old=read(e/(task+'.json'))
        np.testing.assert_allclose(metrics[:2],[old['auc'],old['acc']],atol=1e-12,rtol=0)
        disease[task]=dict(n=n,values=metrics.tolist(),delta=partner[task]['delta'][0],ci=partner[task]['ci'][0])
    au=[disease[t]['ci'] for t in ('asd','adhd','ucla')]
    if tag=='NM0-C3ns-half':
        decision=('维持 20% 节点遮挡' if any(au[i][1]<0 for i in (0,2))
                  else '节点遮挡作用不明显' if all(au[i][0]<=0<=au[i][1] for i in (0,2))
                  else '按登记两个条件均未判定')
    elif tag=='P1b10-C3ns-half':
        ok=partner['rest_difference_pp'][0]>=-1 and all(bound[1]>=0 for bound in au)
        decision='轻量整行遮挡无害，可作候选' if ok else '不采用'
    else:
        decision='比例曲线的单种子点'
    save(e/'task20-summary.json',dict(model=tag,baseline=BASELINE,recipe='初步，单种子',
         verified=True,sha256=read(e/'complete.json')['sha'],
         reference_sha256=read(target/'complete.json')['sha'],disease=disease,
         reconstruction=reconstruction,rest_difference_pp=partner['rest_difference_pp'],
         validation_mse_difference=partner['validation_mse_difference'],
         validation_mse_ci95=partner['validation_mse_ci95'],decision=decision))


if __name__=='__main__':
    main(sys.argv[1])
