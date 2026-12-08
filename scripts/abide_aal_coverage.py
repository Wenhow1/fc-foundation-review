"""Post-hoc paired analysis of contributor frequency and AAL inclusion."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from classify_abide_people5 import fit, fold_metrics, load_features, paired_interval


def audit(run):
    cfg=json.loads((run/'abide_people5.json').read_text())
    split=json.loads((run/'folds.private.json').read_text())
    receipt=json.loads((run/'freeze.json').read_text())
    present,features,fused,_=load_features(run,split,cfg,receipt['split_sha256'])
    names=cfg['atlas_priority']
    aal=names.index('AAL116')
    people=present.sum(1)
    fold=np.array([r['fold'] for r in split])
    y=np.array([r['y'] for r in split])
    eligible=present[:,aal] & (people>1)
    both=eligible & present[:,names.index('CC200')] & (people==2)
    remaining=features[:,:,np.arange(len(names))!=aal].sum(axis=2)
    denom=np.linalg.norm(remaining,axis=2,keepdims=True)
    assert (denom[:,eligible]>0).all()
    without=np.divide(remaining,denom,out=np.zeros_like(remaining),where=denom>0)
    report={'coefficients_before_final_L2':dict(zip(names,(present/people[:,None]).mean(axis=0).tolist())),
            'split_sha256':receipt['split_sha256'],'design':'Post hoc, original five folds, HCP encoder and three attention heads frozen. Logistic heads refitted separately on identical training subjects for each comparison.',
            'subgroups':{}}
    with np.load(run/'probes.private.npz') as ref:
        for name,keep in [('has_AAL_and_another',eligible),('only_AAL_and_CC200',both),('has_all_five',people==5)]:
            ys,fs=y[keep],fold[keep]
            arms={'with_AAL':fused,'without_AAL':without}
            scores={k:fit(x[:,keep],ys,fs,cfg['classifier_C']) for k,x in arms.items()}
            m={k:fold_metrics(p,ys,fs,cfg['threshold'])[:,:,0] for k,p in scores.items()}
            if name=='has_all_five':
                np.testing.assert_allclose(scores['with_AAL'],ref['all_five_fused'],atol=1e-10)
            delta=m['without_AAL']-m['with_AAL']
            report['subgroups'][name]={'n':len(ys),'asd':int(ys.sum()),
                'auc':{k:float(a.mean()) for k,a in m.items()},'delta_remove':float(delta.mean()),
                'delta_by_fold':delta.mean(axis=0).tolist(),
                'paired_interval':paired_interval(ys,fs,scores['without_AAL'],scores['with_AAL'],cfg),
                'original_full_model_fused_AUROC_within_group':float(fold_metrics(ref['all_fused'][:,keep],ys,fs,cfg['threshold'])[:,:,0].mean())}
    return report


if __name__=='__main__':
    print(json.dumps(audit(Path('.')),indent=2,allow_nan=False))
