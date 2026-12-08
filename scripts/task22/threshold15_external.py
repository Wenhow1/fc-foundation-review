"""Apply §15 after development acceptance, evaluating only the four signed external cohorts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold15 import (BANKS, KINDS, MODEL, OUT, PRIVATE, Q, TASKS, choose, rates, read, write)

import os
import numpy as np
from sklearn.metrics import roc_auc_score

from common116 import atlas_fc, bind, cohorts, fit_final, mapping, torch
from external16.run import from_gram
from head1207_common import SOURCE, inputs
from native import h
from task22.heads22 import fit_endpoint
from train14 import single_layer

GROUPS = {'asd': ('asd',), 'adhd': ('adhd','nyu'), 'ucla': ('ucla',)}
LABELS = {'asd':'ASD UM_1+YALE','adhd':'ADHD OHSU+NI','nyu':'ADHD NYU','ucla':'SZ COBRE'}
REPORT = OUT/'threshold15-external.json'
PROGRESS = OUT/'threshold15-external-progress.json'


def inner_at_fixed_c(gram, y, keys, available, c):
    p = np.full(len(y), np.nan)
    for a,b in h.inner_partition(np.arange(len(y)),y,keys):
        a,b = a[available[a]],b[available[b]]
        assert len(np.unique(y[a]))==2
        x,z = from_gram(gram[np.ix_(a,a)],gram[np.ix_(b,a)])
        p[b]=fit_endpoint(y[a],x,z,c)
    np.testing.assert_array_equal(np.isfinite(p),available)
    return p


@torch.inference_mode()
def random_features(rows, atlas, model, build, index, xyz=None):
    features = np.empty((len(rows),116*1024))
    seen = set()
    for i,row in enumerate(rows):
        cell,fc,coord = atlas_fc(row,atlas,index,seen,xyz)
        graph = build(cell,fc,coord,torch.zeros_like(fc,dtype=torch.bool),None,False)
        w,_ = mapping(cell)
        features[i] = (w @ model.encode([graph])[0].numpy()).ravel()
    assert np.isfinite(features).all()
    return features


def saved_external(cohort, rows, model):
    if model=='H1':
        value = read(SOURCE/f'external-{cohort}.private.json')
        p = value['p']['b']
        c = {a:r['C'] for a,r in value['fit'].items() if a!='R'}
    else:
        value = read(Q/'external16'/'scores'/'Pearson'/f'{cohort}.private.json')
        p,c = value['p'],value['C']
    assert value['keys']==[r['key'] for r in rows]
    assert value['y']==[r['y'] for r in rows] and value['sites']==[r['site'] for r in rows]
    assert all(0<=v<=1 for v in p)
    return np.asarray(p),c


def describe(y, p, inside_y, inside, cut):
    total_auc = float(roc_auc_score(y,p))
    for rule,t in cut.items():
        row = dict(rule=rule,threshold=t,AUC=total_auc)
        if t is not None:
            _,_,sen,spe = rates(inside_y,inside,t)
            row.update(inner_SEN=float(sen),inner_SPE=float(spe))
            row.update(zip(('ACC','BA','SEN','SPE'),rates(y,p,t).tolist(),strict=True))
        yield row


def compare(head, roster, ref, train, rows, test, random, build, index, xyz):
    keys,y = (np.asarray(ref[k]) for k in ('keys','y'))
    chosen = {}
    end = {}
    for cohort,subset in rows.items():
        end[cohort],chosen[cohort] = {},{}
        for model in ('H1','Pearson'):
            end[cohort][model],chosen[cohort][model] = saved_external(cohort,subset,model)
    first = next(iter(chosen.values()))
    assert all(x==first for x in chosen.values())
    train_keys={r['key']:r for r in train}
    assert set(train_keys)==set(keys)
    assert [train_keys[k]['y'] for k in keys]==ref['y']
    assert [train_keys[k]['fold'] for k in keys]==ref['fold']

    inner={model:np.full(len(y),np.nan) for model in KINDS}
    held=np.full(len(test),np.nan)
    random_c={}
    for atlas in roster['atlas_order']:
        write(PROGRESS,dict(state='encoding',task=head,atlas=atlas))
        members=np.asarray(roster['views'][atlas])
        available=np.isin(np.arange(len(y)),members)
        idx=np.flatnonzero(['series' in r or atlas in index[r['key']]['atlases'] for r in test])
        # The probability fallback is always the signed atlas priority. A training
        # atlas need not be present in the external cohort to contribute its OOF scores.
        with np.load(BANKS/f'{head}-{atlas}.npz',allow_pickle=False) as cached:
            grams={k:cached[v] for k,v in {'H1':f'{MODEL}/output','Pearson':'pearson',
                                          'random':'random/output'}.items()}
        dev_rows=[train_keys[keys[i]] for i in members]
        matrix=random_features(dev_rows+[test[i] for i in idx],atlas,random,build,index,xyz)
        np.testing.assert_allclose(matrix[:len(members)]@matrix[:len(members)].T,
                                   grams['random'][np.ix_(members,members)],atol=1e-7,rtol=1e-10)
        p,c,_=fit_final(matrix,dev_rows,[test[i] for i in idx],head=='adhd')
        take=~np.isfinite(held[idx])
        held[idx[take]]=p[take]
        del matrix
        random_c[atlas]=c
        for model in KINDS:
            fits = random_c if model=='random' else first[model]
            partial=inner_at_fixed_c(grams[model],y,keys,available,fits[atlas])
            np.copyto(inner[model],partial,where=np.isnan(inner[model])&np.isfinite(partial))
    assert np.isfinite(held).all() and all(np.isfinite(v).all() for v in inner.values())
    rules={model:choose(y,inside) for model,inside in inner.items()}
    write(PRIVATE/f'{head}-external-calibration.private.json',
          dict(keys=ref['keys'],y=y.tolist(),p={k:v.tolist() for k,v in inner.items()},
               C={**first,'random':random_c},thresholds=rules))

    start=0
    for cohort,subset in rows.items():
        n=len(subset)
        end[cohort]['random']=held[start:start+n]
        start+=n
        labels=np.array([r['y'] for r in subset])
        write(PRIVATE/f'{cohort}-external.private.json',
              dict(keys=[r['key'] for r in subset],y=labels.tolist(),
                   p={k:v.tolist() for k,v in end[cohort].items()}))
        yield cohort,dict(label=LABELS[cohort],n=n,models={m:dict(rules=list(
            describe(labels,end[cohort][m],y,inner[m],rules[m]))) for m in KINDS})


def main():
    os.umask(0o077)
    assert all(read(OUT/f'threshold15-{task}.json')['state']=='complete' for task in TASKS)
    dev,ext,index,_=cohorts()
    _,build,_,_,_=bind(MODEL)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        random=single_layer().eval().requires_grad_(False)
    _,_,xyz=atlas_fc(dev['adhd'][0],'Power264',index,set(),None)
    results=read(REPORT) if REPORT.is_file() else {}
    for head,groups in GROUPS.items():
        if all(g in results for g in groups):
            continue
        _,roster,ref,_=inputs(head)
        rows={g:ext[g] for g in groups}
        test=[r for group in rows.values() for r in group]
        for group,receipt in compare(head,roster,ref,dev[head],rows,test,random,build,index,xyz):
            results[group]=receipt
            write(REPORT,results)
    write(PROGRESS,dict(state='complete',groups=len(results)))


if __name__=='__main__':
    main()
