"""Aggregate paired AUROCs on the server. No participant records are exported."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path('/root/autodl-tmp/fc/runs/arch25')
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')
ARMS=('M1','D512-2L')
PRED=ROOT/'private/probabilities'
B=2000

def read(p):
    return json.loads(p.read_text())

def csv_scores(path):
    result={}
    with path.open(newline='') as stream:
        for r in csv.DictReader(stream):
            k=r['person']
            assert k not in result and k
            result[k]=(int(r['y']),r['fold'],float(r['prob']))
    return result

def original(arm,task,protocol):
    if protocol=='original':
        return csv_scores(PRED/'site'/arm/'asd-original.csv')
    rows=read(ROOT.parent/'task30/private'/(task+'.json'))
    scores={}
    for i in range(5):
        with np.load(ROOT/'private'/arm/task/f'fold{i}.npz') as z:
            assert len(z['te'])==len(z['test'])
            for j,p in zip(z['te'],z['test']):
                r=rows[int(j)]
                assert r['key'] not in scores
                scores[r['key']]=(int(r['y']),str(i),float(p))
    assert len(rows)==len(scores)
    return scores

def inputs(task,protocol):
    vectors=[];expected=[]
    for arm in ARMS:
        masked=csv_scores(PRED/'ROI29'/arm/task/(protocol+'.csv'))
        complete=original(arm,task,protocol)
        public=read(ROOT/'reports'/f'allmetrics-{arm}.json')[task+'-'+protocol]['AUROC']
        checked=read(ROOT/'stress29'/f'ROI29-{arm}-{task}.json')[protocol]
        assert checked['complete']['AUROC']==public
        expected.extend([public,checked['masked']['AUROC']])
        vectors.extend([complete,masked])
    ids=sorted(vectors[0]);assert all(set(v)==set(ids) for v in vectors)
    y=np.array([vectors[0][i][0] for i in ids])
    assert all([v[i][0] for i in ids]==list(y) for v in vectors)
    if protocol=='fivefold':
        assert all([v[i][1] for i in ids]==[vectors[0][i][1] for i in ids] for v in vectors)
    x=np.array([[v[i][2] for i in ids] for v in vectors])
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    auc=np.array([roc_auc_score(y,p) for p in x])
    np.testing.assert_allclose(auc,expected,atol=1e-14,rtol=0)
    return ids,y,x,auc

def weights(ids,y,rng):
    w=np.zeros((B,len(ids)),np.int32)
    for label in (0,1):
        group=np.flatnonzero(y==label)
        w[:,group]=rng.multinomial(len(group),np.full(len(group),1/len(group)),size=B)
    return w

def resample(x,y,w):
    # Weighted concordant case/control pairs, with half credit for tied probabilities.
    a=w[:,y==1].astype(float);b=w[:,y==0].astype(float)
    result=[]
    for p in x:
        pos=p[y==1,None];neg=p[None,y==0]
        concordance=(pos>neg).astype(float)+.5*(pos==neg)
        result.append(((a@concordance)*b).sum(1)/(a.sum(1)*b.sum(1)))
    return np.stack(result,axis=1)

def summarize(auc,boots,n):
    out={'n':n,'AUROC':dict(zip(('M1_complete','M1_ROI','D512_complete','D512_ROI'),auc))}
    for label,c in [('M1_change',[-1,1,0,0]),('D512_change',[0,0,-1,1]),
                    ('M1_minus_D512_complete',[1,0,-1,0]),('M1_minus_D512_ROI',[0,1,0,-1]),
                    ('gap_change',[-1,1,1,-1])]:
        out[label]=dict(delta=float(auc@c),ci95=np.percentile(boots@c,[2.5,97.5]).tolist())
    return out

def main():
    rng=np.random.default_rng(11);out={};res=[];rep=[];szw={};szlabel={}
    for task in TASKS:
        ids,y,x,auc=inputs(task,'fivefold')
        if task=='sz_pooled':
            assert set(ids)==set(szw)
            assert all(szlabel[key]==int(y[j]) for j,key in enumerate(ids))
            w=np.stack([szw[i] for i in ids],axis=1)
        else:
            w=weights(ids,y,rng)
            if task.startswith('sz_'):
                for j,i in enumerate(ids):
                    assert i not in szw
                    szw[i]=w[:,j];szlabel[i]=int(y[j])
        boot=resample(x,y,w);res.append(auc);rep.append(boot)
        out[task]=summarize(auc,boot,len(ids))
    out['five_mean']=summarize(np.mean(res,axis=0),np.mean(rep,axis=0),None)
    ids,y,x,auc=inputs('asd','original')
    out['ASD_site']=summarize(auc,resample(x,y,weights(ids,y,rng)),len(ids))
    path=ROOT/'roi29/aggregate.json';tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False));tmp.replace(path)
if __name__=='__main__':main()
