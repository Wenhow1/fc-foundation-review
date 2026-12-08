"""Paired, training-held-out CC200 upgrade endpoints; run after CPU readouts."""
from pathlib import Path
import sys,json,numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def decide(tag):
 cand,ref=[D/'eval'/t for t in (tag,'P1a05-C')]
 a,b=[read(d/'cc.private.json') for d in (cand,ref)]
 for key in ('keys','fold','y'):assert a[key]==b[key]
 y=np.array(a['y']);fold=np.array(a['fold']);rng=np.random.default_rng(11);delta=np.zeros(2001)
 for f in range(5):
    n=np.flatnonzero((fold==f)&(y==0));p=np.flatnonzero((fold==f)&(y==1));ix=np.vstack([np.r_[n,p],np.c_[rng.choice(n,(2000,len(n))),rng.choice(p,(2000,len(p)))]])
    for sign,row in [(1,a),(-1,b)]:delta+=sign*(rankdata(np.array(row['p'])[ix],axis=1)[:,len(n):].sum(1)-len(p)*(len(p)+1)/2)/(5*len(p)*len(n))
 aa,bb=[np.array(read(d/'mse.private.json')['cc']) for d in (cand,ref)];assert len(aa)==len(bb)==32
 ix=rng.integers(0,32,(2000,32));m=1-aa.mean()/bb.mean();ci=np.quantile(1-aa[ix].mean(1)/bb[ix].mean(1),[.025,.975]);ac=np.quantile(delta[1:],[.025,.975])
 passed=delta[0]>=.01 and ac[0]>0 and m>=.02 and ci[0]>0
 # DiD uses the same 718 participants in both seen and unseen comparisons.
 def seen_auc(name):
    d=read(D/'eval'/name/'asd.private.json');idx={v:i for i,v in enumerate(d['keys'])};pred=np.array([d['p'][idx[k]] for k in a['keys']]);from sklearn.metrics import roc_auc_score
    return np.mean([roc_auc_score(y[fold==f],pred[fold==f]) for f in range(5)])
 gap_difference=seen_auc(tag[:-1]+'B')-seen_auc('P1a05-B')-delta[0]
 return dict(decision='upgrade' if passed and gap_difference<0 else 'undecided',n=len(y),auc_delta=delta[0],ci_auc=ac.tolist(),mse_improvement=m,ci_mse=ci.tolist(),candidate_gap_minus_control=gap_difference,policy='按 12-04 预定处理')
if __name__=='__main__':
 import time
 while True:
    for t in ('P2plain-C','P2d-C','center-C'):
        final=D/(t+'-decision.json')
        if not final.exists() and all((D/'eval'/s/'complete.json').exists() for s in (t,t[:-1]+'B','P1a05-C','P1a05-B')):
            tmp=final.with_suffix('.tmp');tmp.write_text(json.dumps(decide(t),ensure_ascii=False));tmp.replace(final)
    time.sleep(60)
