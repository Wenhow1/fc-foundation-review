"""Assemble the registered frozen comparator and stratified-fold audit."""
from pathlib import Path
import json,time
import numpy as np
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent
B=D.parent/'task7-j/native-results/51454f89dc19351180c03b540a9f6ddc531830f798aca37345db00a9560458db/trained'
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(p)
def evaluate(data,within):
    y,fold,p,site=map(np.asarray,(data['y'],data['fold'],data.get('p',data.get('pred')),data['sites']))
    records=[]
    for k in range(5):
        sel=fold==k;v=y[sel];z=p[sel]>=.5
        labels=site[sel] if within else np.repeat('all',len(v))
        numerator=denominator=0
        for s in np.unique(labels):
            i=labels==s;w=int(sum(v[i]==0))*int(sum(v[i]==1))
            if w:numerator+=w*roc_auc_score(v[i],p[sel][i]);denominator+=w
        sen=z[v==1].mean();spe=(~z[v==0]).mean()
        records.append(dict(AUC=numerator/denominator,ACC=(z==v).mean(),SEN=sen,SPE=spe,BA=(sen+spe)/2))
    return dict(n=len(y),fold_mean={m:float(np.mean([r[m] for r in records])) for m in records[0]},folds=records)
def main():
    out={}
    for t in ['ucla','adhd','asd']:
        d=read(B/(t+'-native.private.json'));out[t]=evaluate(d,t=='adhd')
    write(D/'F1a-current.json',out)
    for t in ['ucla','adhd','asd']:
        path=D/('P1-'+t+'.private.json')
        while not path.exists():time.sleep(10)
        d=read(path);score=evaluate(d,False);summary=read(D/('P1-'+t+'.json'))
        assert abs(score['fold_mean']['AUC']-summary['auc'])<1e-10 and abs(score['fold_mean']['ACC']-summary['acc'])<1e-10
        y,fold,sites=map(np.asarray,(d['y'],d['fold'],d['sites']))
        score['stratum_counts']={s:[np.bincount(fold[(sites==s)&(y==c)],minlength=5).tolist() for c in (0,1)] for s in np.unique(sites)}
        if t=='adhd':
            site_only=np.zeros(len(y))
            for k in range(5):
                for s in np.unique(sites):
                    ids=(sites==s)&(fold!=k);site_only[(sites==s)&(fold==k)]=(sum(y[ids])+1)/(sum(ids)+2)
            score['site_only_auc']=np.mean([roc_auc_score(y[fold==k],site_only[fold==k]) for k in range(5)])
        write(D/('P1-audit-'+t+'.json'),score)
if __name__=='__main__':main()
