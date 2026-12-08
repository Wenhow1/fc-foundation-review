"""Task 13b changes contrast views only. Rows without registered positives reconstruct only."""
from pathlib import Path
import json
import numpy as np
import torch
from v2_train import seed

class Rescans:
    def __init__(self,root):
        D=root/'id13-v2'
        self.repeat=json.loads((D/'repeat.private.json').read_bytes())
        self.halves=json.loads((D/'positive_C.private.json').read_bytes())
        self.folder=D/'repeat'
        self.series=root.parent/'task10/series'
    def pair(self,data,key,epoch):
        rng=np.random.RandomState(seed(11,key,epoch,'task13b'))
        xyz={a:c for a,_,c in data.views(key)}
        if key in self.repeat:
            vals=[]
            with np.load(self.folder/self.repeat[key],allow_pickle=False) as z:
                for b in (0,1):
                    ats=sorted(s[2:] for s in z.files if s.startswith(str(b)+'_') and s[2:] in xyz)
                    if not ats:raise ValueError('Registered repeat atlas lacks coordinates')
                    atlas=str(rng.choice(ats));n=len(xyz[atlas]);i,j=np.triu_indices(n,1)
                    corr=np.eye(n,dtype='float32');corr[i,j]=z[str(b)+'_'+atlas];corr[j,i]=corr[i,j]
                    vals.append((atlas,torch.from_numpy(corr),xyz[atlas]))
        elif key in self.halves:
            pair=self.halves[key][rng.randint(len(self.halves[key]))]
            ats=rng.choice(sorted(pair),2,replace=False);vals=[]
            for b,atlas in enumerate(ats):
                ts=np.load(self.series/pair[atlas],allow_pickle=False)
                ts=ts[:len(ts)//2] if b==0 else ts[len(ts)//2:]
                corr=torch.from_numpy(np.corrcoef(ts.T).astype('float32'));assert corr.isfinite().all()
                vals.append((atlas,corr,xyz[atlas]))
        else:return []
        return [data.example(key,v,epoch,b,'full')[0] for b,v in enumerate(vals)]
