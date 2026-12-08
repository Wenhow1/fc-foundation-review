"""Measure on Clean time series, after reading into RAM; no scan leaves school."""
from pathlib import Path
import json,re,time
import numpy as np
D=Path(__file__).resolve().parent;S=Path('/data/data_repo/FC_dataset')
clean=set(json.loads((D.parent/'task7-stable/split-design/Clean.json').read_bytes())['people'])
root=D.parents[1];out={}
for ds,n,folder,glob,pattern in [
    ('HCP-YA',116,S/'HCP/fmri/ts_aal','*REST1_LR_TS.npy',r'AAL_(\d+)'),
    ('ABIDE-I',200,root/'wm_maps_subcortical_20261117/private/cc200','*.npy',r'_(\d+)'),
    ('SZ_UCLA',264,S/'SZ_UCLA/processed_ts','*TS.npy',r'(sub-\d+)'),
    ('LEMON',391,root/'intake_20261110/extracted/A07/data.zip_9fdd3614b3/data/iPA_391/ts','*.txt',r'(sub-\d+)')]:
    durations=[]
    for p in sorted(folder.glob(glob)):
        m=re.search(pattern,p.name)
        if not m:continue
        i=str(int(m[1])) if ds=='ABIDE-I' else m[1]
        if ds+'/'+i not in clean:continue
        x=np.load(p) if p.suffix=='.npy' else np.loadtxt(p)
        x=x if x.shape[1]==n else x.T
        rng=np.random.default_rng(11)
        for _ in range(5):
            start=time.perf_counter();v=np.corrcoef(x[np.sort(rng.choice(len(x),round(.85*len(x)),replace=False))].T);durations.append(time.perf_counter()-start)
        if len(durations)>=50:break
    out[ds]=dict(nodes=n,n_people=len(durations)//5,median_ms=1000*np.median(durations),p90_ms=1000*np.quantile(durations,.9))
(D/'pearson-cost.json').write_text(json.dumps(out))
