"""Row-wide negative FC deviations in the same 64 ABCD participants used for the figure."""
import sys
import csv
import json
from pathlib import Path

import h5py
import numpy as np

root=Path('/root/autodl-tmp/fc')
rng=np.random.RandomState(20261201)
first=rng.choice(9092,3,replace=False)
rng.choice(389,3,replace=False)  # Yale individual panels precede the group draws
sample=np.r_[first,rng.choice(np.setdiff1d(np.arange(9092),first),61,replace=False)]
tri=np.triu_indices(268,1)
row_medians=[];below=[];variability=[]
with h5py.File(str(root/'data/ABCD9092.mat')) as f:
    selected=range(len(f["fMRI"])) if sys.argv[1:]==["--all"] else sample
    for i in selected:
        r=np.tanh(f['fMRI'][i]).astype(float)
        z=(r-r[tri].mean())/r[tri].std()
        np.fill_diagonal(z,np.nan)
        row_medians.append(np.nanmedian(z,axis=1))
        below.append((z<0).sum(1)/267)
        np.fill_diagonal(r,np.nan)
        variability.append(np.nanstd(r,axis=1))
median=np.array(row_medians);coverage=np.array(below)
mapping=json.loads((root/'runs/task6/shen_rows.json').read_text())['assignment']
assert len(mapping)==268 and sum(i!=j for i,j in enumerate(mapping,1))==21
counts={threshold:((median<=-threshold)&(coverage>=.75)).sum(0) for threshold in (.25,.5,.75,1.)}
writer=csv.writer(__import__('sys').stdout,lineterminator='\n')
writer.writerow(['row','assigned_reference_row','mismatch','blue_primary',*[f'n{len(median)}_threshold_{t}' for t in ('025','05','075','1')],'median_z_within_row_then_people','median_fraction_below_person_mean','median_raw_r_row_sd'])
for i,j in enumerate(mapping):
    writer.writerow([i+1,j,int(i+1!=j),int(counts[.5][i]>len(median)/2),*[counts[t][i] for t in (.25,.5,.75,1.)],np.median(median[:,i]),np.median(coverage[:,i]),np.median(np.array(variability)[:,i])])
