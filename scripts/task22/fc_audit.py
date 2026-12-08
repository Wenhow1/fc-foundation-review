"""Task 22 FC and preprocessing audit on fixed rosters. Export aggregates only."""
from collections import defaultdict
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path[:0] = [str(Q), str(Q/'task19'), str(Q/'external16')]

import numpy as np
from scipy.stats import spearmanr
from audit import Clean, low_rows, qtile
from protocol import digest, write
from external16.run import ATLAS_ORDER, atlas_fc, cohorts

OUT = D/'results'

PCP = 'https://preprocessed-connectomes-project.org/abide/download.html'
ATHENA = 'https://www.biorxiv.org/content/10.1101/037044v2.full'
YALE = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12338928/'
SOURCES = {
    'ABIDE-I': ('filt_noglobal，无 GSR', PCP),
    'ADHD-200': ('历史 FC 未知；官方 Athena 的方法段列白质、脑脊液、运动与漂移；发布版本描述有差异', ATHENA),
    'YaleNeuroConnect': ('作者流程回归灰质、白质、脑脊液均值；全脑掩膜 GSR 未另登记', YALE),
    'SZ_UCLA': ('历史 FC 未知；样本回放用公开 fMRIPrep BOLD', 'reports/task15_sampling/README.md'),
    'COBRE': ('历史 FC 未知；样本回放用公开 NIAK BOLD', 'reports/task15_sampling/README.md'),
}


def summaries(groups):
    return [dict(group=group, atlas=atlas, n=len(rows),
                 **{key:qtile(values) for key,values in zip(
                     ('r','sd','demean_r','demean_sd','z_r','z_sd'),np.asarray(rows).T,strict=True)})
            for (group,atlas),rows in sorted(groups.items())]


def reference_cohorts():
    dev,ext,index,_ = cohorts()
    groups = defaultdict(list)
    for side,rosters in (('开发',dev),('外部',ext)):
        for task,rows in rosters.items():
            if task not in ('asd','adhd','ucla','nyu'):
                continue
            seen = set()
            for row in rows:
                source = row['key'].split('/')[0]
                main = ATLAS_ORDER['adhd' if task=='nyu' else task]
                atlas = next(a for a in main if 'series' in row or a in index[row['key']]['atlases'])
                _,fc,_ = atlas_fc(row,atlas,index,seen,None)
                upper = fc.numpy()[np.triu_indices(len(fc),1)]
                name = source if task=='asd' and side=='开发' else row['site'] if task!='ucla' or side=='外部' else 'UCLA'
                groups[side,name,atlas,source].append(float(upper.mean(dtype=np.float64)))
                groups[side,name,'主图谱合计',source].append(float(upper.mean(dtype=np.float64)))
    return [dict(scope=s, group=g, atlas=a, n=len(values), r=qtile(values),
                 gsr=SOURCES.get(src,('未知',None))[0], evidence=SOURCES.get(src,('未知',None))[1])
            for (s,g,a,src),values in sorted(groups.items())]


def main():
    os.umask(0o077)
    out = reference_cohorts()
    write(OUT/'evaluation-fc.json',out)
    data = Clean()
    data.use_double_holdout('Clean+ABCD',design=True)
    assert len(data.train)==12809 and len(data.validation)==191
    raw = data.abcd.source
    tri = np.triu_indices(268,1)
    draw = sorted(np.random.default_rng(11).choice(len(raw),20,replace=False))
    z = np.stack([raw[i] for i in draw])
    upper = z[:,tri[0],tri[1]]
    check = dict(n=len(z),all_diagonal_positive_inf=bool(np.isposinf(np.diagonal(z,axis1=1,axis2=2)).all()),
                 max_abs_offdiag_fisher_z=float(np.abs(upper).max()),
                 pearson_range=[float(np.tanh(upper).min()),float(np.tanh(upper).max())])
    write(OUT/'abcd-fisher.json',check)
    age = np.asarray(data.abcd.file['Age']).ravel()
    runs = np.asarray(data.abcd.file['run_usable']).ravel()
    assert len(age)==len(runs)==len(raw)
    groups = defaultdict(list)
    abcd = []
    for i,person in enumerate(data.train,1):
        dataset = person.split('/')[0]
        for atlas,tensor,_ in data.views(person):
            fc = tensor.numpy()
            tx = np.triu_indices(len(fc),1)
            upper = np.asarray(fc[tx],dtype=np.float64)
            avg,sd = float(upper.mean()),float(upper.std())
            assert sd>0 and np.isfinite(avg)
            centered = upper - avg
            standard = centered / sd
            groups[dataset,atlas].append((avg,sd,centered.mean(),centered.std(),standard.mean(),standard.std()))
            if dataset=='ABCD':
                ix = data.abcd.index[person]
                abcd.append((avg,float(age[ix]),float(runs[ix]),low_rows(fc,tx)[5]))
        if i%250==0:
            write(OUT/'fc-progress.json',dict(stage='training_fc',done=i,total=len(data.train)))
    assert len(abcd)==9092
    links = []
    ordered = np.asarray(abcd)
    for label,other in zip(('Age','run_usable','低均值行数'),ordered[:,1:].T,strict=True):
        keep = np.isfinite(ordered[:,0]) & np.isfinite(other)
        r,p = spearmanr(ordered[keep,0],other[keep])
        links.append(dict(field=label,n=int(keep.sum()),rho=float(r),p_value=float(p)))
    write(OUT/'training-fc.json',dict(n=len(data.train),split_sha256=digest(data.split_path),
                                      summaries=summaries(groups),spearman=links,
                                      preprocessing=SOURCES))
    write(OUT/'fc-progress.json',dict(stage='complete',done=len(data.train),total=len(data.train)))


if __name__ == '__main__':
    main()
