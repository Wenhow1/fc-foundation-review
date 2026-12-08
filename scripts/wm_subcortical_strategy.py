"""Paired global/no-global controls, one preselected ABIDE-I scan per site."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from wm_subcortical_pair_qc import AB, BASE, roster, table, standard, valid, summary


def fingerprint(x):
    x = standard(x[valid(x)])
    upper = np.triu_indices(x.shape[1], 1)
    return standard((x.T @ x)[upper][None, :])[0]


def run(repo, private, out):
    people, keys, paths = roster(repo)
    hist=table(BASE.parent/'experiments/cpac966_r012_fullcv_20261021/data/manifest.csv', ',')
    sites={}
    for row in sorted(hist,key=lambda r:r['file_id']):
        if row['file_id'] in keys:
            sites.setdefault(row['site'],row['file_id'])
    expected = [int(r['label_key']) for r in table(repo/'configs/coordinates/ABIDE_AAL116.tsv')]
    data = {a:[] for a in [*paths,'CC200']}
    inputs=[]
    aal_matches=[]
    aal_profiles=[]
    subrows=[i for i,r in enumerate(table(repo/'configs/coordinates/ABIDE_AAL116.tsv')) if r['tissue']=='subcortex']
    for site,key in sites.items():
        refs=[]
        for variant in ('filt_global','filt_noglobal'):
            p=private/'ref'/f'{key}_{variant}.1D'
            with p.open() as stream:
                labels=np.array([int(s.lstrip('#')) for s in stream.readline().split()])
            np.testing.assert_array_equal(np.sort(labels),expected)
            refs.append(np.loadtxt(p).T[np.argsort(labels)])
            inputs.append((key,variant,hashlib.sha256(p.read_bytes()).hexdigest()))
        fp=[fingerprint(x) for x in refs]
        for atlas in data:
            x = np.load(private/'cc200'/(key+'.npy')).T if atlas=='CC200' else np.load(paths[atlas][key])
            assert x.shape[1]==refs[0].shape[1]==refs[1].shape[1]
            if atlas == 'AAL116':
                good = valid(x) & valid(refs[0])
                xn, yn = np.zeros_like(x, dtype=float), np.zeros_like(refs[0])
                xn[good], yn[good] = standard(x[good]), standard(refs[0][good])
                score = xn @ yn.T
                aal_profiles.append(np.where(good[subrows,None], score[subrows], np.nan))
                aal_matches.append([(bool(good[j]), int(np.argmax(score[j])) == j,
                                     float(score[j,j])) for j in subrows])
            f=fingerprint(x)
            data[atlas].append([f @ y for y in fp])
    records={}
    for atlas, items in data.items():
        values=np.array(items)
        diff=values[:,0]-values[:,1]
        records[atlas]=dict(n=len(items),filt_global_higher=int((diff>0).sum()),filt_noglobal_higher=int((diff<0).sum()),
                            global_r=summary(values[:,0]), noglobal_r=summary(values[:,1]), global_minus_noglobal=summary(diff))
    identity=[]
    for pos,(j, matches) in enumerate(zip(subrows, zip(*aal_matches))):
        good=[v for v in matches if v[0]]
        median_profile=np.nanmedian(np.array(aal_profiles)[:,pos,:],axis=0)
        best=int(np.argmax(median_profile))
        identity.append(dict(row=j+1, n=len(good), row_is_top1=sum(int(v[1]) for v in good),
                             cohort_best_official_row=best+1, cohort_best_r=float(median_profile[best]),
                             median_same_ROI_r=float(np.median([v[2] for v in good]))))
    out.write_text(json.dumps(dict(sites=sorted(sites), atlas=records, shared_AAL_vs_official_global=identity,
                                   reference_manifest_sha256=hashlib.sha256(json.dumps(sorted(inputs)).encode()).hexdigest()),
                              indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','private','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.repo,a.private,a.out)
