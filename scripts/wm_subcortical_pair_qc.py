"""Audit full-length shared and historical ABIDE-I time series. No FC inputs or outcomes."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from wm_subcortical_bold_reference import BASE, AB, roster, table


def valid(x):
    return np.isfinite(x).all(1) & (np.ptp(x, axis=1) > 1e-10)


def standard(x):
    x = x - x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def match_frames(g, d, gidx, didx):
    use = valid(g[gidx]) & valid(d[didx])
    if use.sum() < 8:
        return None
    x = standard(g[gidx[use]])
    y = standard(d[didx[use]])
    # Across anatomically nearby cortical parcels, match each donor frame to all Glasser frames.
    sim = standard(y.T) @ standard(x.T).T
    diag = sim.diagonal()
    frame_top = np.argmax(sim, axis=1) == np.arange(len(diag))
    lags = list(range(-5, 6))
    # Same interior frames for each lag, no temporal wrap-around.
    idx = np.arange(5, len(diag)-5)
    scores = [np.median(sim[idx, idx+lag]) for lag in lags]
    return dict(frame_matches=int(frame_top.sum()), frames=len(diag), same=float(np.median(diag)),
                best_lag=lags[int(np.argmax(scores))], anchors=int(use.sum()))


def dist(coords):
    return np.array([[float(r[f'{k}_mm']) for k in 'xyz'] for r in coords])


def summary(values):
    return dict(zip(('min','p25','median','p75','max'),
                    np.quantile(values, [0,.25,.5,.75,1]).tolist())) if len(values) else {}


def run(repo, private, out):
    people, keys, paths = roster(repo)
    meta = {r['FILE_ID']:r for r in table(AB/'meta/Phenotypic_V1_0b_preprocessed1.csv', ',')}
    hist = BASE.parent/'experiments/cpac966_r012_fullcv_20261021/data/manifest.csv'
    old = {r['file_id']: r for r in table(hist, ',')}
    aa_path = BASE.parent/'experiments/cpac966_augmentation_20261022/timeseries.npz'
    aal_old = np.load(aa_path)
    glasser_rows = table(repo/'configs/coordinates/ABIDE_Glasser360.tsv')
    results, qc, people_rows = {}, [], []
    fingerprints = {}
    for atlas, source in [('AAL116','shared'), ('Power264','shared'), ('CC200','PCP_noglobal'), ('AAL116','PCP_noglobal')]:
        label = atlas+'_'+source
        rows = table(repo/f'configs/coordinates/ABIDE_{atlas}.tsv')
        cortex = [r for r in rows if r['tissue']=='cortex']
        selected = [r for r in rows if r['tissue']=='subcortex']
        assert len(selected)=={'Power264':14,'CC200':13,'AAL116':12}[atlas]
        idx = np.array([int(r['fc_row'])-1 for r in selected])
        ds = cdist(dist(cortex), dist(glasser_rows))
        # Use one donor per nearest Glasser region, preferring the closest anatomical pair.
        used, pairs = set(), []
        for j in np.argsort(ds.min(1)):
            k = np.argmin(ds[j])
            if k not in used:
                pairs.append((k, int(cortex[j]['fc_row'])-1))
                used.add(k)
        gi, di = np.array(pairs).T
        counts = Counter()
        site_count, site_good = Counter(), Counter()
        signals, good_sd, all_lengths, file_hashes = [], [], [], []
        slot = defaultdict(list)
        for key in keys:
            if source=='shared' and key not in paths[atlas]:
                continue
            if source!='shared' and key not in old:
                continue
            if source=='shared':
                path = paths[atlas][key]
                d = np.asarray(np.load(path), dtype='float64')
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                r = old[key]
                assert r['dataset']=='ABIDE_I' and r['pipeline']=='cpac' and r['strategy']=='filt_noglobal'
                assert int(r['subject_id']) == people[key]
                if atlas=='CC200':
                    path = private/'cc200'/(key+'.npy')
                    receipt = json.loads(path.with_suffix('.json').read_text())
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    assert digest==receipt['npy_sha256'] and receipt['roi_labels']==[int(row['label_key']) for row in rows]
                    d = np.asarray(np.load(path),dtype='float64').T
                else:
                    d = aal_old[str(people[key])].T
                    digest = hashlib.sha256(d.T.tobytes()).hexdigest()
                assert d.shape[1]==int(r['frames'])
            assert d.shape[0] == len(rows)
            gpath = paths['Glasser360'][key]
            g = np.asarray(np.load(gpath), dtype='float64')
            file_hashes.append(key+' '+hashlib.sha256(gpath.read_bytes()).hexdigest()+' '+digest)
            assert g.shape[0]==360
            counts['paired'] += 1
            site = meta[key]['SITE_ID']
            site_count[site] += 1
            if g.shape[1]!=d.shape[1]:
                counts['length_mismatch'] += 1
                continue
            all_lengths.append(d.shape[1])
            a = d[idx]
            finite = np.isfinite(a).all(1)
            varying = valid(a)
            zero = np.all(a == 0,axis=1)
            sd = a.std(1,ddof=1)
            counts.update({'equal_length':1, 'added_all_finite_varying':int(all(varying)),
                           'glasser_all_finite_varying':int(all(valid(g))), 'added_nonfinite_rows':int(sum(~finite)),
                           'added_constant_finite_rows':int(sum(finite & ~varying)), 'added_zero_rows':int(sum(zero))})
            for j in range(len(idx)):
                slot[j].append((finite[j], varying[j],zero[j],sd[j]))
            good_sd.extend(sd[varying].tolist())
            frame = match_frames(g, d, gi, di)
            complete = bool(all(varying) and all(valid(g)))
            if complete:
                counts['complete_concatenated'] += 1
                site_good[site] += 1
            if frame:
                signals.append(frame)
            people_rows.append(dict(file_id=key, scheme=label, full_usable=int(complete),frames=d.shape[1],
                                    lag=frame['best_lag'] if frame else '', exact_frame_matches=frame['frame_matches'] if frame else ''))
        fingerprints[label] = hashlib.sha256(('\n'.join(file_hashes)+'\n').encode()).hexdigest()
        for j, r in enumerate(selected):
            a = np.asarray(slot[j])
            qc.append(dict(source=label, row=r['fc_row'], ROI=r['label'], hemisphere=r['hemisphere'],
                           n=len(a), finite=int(a[:,0].sum()), varying=int(a[:,1].sum()), all_zero=int(a[:,2].sum()),
                           median_valid_SD=np.median(a[a[:,1]==1,3])))
        results[label] = dict(counts=dict(counts), frames=summary(all_lengths), raw_SD_among_varying_added=summary(good_sd),
                              roster_and_signal_sha256=fingerprints[label], frame_matching={
                                  'n':len(signals), 'best_lag_counts':dict(Counter(s['best_lag'] for s in signals)),
                                  'exact':sum(s['frame_matches'] for s in signals), 'total':sum(s['frames'] for s in signals),
                                  'per_person_exact_fraction':summary([s['frame_matches']/s['frames'] for s in signals]),
                                  'same_frame_similarity':summary([s['same'] for s in signals])},
                              per_site={s:[site_count[s],site_good[s]] for s in sorted(site_count)})
    for path, records in [(out/'signal_by_roi.tsv',qc), (private/'pair_qc.tsv',people_rows)]:
        with path.open('w') as stream:
            writer = csv.DictWriter(stream,records[0],delimiter='\t',lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    (out/'pair_qc.json').write_text(json.dumps(dict(glasser_series=len(keys), sources=results),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo','private','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.repo,args.private,args.out)
