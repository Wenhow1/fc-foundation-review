"""Compare signed cosine identity margins for fixed ROI readouts. No classifier or fit."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from run_abide_encoded_pair import cohort, csv_rows, read, sha
from run_seed_deployment import features


def tsv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def cosine(g, p):
    def unit(x):
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        assert np.all(np.isfinite(norm) & (norm > 0))
        return x / norm
    return unit(g) @ unit(p).T


def scores(matrix):
    n = len(matrix)
    same = matrix.diagonal().mean()
    off = (matrix.sum()-matrix.trace())/(n*(n-1))
    return dict(same=float(same), shuffled=float(off), gap=float(same-off))


def run(out):
    base = out.parent
    trajectory = base/'glasser_matched_epoch10_20261112'
    historical = base/'abide_encoded_pair_436_20261112'
    rows, roster, prior = cohort(historical)
    cfg = read(historical/'protocol.json')
    assert roster == cfg['roster_sha256'] and len(rows)==436
    assert sha(trajectory/'hcp/epoch_010.pt')==cfg['checkpoint_sha256']
    protocol = read(out/'paired_readout_436.json')
    files = [out/'sleuth_W.tsv',out/'power264_sleuth_W.tsv']
    for name, file in zip(('Glasser','Power'), files):
        assert sha(file)==protocol[name]
    gl, pw = map(tsv, files)
    atlas = tsv(trajectory/'configs/glasser_cabnp/cortical_rows.tsv')
    atlas.sort(key=lambda r:int(r['ABIDE_row_1based']))
    for i,(a,b) in enumerate(zip(gl,atlas,strict=True),1):
        assert i==int(a['ABIDE_row'])==int(b['ABIDE_row_1based']) and a['ROI']==b['ROI'] and a['volume_key']==b['volume_key']
    mapping = base/'power_network_map_20261112/mapping.tsv'
    assert sha(mapping)=='d60ba43ae11f765e7ea1dd7ca9f9f26e598e89d30bfa9e728a80aeb6f0442134'
    groups=torch.zeros(264,12)
    for i,(a,b) in enumerate(zip(pw,tsv(mapping),strict=True)):
        assert int(a['Power_row'])==int(b['row'])==i+1 and all(a[k]==b[k] for k in 'xyz')
        if int(b['network']):
            groups[i,int(b['network'])-1]=1
    assert groups.sum()==79
    index = base/'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(index)==read(prior/'freeze.json')['view_index']
    sources={(r['atlas'],r['SUB_ID']):r for r in csv_rows(index)}
    hg=np.load(trajectory/'probe_010/ABIDE.features.private.npy',mmap_mode='r')
    hp=features(base,rows,sources,trajectory,10,'Power264',264,False,power_groups=groups)
    assert digest(hg)==read(historical/'result.json')['feature_sha256']['Glasser360']
    assert digest(hp)=='a244b060a560c977a9fab2192ec5c0ff552e3326c1366454cbf9a16b6a888b6c'
    pooled={}
    for name,h,meta in [('Glasser',hg,gl),('Power',hp,pw)]:
        h=h.reshape(len(rows),len(meta),32).astype(float)
        w=np.array([float(r['W']) for r in meta])
        assert min(w)>=0
        np.testing.assert_allclose(w.sum(),1)
        pooled[name+'_WM']=w @ h
        pooled[name+'_mean']=h.mean(axis=1)
        np.testing.assert_allclose(pooled[name+'_WM'],(w[None,:,None]*h).sum(1),atol=1e-13)
    ids=[r['id'] for r in rows]
    np.savez(out/'readouts.private.npz',ids=ids,**pooled)
    sims={k:cosine(pooled['Glasser_'+k],pooled['Power_'+k]) for k in ('WM','mean')}
    res={k:scores(m) for k,m in sims.items()}
    diff=sims['WM']-sims['mean']
    delta=scores(diff)['gap']
    np.testing.assert_allclose(delta,res['WM']['gap']-res['mean']['gap'],atol=1e-14)
    rng=np.random.default_rng(1114)
    n=len(rows)
    fold=np.array([r['fold'] for r in rows])
    weights=np.zeros((2000,n))
    for f in range(5):
        which=np.flatnonzero(fold==f)
        weights[:,which]=rng.multinomial(len(which),np.ones(len(which))/len(which),size=2000)
    def boot(m):
        diag=m.diagonal()
        paired=weights @ diag/n
        sq=weights**2
        shuffled=((weights @ m * weights).sum(1)-sq@diag)/(n*n-sq.sum(1))
        return np.quantile(paired-shuffled,[.025,.975]).tolist()
    for k,m in sims.items():
        res[k]['gap_ci']=boot(m)
    sites={r['SUB_ID']:r['site'] for r in csv_rows(base/'abide_person_inventory_20261111/people.private.csv')}
    site=np.array([sites[i] for i in ids])
    assert all(site)
    mask=site[:,None]==site[None,:]
    np.fill_diagonal(mask,False)
    valid=mask.sum(1)>0
    sensitivity={}
    for k,m in sims.items():
        shuffled=(m*mask).sum(1)[valid]/mask.sum(1)[valid]
        sensitivity[k]=float((m.diagonal()[valid]-shuffled).mean())
    result=dict(n=n,ordered_mismatch_pairs=n*(n-1),metrics=res,delta=delta,delta_ci=boot(diff),
                within_site_n=int(valid.sum()),within_site_gaps=sensitivity,
                within_site_delta=sensitivity['WM']-sensitivity['mean'],roster_sha256=roster,
                protocol_sha256=sha(out/'paired_readout_436.json'),script_sha256=sha(Path(__file__)))
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path.cwd())
