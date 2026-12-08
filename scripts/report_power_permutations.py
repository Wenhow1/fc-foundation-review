"""Recompute all AUROCs from held-out probabilities, then rank the prespecified map."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from permute_power_networks import assignment, cohort, read, sha
from verify_abide_raw_pair import concordance


def report(out):
    cfg=read(out/'protocol.json')
    people,_,_=cohort(out)
    y=np.array([r['y'] for r in people])
    folds=np.array([r['fold'] for r in people])
    old=out.parent/'power_network_map_20261112'
    with (old/'mapping.tsv').open() as handle:
        labels=np.array([int(r['network']) for r in csv.DictReader(handle,delimiter='\t')])
    seeds=list(range(cfg['first_permutation_seed'], cfg['first_permutation_seed']+cfg['n_permutations']))
    expected_replay=[0,seeds[0],seeds[-1]]
    assert list(map(int,(out/'replay.log').read_text().split()))==expected_replay
    maps=[]
    for seed in [0]+seeds:
        entry=read(out/f'map_{seed}.json')
        assert entry['seed']==seed
        _,digest=assignment(labels,seed)
        assert entry['map_sha256']==digest
        p=np.load(out/f'map_{seed}.private.npy')
        auc=[float(concordance(p,np.flatnonzero((folds==k)&(y==1)),
                                 np.flatnonzero((folds==k)&(y==0))).mean()) for k in range(5)]
        np.testing.assert_allclose(auc,entry['scores']['AUROC_per_fold'],rtol=0,atol=1e-14)
        maps.append({'seed':seed,'map_sha256':digest,'AUROC':entry['scores']['AUROC'],
                     'AUROC_per_fold':auc,'C_by_fold':entry['C']})
    assert len(set(m['map_sha256'] for m in maps))==len(maps)
    true=maps[0]['AUROC']
    random=np.array([m['AUROC'] for m in maps[1:]])
    assert true==read(old/'results.json')['metrics']['Power_on']['AUROC']
    count=int((random>=true).sum())
    result={'n_subjects':len(y),'protocol_sha256':sha(out/'protocol.json'),'map_sha256':cfg['mapping_sha256_power'],
            'fit_code_sha256':sha(out/'permute_power_networks.py'),'real':true,
            'off':read(old/'results.json')['metrics']['Power_off']['AUROC'],
            'n_random':len(random),'n_random_ge_real':count,'ties':int((random==true).sum()),
            'rank_with_real':count+1,'one_sided_p':(count+1)/(len(random)+1),'random_mean':float(random.mean()),
            'random_quantiles_0_025_50_975_100':np.quantile(random,[0,.025,.5,.975,1]).tolist(),
            'all_fold_metrics_replayed':True,'fresh_refits_bitwise_identical_for':expected_replay,'maps':maps}
    retries = {}
    for path in sorted(out.glob('retry_*.log')):
        messages = [line for line in path.read_text().splitlines() if 'Newton' in line]
        if messages:
            seed = seeds[int(path.stem.split('_')[1])-1]
            retries[str(seed)] = messages
    result['same_objective_solver_fallbacks'] = retries
    result['retry_script_sha256'] = sha(out/'retry_power_permutation.py')
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    report(p.parse_args().out.resolve())
