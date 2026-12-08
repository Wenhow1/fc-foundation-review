"""Paired transformation-only rerun of the archived Glasser/Power baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

import run_abide_raw_pair as original
from audit_abide_raw_pair import ATLASES, cohort, read, sha
from classify_abide_people5 import fold_metrics, paired_interval, summarize


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def refit(arm, prior, roster, y, folds, protocol):
    logits = []
    selected = {}
    exceedance = {}
    for atlas in ATLASES:
        with np.load(prior/'stage_probe_436'/(atlas+'.features.private.npz')) as data:
            assert str(data['roster_hash']) == roster
            raw = data['raw']
        assert raw.shape == (436, (360*359 if atlas=='Glasser360' else 264*263)//2)
        if arm=='r':
            raw = np.tanh(raw.astype(np.float64))
            exceedance[atlas] = {'total':int(raw.size)}
            for threshold in (0.5,0.8):
                count = int(np.count_nonzero(np.abs(raw)>threshold))
                exceedance[atlas][str(threshold)] = {'n':count, 'fraction':count/raw.size}
        oof = np.full(len(y), np.nan)
        selected[atlas] = []
        for k in range(5):
            train, test = np.flatnonzero(folds!=k), np.flatnonzero(folds==k)
            splitter = StratifiedKFold(5, shuffle=True, random_state=20261112+k)
            inner = list(splitter.split(train,y[train]))
            oof[test], _, detail = original.one_fold(raw,y[train],train,test,inner,protocol['C_grid'])
            selected[atlas].append(detail['C'])
        assert np.isfinite(oof).all()
        logits.append(oof)
        print(arm,atlas,'completed',flush=True)
    predictions = {'Glasser':expit(original.combine(logits[0])), 'Power':expit(original.combine(logits[1])),
                   'Glasser_plus_Power':expit(original.combine(*logits))}
    scores = {}
    for name,p in predictions.items():
        m = fold_metrics(p[None],y,folds,.5)[0]
        scores[name] = {**summarize(m.mean(axis=0)), 'person_mean_log_loss':float(log_loss(y,p)),
                        'AUROC_per_fold':m[:,0].tolist(),'balanced_accuracy_per_fold':m[:,1].tolist()}
    return predictions, scores, selected, exceedance


def run(archive,out,verify):
    protocol = read(archive/'protocol.json')
    assert (protocol['bootstrap_draws'],protocol['bootstrap_seed'])==(2000,7711)
    assert archive!=out
    subjects,roster,prior = cohort(archive)
    y = np.array([s['y'] for s in subjects])
    folds = np.array([s['fold'] for s in subjects])
    old = read(archive/'result.json')
    assert roster==old['roster_sha256'] and len(y)==old['n']==436
    assert sha(Path(original.__file__))==old['fit_script_sha256']
    assert sha(archive/'protocol.json')==old['protocol_sha256']
    z,zmetrics,zc,_=refit('z',prior,roster,y,folds,protocol)
    with np.load(archive/'predictions.private.npz') as history:
        assert str(history['roster_hash'])==roster and np.array_equal(history['fold'],folds) and np.array_equal(history['y'],y)
        gate={k:{'identical':np.array_equal(p,history[k]),'max_abs':float(np.abs(p-history[k]).max())} for k,p in z.items()}
    gate['metrics_identical']=zmetrics==old['metrics']
    if not gate['metrics_identical'] or not all(gate[k]['identical'] for k in z):
        save(out/'gate_failure.json',gate)
        raise RuntimeError('Historical z replay failed; stopped before Pearson features')
    print('exact historical z gate passed',flush=True)
    r,rmetrics,rc,edges=refit('r',prior,roster,y,folds,protocol)

    def contrast(left,right,lm,rm):
        return {'AUROC':lm['AUROC']-rm['AUROC'],'ci95':paired_interval(y,folds,left[None],right[None],protocol)}
    delta={k:contrast(r[k],z[k],rmetrics[k],zmetrics[k]) for k in z}
    fusion={arm:contrast(p['Glasser_plus_Power'],p['Glasser'],m['Glasser_plus_Power'],m['Glasser'])
            for arm,p,m in [('z',z,zmetrics),('r',r,rmetrics)]}
    assert fusion['z']['ci95']==old['fusion_minus_Glasser']['AUROC_interval']
    neutral=all(abs(delta[k]['AUROC'])<=.01 and delta[k]['ci95'][0]<=0<=delta[k]['ci95'][1] for k in ('Glasser','Power'))
    results={'protocol_commit':'02844f5c2221c95d409fe3f3ea6b830b24099633','n':len(y),'asd':int(y.sum()),'roster_sha256':roster,
             'archive_hashes':{p:sha(archive/p) for p in ('protocol.json','result.json','predictions.private.npz')},
             'exact_z_replay':gate,'metrics':{'z':zmetrics,'r':rmetrics},'C':{'z':zc,'r':rc},'r_minus_z':delta,
             'fusion_minus_Glasser':fusion,'edge_thresholds':edges,'decision':'r_primary_z_sensitivity' if neutral else 'report_both',
             'versions':old['versions'],'run_script_sha256':sha(Path(__file__))}
    predpath=out/'predictions.private.npz'
    allpred={arm+'_'+k:v for arm,p in [('r',r),('z',z)] for k,v in p.items()}
    if verify:
        assert read(out/'results.json')==results
        with np.load(predpath) as first:
            for k,v in allpred.items():
                np.testing.assert_array_equal(first[k],v)
        save(out/'verification.json',{'independent_process_refit':True,'identical_oof_probabilities':6*len(y),
            'all_metrics_C_intervals_and_edge_counts_exact':True,'results_sha256':sha(out/'results.json'),
            'original_predictions_sha256':sha(archive/'predictions.private.npz'),'new_private_predictions_sha256':sha(predpath)})
    else:
        assert not predpath.exists()
        np.savez(predpath,**allpred)
        save(out/'results.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args();run(a.archive.resolve(),a.out.resolve(),a.verify)
