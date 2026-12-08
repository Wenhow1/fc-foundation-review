"""Cross-check paired AUROC and its interval by enumerating case-control comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_abide_raw_pair import read, sha


def concordance(scores, case, control):
    diff = scores[case, None] - scores[control]
    return (diff > 0).astype(float) + 0.5 * (diff == 0)


def verify(directory):
    protocol = read(directory / 'protocol.json')
    result = read(directory / 'result.json')
    with np.load(directory / 'predictions.private.npz') as output:
        y, fold = output['y'], output['fold']
        g, gp = output['Glasser'], output['Glasser_plus_Power']
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    draws = protocol['bootstrap_draws']
    bootstrap = np.zeros(draws)
    for k in range(5):
        case = np.flatnonzero((fold == k) & (y == 1))
        control = np.flatnonzero((fold == k) & (y == 0))
        pair_delta = concordance(gp,case,control) - concordance(g,case,control)
        np.testing.assert_allclose(pair_delta.mean(),result['fusion_minus_Glasser']['AUROC_per_fold'][k],atol=1e-12)
        weights = []
        for ids in (control, case):
            size = len(ids)
            weights.append(rng.multinomial(size, np.full(size, 1/size), size=draws))
        bootstrap += ((weights[1] @ pair_delta) * weights[0]).sum(axis=1) / (5*pair_delta.size)
    interval = np.quantile(bootstrap,[.025,.975])
    np.testing.assert_allclose(interval,result['fusion_minus_Glasser']['AUROC_interval'],rtol=0,atol=1e-12)
    ok_g, ok_gp = (g>=.5)==y, (gp>=.5)==y
    counts = {'both_correct':int(sum(ok_g & ok_gp)), 'both_incorrect':int(sum(~ok_g & ~ok_gp)),
              'Glasser_incorrect_to_fusion_correct':int(sum(~ok_g & ok_gp)),
              'Glasser_correct_to_fusion_incorrect':int(sum(ok_g & ~ok_gp))}
    assert sum(counts.values()) == len(y)
    replay = (directory/'verify.log').read_text()
    assert 'Verified independent rerun, identical per-person probabilities and aggregate results.' in replay
    report = {'result_sha256':sha(directory/'result.json'), 'script_sha256':sha(Path(__file__)),
              'people':len(y), 'fresh_process_refit_OOF_exact':True,
              'independent_pairwise_bootstrap_interval':interval.tolist(), 'threshold_0_5_paired_counts':counts}
    (directory/'verification.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    verify(parser.parse_args().run.resolve())
