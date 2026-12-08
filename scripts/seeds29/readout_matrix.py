"""Validate published fold and site AUROCs and export model-by-input aggregates."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from intervals import ROOT, TASKS, PRED, original, csv_scores, read


def main():
    report = {}
    for task, protocol in [*[(t, 'fivefold') for t in TASKS], ('asd', 'original')]:
        cohort = {}
        reference = None
        for arm in ('D512-2L', 'M1'):
            full = original(arm, task, protocol)
            scores = {}
            for condition, data in [('full', full)] + [
                (name, csv_scores(PRED / name / arm / task / (protocol + '.csv')))
                for name in ('S4', 'ROI29')
            ]:
                alignment = {k: (v[0], v[1] if protocol == 'fivefold' else '') for k, v in data.items()}
                if reference is None:
                    reference = alignment
                assert reference == alignment
                people = sorted(data)
                scores[condition] = roc_auc_score([data[k][0] for k in people], [data[k][2] for k in people])
                if condition == 'full':
                    published = read(ROOT / 'reports' / f'allmetrics-{arm}.json')[task + '-' + protocol]
                else:
                    published = read(ROOT / 'stress29' / f'{condition}-{arm}-{task}.json')[protocol]['masked']
                np.testing.assert_allclose(scores[condition], published['AUROC'], rtol=0, atol=1e-14)
            cohort[arm] = scores
        report[task + '-' + protocol] = cohort
    report['five_mean'] = {
        arm: {mode: np.mean([report[t + '-fivefold'][arm][mode] for t in TASKS])
              for mode in ('full', 'S4', 'ROI29')}
        for arm in ('D512-2L', 'M1')
    }
    (ROOT / 'seeds29/readout_matrix.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
