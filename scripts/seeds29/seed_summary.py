"""Report paired run-level comparisons after all six frozen evaluations exist."""
import json
from pathlib import Path
from statistics import mean
from dispatch import b, read, wait

tasks = ('asd', 'adhd', 'sz_cobre', 'sz_ucla', 'sz_pooled')


def metrics(arm):
    assert read(b / arm / 'train/done.json') == dict(epoch=20, updates=82260)
    history = read(b / arm / 'train/epochs.json')['history']
    assert len(history) == 20 and history[-1]['epoch'] == 20
    classification = read(b / 'reports' / f'allmetrics-{arm}.json')
    return dict(five_mean=mean(classification[t + '-fivefold']['AUROC'] for t in tasks),
                ASD_site=classification['asd-original']['AUROC'],
                REST2=history[-1]['hcp']['E'][1])


def main():
    wait(b / 'seeds29/four-finished.json')
    report = {}
    for seed in (11, 12, 13):
        suffix = '' if seed == 11 else f'-seed{seed}'
        e2, d512 = (metrics(base + suffix) for base in ('E2', 'D512-2L'))
        report[str(seed)] = dict(E2=e2, D512=d512, delta={k:d512[k]-e2[k] for k in e2})
    distribution = {}
    for key in report['11']['delta']:
        differences = [r['delta'][key] for r in report.values()]
        distribution[key] = dict(mean=mean(differences), minimum=min(differences), maximum=max(differences))
    report['paired_seed_summary'] = distribution
    dest = b / 'seeds29/three-seed-results.json'
    temp = dest.with_suffix('.new')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False))
    temp.replace(dest)


if __name__ == '__main__':
    main()
