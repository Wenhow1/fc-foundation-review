"""Export only pooled and paired aggregate statistics from Task 16's private files."""
from pathlib import Path

import numpy as np

from metrics import REPLICATES, balanced_bootstrap, balanced_indices, boot, evaluate_indices, intervals
from protocol import GROUPS, MODELS, METRICS, PRIMARY, TASKS, read


OUT = Path(__file__).resolve().parent
SENSITIVITY = 'C2 不含偏离种子 s13'
c2 = 'C2 去 SimSiam'
REVIEW_GROUPS = {}
for group, tags in GROUPS.items():
    REVIEW_GROUPS[group] = tags
    if group == c2:
        REVIEW_GROUPS[SENSITIVITY] = tuple(t for t in tags if t != 'C2-s13')


def accepted(path, cutoff):
    return path.is_file() and path.stat().st_mtime <= cutoff


def paired(delta, draws):
    difference = delta[:3]
    return {'delta': difference.tolist(), 'ci95': intervals(draws[:, :3])}


def summary(included, points, draws):
    observed = np.array([points[t] for t in included])
    mean = observed.mean(0)
    return dict(k=len(observed), mean=mean.tolist(),
                sd=observed.std(0, ddof=1).tolist() if len(observed) > 1 else None,
                paired={a: paired(mean - points[a], np.mean([draws[t] - draws[a] for t in included], axis=0))
                        for a in ('B11', 'Tangent') if a in draws and included != [a]})


def snapshot(cutoff):
    found={}
    for tag in MODELS:
        p=OUT/'scores'/tag/'state.json'
        if accepted(p,cutoff):
            found[tag]=read(p)
    roots=OUT/'scores'
    out=dict(cohorts={},status=found,groups=REVIEW_GROUPS,metrics=METRICS,task_labels=TASKS,
             runs={},means={},balanced={},hcp={},hcp_means={},
             sensitivity_group=SENSITIVITY, review15_replicates=REPLICATES)
    p=OUT/'cohorts.json'
    if accepted(p,cutoff):
        out['cohorts']=read(p)
    progress=OUT/'cc200-review15-status.json'
    if accepted(progress,cutoff):
        out['cc200_supplement']=read(progress)
    for task in (*PRIMARY,'asd-cc'):
        inputs={}
        for tag in MODELS:
            dest=roots/tag
            result=dest/(task+'.json')
            data=dest/(task+'.private.json')
            avail=dest/(task+'-availability.json')
            if accepted(result,cutoff) and accepted(data,cutoff):
                result_row=read(result)
                if tag=='Tangent' and result_row.get('tangent_reference')!='TG0-fixed':
                    continue
                inputs[tag]=read(data)
                out['runs'].setdefault(tag,{})[task]=result_row
            elif accepted(avail,cutoff):
                out['runs'].setdefault(tag,{})[task]={'coverage':read(avail),'unavailable':True}
        if not inputs:
            continue
        ref=next(iter(inputs.values()))
        for row in inputs.values():
            assert all(row[k]==ref[k] for k in ('keys','y','sites'))
        y = np.asarray(ref['y'])
        pred = {tag: np.asarray(row['p']) for tag, row in inputs.items()}
        for tag, row in inputs.items():
            assert row['threshold'] == .5 and row['cohort'] == task and row['model'] == tag
        full, replicates = boot([dict(y=v) for v in y], pred)
        indices = balanced_indices(y)
        balanced = evaluate_indices(y, pred, indices)
        paired_balanced = evaluate_indices(y, pred, balanced_bootstrap(indices))
        out['balanced'][task] = dict(n=indices.shape[1], original_n=len(y),
                                     cases=int(y.sum()), controls=int(len(y) - y.sum()))
        points = {tag: values[0] for tag, values in replicates.items()}
        full_draws = {tag: values[1:] for tag, values in replicates.items()}
        # Center before averaging so an unchanged minority rate and a fully
        # balanced cohort retain the exact point value through formatting.
        balanced_points = {tag: values[0] + (values - values[0]).mean(0)
                           for tag, values in balanced.items()}
        for tag, values in balanced.items():
            result = out['runs'][tag][task]
            np.testing.assert_allclose(result['metrics'], full[tag]['metrics'], atol=1e-12, rtol=0)
            assert len(full_draws[tag]) == len(values) == len(paired_balanced[tag]) == REPLICATES
            np.testing.assert_allclose(values[:, 1], values[:, 2], atol=1e-12, rtol=0)
            result['paired'] = summary([tag], points, full_draws)['paired']
            result['balanced'] = dict(n=indices.shape[1], metrics=balanced_points[tag].tolist(),
                                      ci95=intervals(values),
                                      paired=summary([tag], balanced_points, paired_balanced)['paired'])
        for label, tags in REVIEW_GROUPS.items():
            included = [tag for tag in tags if tag in replicates]
            if not included:
                continue
            value = summary(included, points, full_draws)
            value['registered'] = len(tags)
            value['balanced'] = summary(included, balanced_points, paired_balanced)
            value['balanced']['ci95'] = intervals(np.mean([balanced[t] for t in included], axis=0))
            out['means'].setdefault(label, {})[task] = value
    rest={}
    for tag in MODELS:
        p=roots/tag/'hcp.json'
        private=roots/tag/'hcp.private.json'
        if accepted(p,cutoff) and accepted(private,cutoff):
            out['hcp'][tag]=read(p)
            rest[tag]=read(private)
    if 'B11' in rest:
        anchor=rest['B11']
        ix=np.random.default_rng(11).integers(73,size=(2000,73))
        for tag,run in rest.items():
            assert run['keys']==anchor['keys'] and run['den']==anchor['den']
            den=np.asarray(run['den'])
            diff=np.asarray(anchor['errors'])-np.asarray(run['errors'])
            out['hcp'][tag]['paired_b11']=[100*diff.mean()/den.mean(),
                *np.quantile(100*diff[ix].mean(1)/den[ix].mean(1),[.025,.975])]
    for label,tags in REVIEW_GROUPS.items():
        results=[out['hcp'][t] for t in tags if t in out['hcp']]
        if not results:
            continue
        x=np.array([[r['explained'],r['mse']] for r in results])
        out['hcp_means'][label]=dict(k=len(results),registered=len(tags),mean=x.mean(0).tolist(),
                                    sd=x.std(0,ddof=1).tolist() if len(x)>1 else None)
    return out
