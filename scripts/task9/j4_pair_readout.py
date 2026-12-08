"""J4 paired-edge reconstruction against a training-only joint PCA64."""

from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
import torch

from train_j4_priority import SOURCE, audit, source_with_device
from weekend11 import J4_JOBS

D = Path(__file__).resolve().parent


def load_pair_model(weight):
    weight = Path(weight).resolve()
    checkpoint = torch.load(weight, map_location='cpu', weights_only=False, mmap=True)
    os.environ['J4_SEED'] = str(checkpoint.get('config', {}).get('seed', 11))
    sys.argv = [str(SOURCE), 'smoke']
    setup, marker, _ = source_with_device().partition('if not smoke:torch.cuda.set_per_process_memory_fraction(.85)')
    assert marker
    context = {'__name__': 'j4_readout', '__file__': str(SOURCE)}
    exec(compile(setup, str(SOURCE), 'exec'), context)
    model = context['Joint']().eval()
    model.load_state_dict(checkpoint['model'])
    return context, model


def assess(context, model):
    geo, data, seed = (context[key] for key in ('geo', 'data', 'seed'))
    cohorts = context['cohorts']
    validation = context['va']
    assert not set(validation) & set(context['tr'])
    groups = defaultdict(list)
    for person in validation:
        views = data.views(person)
        rng = np.random.RandomState(seed(context['run_seed'], person, 0, 'J4'))
        order = rng.choice(len(views), 2, replace=False)
        pair = tuple(views[i][0] for i in order)
        groups[person.partition('/')[0], tuple(sorted(pair))].append((person, pair, rng.randint(4)))

    def vector(lookup, pair):
        return np.concatenate([lookup[a].numpy()[geo.tri[len(lookup[a])]] for a in pair])

    errors = []
    dropped = 0
    counts = []
    for (dataset, pair), scores in groups.items():
        raw = []
        for person in context['tr']:
            if not person.startswith(dataset + '/'):
                continue
            fc = {a:x for a,x,_ in data.views(person) if a in pair}
            if len(fc) == 2:
                raw.append(vector(fc, pair))
        counts.append({'dataset': dataset, 'atlas_pair': pair, 'training_people': len(raw), 'validation_people': len(scores)})
        if len(raw) < 65:
            dropped += len(scores)
            continue
        pca = PCA(n_components=64, svd_solver='randomized', random_state=11).fit(np.stack(raw))
        del raw
        V, mean = pca.components_, pca.mean_
        for person, order, quadrant in scores:
            fc = {a:x for a,x,_ in data.views(person) if a in pair}
            y = vector(fc, pair)
            visible, held_out = zip(*(geo.main(cohorts[dataset], len(fc[a]), quadrant) for a in pair))
            cols = np.concatenate(visible)
            coefficient = np.linalg.lstsq(V[:, cols].T, (y-mean)[cols], rcond=1e-7)[0]
            predicted = mean + coefficient @ V
            first = len(visible[0])
            observed = [np.mean((x[i]-z[i])**2) for x,z,i in zip((y[:first],y[first:]),
                        (predicted[:first],predicted[first:]),held_out)]
            value, pred = model(person, 0)
            assert len(pred) == len(order) == 2
            errors.append([float(value), float(np.mean(observed))])
    result = {'n':len(errors), 'validation_total':len(validation), 'excluded_pca_fit_lt_65':dropped,
              'rank':64, 'training_only_fit':True, 'same_scored_edges':True, 'groups':counts}
    if errors:
        a, b = np.asarray(errors).T
        delta = a-b
        draws = np.random.default_rng(11).integers(0,len(delta),(2000,len(delta)))
        result.update(j4_mse=float(a.mean()), pca_mse=float(b.mean()), mse_difference=float(delta.mean()),
                      ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                      beats_joint_pca=bool(not dropped and delta.mean()<0))
    return result


def main():
    tag = sys.argv[1]
    if tag=='--audit-saved-e1':
        context,model=load_pair_model(SOURCE.parent/'J4/train/last.pt')
        context['dump'](D/'j4-saved-e1-cpu.json',audit(model,context['va'][0]))
        return
    assert tag in J4_JOBS
    output = D/'eval'/tag/'joint-pca.json'
    if output.is_file():
        return
    checkpoint = D/'jobs'/tag/'train/epoch_020.pt'
    context,model=load_pair_model(checkpoint)
    with torch.inference_mode():
        context['dump'](output,assess(context,model))


if __name__ == '__main__':
    main()
