"""Fixed-ratio sampling from the signed Clean and ABCD training rosters."""
from collections import Counter
import math

import numpy as np

from budget_schedule import roster_blocks


def batches(keys, spec, mode):
    clean = [k for k in keys if not k.startswith('ABCD/')]
    abcd = [k for k in keys if k.startswith('ABCD/')]
    if mode == 'smoke':
        assert len(clean) >= 3 and len(abcd) >= 2
        return [[(clean[:3] + [abcd[i]], i + 1)] for i in range(2)]
    assert mode == 'train' and (len(clean), len(abcd)) == (3717, 9092)
    assert len(keys) == spec['people'] == len(set(keys))
    steps = spec['total']
    # Permute each cohort uniformly, retaining unique people within each batch.
    clean_batches = roster_blocks(clean, 12, steps)
    abcd_batches = roster_blocks(abcd, 4, steps)
    rng = np.random.RandomState(11)
    mixed = []
    for a,b in zip(clean_batches,abcd_batches,strict=True):
        people = a+b
        rng.shuffle(people)
        mixed.append(people)
    counts = Counter(k for batch in mixed for k in batch)
    assert set(counts) == set(keys)
    for cohort,size in ((clean,12),(abcd,4)):
        target = steps*size/len(cohort)
        assert all(counts[k] in (math.floor(target),math.ceil(target)) for k in cohort)
    boundaries = [i*steps//20 for i in range(21)]
    return [[(people, window+1) for people in mixed[left:right]]
            for window,(left,right) in enumerate(zip(boundaries,boundaries[1:]))]


def audit():
    import hashlib
    import json

    from external16.protocol import write
    from task22.registry import CAP25, OUT, spec
    from v2_train import Clean

    data = Clean()
    data.use_double_holdout('Clean+ABCD',design=True)
    assert len(data.train)==12809 and len(data.validation)==191
    assert not set(data.train).intersection(data.validation)
    result={}
    for tag,steps in CAP25.items():
        schedule=batches(data.train,spec(tag),'train')
        assert sum(map(len,schedule))==steps
        counts=Counter(k for block in schedule for people,_ in block for k in people)
        assert all(len(people)==len(set(people))==16 and sum(k.startswith('ABCD/') for k in people)==4
                   for block in schedule for people,_ in block)
        clean=Counter(n for k,n in counts.items() if not k.startswith('ABCD/'))
        abcd=Counter(n for k,n in counts.items() if k.startswith('ABCD/'))
        result[tag]=dict(steps=steps,clean=clean,abcd=abcd,validation_overlap=0,
                         fingerprint=hashlib.sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest())
    write(OUT/'cap25-schedule-audit.json',result)


if __name__=='__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    audit()
