"""Freeze a single size-preserving permutation on canonical Glasser ROI identities."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def freeze(path, data):
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Existing frozen input differs: {path}")
    else:
        with path.open('xb') as handle:
            handle.write(data)


def prepare(reference, out, seed):
    inputs = Path('configs/glasser_cabnp')
    table_path = reference/inputs/'cortical_rows.tsv'
    old = json.loads((reference/'result.json').read_text())
    assert sha(table_path.read_bytes()) == old['memberships_hash']
    with table_path.open(newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        columns = reader.fieldnames
        rows = list(reader)
    assert len(rows) == len({row['ROI'] for row in rows}) == 360
    rows.sort(key=lambda row: int(row['ABIDE_row_1based']))
    assert [int(r['ABIDE_row_1based']) for r in rows] == list(range(1,361))
    assert sorted(int(r['HCP_row_1based']) for r in rows) == list(range(1,361))
    labels = np.array([int(row['network_1based']) for row in rows])
    shuffled = np.random.Generator(np.random.PCG64(seed)).permutation(labels)
    assert Counter(labels) == Counter(shuffled) and not np.array_equal(labels,shuffled)
    sizes = [int((shuffled==i).sum()) for i in range(1,13)]
    assert min(sizes)>0
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=columns,delimiter='\t',lineterminator='\n')
    writer.writeheader()
    for row,k in zip(rows,shuffled):
        writer.writerow({**row,'network_1based':int(k),'network_name':f'random_group_{k:02d}'})
    dest = out/inputs
    dest.mkdir(parents=True, exist_ok=True)
    payload=stream.getvalue().encode()
    freeze(dest/'cortical_rows.tsv',payload)
    protocol=dict(old['config'])
    protocol.update(network_source='Global size-preserving permutation of CAB-NP cortical labels across 360 ROIs',
                    random_seed=seed, generator='numpy Generator(PCG64).permutation; canonical ABIDE row order',
                    design='Single predeclared shuffle; matched retraining and original five-fold ROI-major linear probe. Primary delta=true minus random, 2000 paired within-fold/diagnosis resamples.',
                    ABIDE_order_policy='canonical; shared named ROI permutation in HCP and ABIDE',
                    group_sizes=sizes, unchanged_assignments=int(np.sum(labels==shuffled)),
                    real_mapping_sha256=old['memberships_hash'],shuffled_mapping_sha256=sha(payload))
    freeze(dest/'experiment.json',(json.dumps(protocol,indent=2)+'\n').encode())
    return protocol


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=314159)
    args=p.parse_args()
    print(json.dumps(prepare(args.reference,args.output,args.seed)))
