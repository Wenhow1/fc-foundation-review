"""Score precomputed maps via the identical Power permutation evaluator and verifier."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
import permute_power_networks as scoring
import report_power_permutations as reporting
import run_abide_raw_pair as fitting
from retry_power_permutation import stable_base, stable_platt


def provider(out):
    bundle=scoring.read(out/'spatial_maps.json')
    ix=np.array(bundle['member_rows'])-1
    def assignment(labels,seed):
        np.testing.assert_array_equal(ix,np.flatnonzero(labels>0))
        out_labels=labels.copy()
        if seed:out_labels[ix]=bundle['maps'][str(seed)]
        np.testing.assert_array_equal(np.bincount(out_labels),np.bincount(labels))
        mat=torch.zeros(264,12)
        mat[ix,out_labels[ix]-1]=1
        return mat,hashlib.sha256(out_labels.astype('<i4').tobytes()).hexdigest()
    return assignment


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path);parser.add_argument('shard',type=int);parser.add_argument('workers',type=int)
    parser.add_argument('--replay',action='store_true');parser.add_argument('--report',action='store_true')
    a=parser.parse_args();out=a.out.resolve()
    scoring.assignment=reporting.assignment=provider(out)
    fitting.base_logits=stable_base
    fitting.platt=stable_platt
    if a.report:reporting.report(out)
    else:scoring.main(out,a.shard,a.workers,a.replay)
