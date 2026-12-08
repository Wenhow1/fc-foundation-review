"""Check the registered whole-scan operation and report its mask-order consequence."""
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

from external16.protocol import write
from task22.registry import OUT
from task22.zscore import normalize, SCALE, torch, upper


def main():
    fc=torch.tensor([[1.,.12,.31,.21],[.12,1.,.54,.27],[.31,.54,1.,.43],[.21,.27,.43,1.]])
    a=normalize(fc)
    i,j=upper(len(fc),fc.device)
    values=a[i,j].double()
    assert abs(values.mean())<1e-8 and abs(values.std(unbiased=False)-SCALE)<1e-8
    assert torch.equal(a,a.T) and torch.equal(a.diag(),torch.ones(len(fc)))
    assert torch.equal(fc.diag(),torch.ones(len(fc)))
    changed=fc.clone()
    changed[0,1]=changed[1,0]=.73
    visible=a[i,j].clone()
    visible[0]=0.
    reencoded=normalize(changed)[i,j]
    reencoded[0]=0.
    raw_mask_shift=(visible-reencoded).abs().max()
    assert raw_mask_shift>0
    altered_in_space=a.clone()
    altered_in_space[0,1]=altered_in_space[1,0]=500.
    standardized=altered_in_space[i,j].clone()
    standardized[0]=0.
    assert torch.equal(visible,standardized)
    for unsupported in (torch.ones(4,4),torch.full((4,4),float('nan'))):
        try:
            normalize(unsupported)
        except ValueError:
            continue
        raise AssertionError('invalid FC was accepted')
    write(OUT/'zscore-audit.json',dict(state='complete',expected_sd=SCALE,observed_sd=float(values.std(unbiased=False)),
          offdiag_mean=float(values.mean()),symmetric=True,diag=1.,zero_sd_rejected=True,
          raw_hidden_edge_visible_max_shift=float(raw_mask_shift),normalized_hidden_edge_visible_max_shift=0.))


if __name__=='__main__':
    os.umask(0o077)
    main()
