"""Reuse the registered H1 classifier and compute paired differences from held-out probabilities."""
import csv
import fcntl
import os
from pathlib import Path
import sys

from budget_runner import ABCD, OPS, REL, ROOT, read, save, sha, wait_dependencies

TAG='abcd-budget4660'
JOB=ROOT.parent/('task6-dev20-'+TAG)
REF_JOB=ROOT.parent/'task6-dev20-full'


def predictions(job,task,mode):
    with (job/'results'/task/'private/predictions.csv').open() as fp:
        rows=[r for r in csv.DictReader(fp) if r['fusion']==mode and r['source']=='outer_test']
    values={(r['person'],int(r['fold']),int(r['y'])):float(r['probability']) for r in rows}
    if len(values)!=len(rows):
        raise ValueError("Duplicate person/fold/label in saved outer predictions")
    return values


def paired(task,mode,expected,reference):
    import numpy as np
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    new,old=predictions(JOB,task,mode),predictions(REF_JOB,task,mode)
    assert new.keys()==old.keys() and len(new)==expected['people']==reference['people']
    rng=np.random.default_rng(11)
    boot=np.zeros(2000)
    raw=np.zeros(2)
    for fold in range(5):
        ids=sorted(k for k in new if k[1]==fold)
        labels=np.asarray([k[2] for k in ids])
        neg,pos=np.flatnonzero(labels==0),np.flatnonzero(labels==1)
        n,m=len(neg),len(pos)
        idx=np.column_stack((rng.choice(neg,(2000,n)),rng.choice(pos,(2000,m))))
        for j,model in enumerate((old,new)):
            prob=np.asarray([model[k] for k in ids])
            raw[j]+=roc_auc_score(labels,prob)/5
            ranks=rankdata(prob[idx],axis=1)
            boot+=(1 if j==1 else -1)*(ranks[:,n:].sum(1)-m*(m+1)/2)/(m*n*5)
    np.testing.assert_allclose(raw,[reference['AUC_mean'],expected['AUC_mean']],atol=1e-10,rtol=0)
    return dict(people=len(new),reference_auc=float(raw[0]),equal_updates_abcd_auc=float(raw[1]),
                delta_auc=float(raw[1]-raw[0]),ci95=np.quantile(boot,[.025,.975]).tolist(),
                stratification='paired within fold and label',draws=2000,seed=11)


def main():
    wait_dependencies('readout')
    training=ROOT/'train'/REL
    cfg=read(training/'done.json')['config']
    assert cfg['split']==ABCD and cfg['budget']['people_presentations']==74340
    signed=sha(training/'epoch_020.pt')
    os.environ.update(FC_DEV20_VARIANT=TAG, FC_DEV20_CHECKPOINT_SHA=signed, CUDA_VISIBLE_DEVICES='',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    sys.path.insert(0,str(ROOT/'readout'))
    from dev20_cpu import run_lane,write_state
    from dev20_manifest import build
    from dev20_verified_export import export
    job_ops=JOB/'ops'
    job_ops.mkdir(parents=True,exist_ok=True)
    with (job_ops/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=job_ops/'status.json'
        try:
            build(JOB,ROOT.parent.parent)
            assert sha(JOB/'manifest.json')==sha(REF_JOB/'manifest.json')
            for task in ('ucla','adhd','asd'):
                write_state(status,state='running',task=task,model=TAG)
                if not (JOB/'results'/task/'done.json').exists() and not run_lane(JOB,task):
                    raise RuntimeError('H1 failed for '+task)
                binding=read(JOB/'feature-status'/(task+'-binding.json'))
                assert binding['config']==cfg and binding['checkpoint_sha256']==signed
                rows=export(JOB,TAG,task)
                ref={r['fusion']:r for r in export(REF_JOB,'original-full',task)}
                assert {r['fusion'] for r in rows}=={'P','R'}
                output=[dict(new=r,clean=ref[r['fusion']],paired=paired(task,r['fusion'],r,ref[r['fusion']])) for r in rows]
                save(job_ops/(task+'-verified.json'),output)
            write_state(status,state='complete',checkpoint_sha256=signed,tasks=['ucla','adhd','asd'])
        except Exception as exc:
            write_state(status,state='failed',error=repr(exc))
            raise


if __name__=='__main__':
    main()
