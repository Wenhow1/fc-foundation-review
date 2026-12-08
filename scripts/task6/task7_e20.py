"""Consume completed Task 7 checkpoints locally on CPU and fit the registered heads."""
import fcntl,json,os,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SCHOOL=not str(ROOT).startswith('/root/')
BASE=ROOT.parent
read=lambda p:json.loads(p.read_bytes())

def evaluate(folder):
    import torch
    import dev20_features as f
    import dev20_fullwidth as head
    import dev20_h1 as h
    if SCHOOL:
        from school_e20_readouts import runtime,RUNTIME,TASK6
        runtime()
        f.RUNTIME,f.ORIGINAL=RUNTIME,TASK6
        manifest=TASK6/'dev20-heads/manifest.json'
    else:
        f.setup_runtime()
        manifest=BASE/'task6-dev20-full/manifest.json'
    sys.path.insert(0,str(ROOT))
    ck=folder/'epoch_020.pt'; cfg=read(folder/'done.json')['config']
    sha=f.digest(ck); state=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
    assert state['config']==cfg and state['epoch']==20 and state['step']==(16020 if cfg['cohort']=='design-abcd' else 4660)
    for name,digest in cfg['source'].items():assert f.digest(ROOT/name)==digest
    from formal_bn import FormalBN
    from v2_model import V2
    from school_v2_probes import make_model
    arm=cfg['arm']
    model=V2(arm) if arm=='noSim' else (make_model(arm) if arm=='pretrain-1L' else FormalBN(arm,'region'))
    if cfg['decoder']=='linear':model.decoder[-1]=torch.nn.Identity()
    model.load_state_dict(state['model'],strict=True);model.eval().requires_grad_(False)
    f.MAP_DIR=f.RUNTIME/'runs/arch25/task5/a0/whole-AAL116-1'
    f.ARM=arm
    f.E20_SHA=sha; f.checkpoint=lambda:(model,cfg)
    os.environ['E1_CHECKPOINT_SHA']=sha
    job=folder/'development';job.mkdir(exist_ok=True)
    assert f.digest(manifest)=='39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66'
    if not (job/'manifest.json').exists():os.link(manifest,job/'manifest.json')
    for part in ('features','coverage','feature-status'):(job/part).mkdir(exist_ok=True)
    for task in ('ucla','adhd','asd'):
        rows,maps=f.approved_rows(job,task)
        f.extract(job,task,rows,rows,maps)
        head.run(task,job,True)
        if task=='adhd':head.run(task,job,True,within=True)
    if not SCHOOL and arm=='full' and cfg['seed']==11:
        from task7_rest import run as rest
        rest(job, model, sha)
        if cfg['cohort']=='design-clean':
            from task7_label_efficiency import run as labels
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                for task in ('ucla','adhd','asd'): labels(job,task)
    h.write(job/'complete.json',dict(checkpoint=sha,seed=cfg['seed'],decoder=cfg['decoder']))

if __name__=='__main__':
    os.umask(0o077);os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if len(sys.argv)>1:evaluate(Path(sys.argv[1]))
    else:
        from pathlib import Path
        with (ROOT/'ops7/eval.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                for done in sorted((ROOT/'train').glob('design-region-v1/*/stable/*/*/*/done.json')):
                    folder=done.parent
                    if not any((folder/'development'/f).exists() for f in ('complete.json','failed.json')):
                        result=subprocess.run([sys.executable,'-Bu',__file__,str(folder)])
                        if result.returncode:
                            (folder/'development').mkdir(exist_ok=True)
                            (folder/'development/failed.json').write_text(json.dumps({'returncode':result.returncode}))
                time.sleep(60)
