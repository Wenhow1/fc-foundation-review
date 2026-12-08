import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
job=Path('/root/autodl-tmp/fc/runs/task6-fullwidth-fixed-regions-20261202')
out=job/'results'
code=job/'code'
sys.path.insert(0,str(code))
import dev20_h1 as h
import numpy as np
from sklearn.metrics import roc_auc_score
src=Path('/root/autodl-tmp/fc/runs/task6-dev20-full')

def event(state,**meta):
    r=dict(state=state,pid=os.getpid(),time=time.time(),**meta)
    h.write(out/'queue.json',r)
    with (out/'events.jsonl').open('a') as f: f.write(json.dumps(r)+'\n')

def capacity():
    cg=Path('/sys/fs/cgroup')
    memory_free=int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text())
    cpu_pressure=float((cg/'cpu.pressure').read_text().splitlines()[0].split('avg10=')[1].split()[0])
    return memory_free>12*1024**3 and cpu_pressure<15

def audit(folder):
    import csv
    rows=list(csv.DictReader((folder/'fold_metrics.csv').open()))
    assert len(rows)==10
    for fusion in ('P','R'):
        seen=set()
        for row in [r for r in rows if r['fusion']==fusion]:
            fold=int(row['fold'])
            base=folder/f'fold{fold}'/fusion
            sample=h.read(base/'refit/result.private.json')
            select=h.read(base/'selection.private.json')
            assert not seen.intersection(sample['eval']) and not set(select['train']).intersection(sample['eval'])
            seen.update(sample['eval'])
            fit=sample['fits'][0]
            p=np.array(fit['eval_p']); y=np.array(sample['eval_y'])
            assert np.isclose(roc_auc_score(y,p), float(row['AUC']),rtol=1e-13)
            assert np.isclose(((p>=.5)==y).mean(),float(row['ACC_05']),rtol=1e-13)
            assert len(set(fit['selected_roi_ids_1based']))==select['K']==fit['k']
            assert sorted(fit['selected_roi_ids_1based'])==sorted(i+1 for i in h.read(base/'refit/ranking.private.json')['ranking_0based'][:select['K']])
        assert len(seen)==h.read(folder/'done.json')['n']
    h.write(folder/'audit.json',dict(independently_recomputed=True,folds=5,fusions=['P','R'],n_per_fusion=len(seen)))

os.umask(0o077)
with (out/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        for mode,task in [('smoke','ucla'),('train','ucla'),('train','adhd'),('train','asd')]:
            while not capacity():
                event('waiting_for_cpu_or_memory',mode=mode,task=task)
                time.sleep(60)
            event('running',mode=mode,task=task)
            subprocess.run([sys.executable,str(code/'fullwidth_fixed_regions.py'),'--source',str(src),'--output',str(out),'--task',task,'--mode',mode],check=True)
            audit(out/mode/task)
            event('verified',mode=mode,task=task)
        event('done')
    except Exception:
        event('failed',mode=mode,task=task,error=traceback.format_exc())
        raise
