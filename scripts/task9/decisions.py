from pathlib import Path
import numpy as np,json,time,os,subprocess,sys,fcntl
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False));t.replace(p)
def root(tag):return (Path('/root/task9-weekend') if tag in ('P1a05-B','J5-B') else D/'jobs')/tag
def ready(tag):
 if tag=='D0':return (D.parent/'task7-j/D0/train/done.json').exists()
 if tag in ('B12','C2','R2','C3','C4','D0'):return Path('/dev/shm/fc-task9-eval',tag+'.pt').exists()
 if tag=='R1':return (D.parent/'task7-j/R1/train-residual-v2/done.json').exists()
 return tag in ('B11','B13') or (root(tag)/'train/done.json').exists()
def screen(tag):
 b=D/'eval/B11';d=D/'eval'/tag
 x=read(d/'mse.private.json');y=read(b/'mse.private.json');assert x['keys']==y['keys']
 a=np.array(x['mse']);r=np.array(y['mse']);ix=np.random.default_rng(11).integers(0,len(a),(2000,len(a)))
 change=a.mean()/r.mean()-1;ci=np.quantile(a[ix].mean(1)/r[ix].mean(1)-1,[.025,.975])
 rest=read(d/'reconstruction.json');auc=[read(d/(t+'.json'))['ci'][0] for t in ('asd','adhd','ucla')]
 fail=change>.1 or ci[0]>.05 or rest['ci_rest'][1]<-1 or any(i[1]<-.01 for i in auc)
 return dict(decision='fail' if fail else 'advance',label='失败' if fail else 'B 仅筛查通过',mse_delta=change,ci_mse=ci.tolist(),auc_ci=auc,rest_ci=rest['ci_rest'],policy='按 12-04 预定处理')
def run():
    lock=(D/'eval-watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tags=['C2','B12','R1','R2','C3','C4','D0','B11','B13','P2plain-B','P1a05-B','P2d-B','center-B','P0-C','zero-C','P1a05-C','P2plain-C','P2d-C','center-C','J5-B']
    active={}
    while True:
        for t,p in list(active.items()):
            if p.poll() is not None:
                if p.returncode:write(D/('eval-fail-'+t+'.json'),dict(code=p.returncode))
                del active[t]
        for t in tags:
            dest=D/'eval'/t;done=dest/'complete.json'
            stopped=root(t)/'train/status.json'
            if t=='P2plain-B' and stopped.exists() and read(stopped).get('status')=='unstable' and not (D/'P2plain-screen.json').exists():
                write(D/'P2plain-screen.json',dict(decision='fail',source=str(stopped),reason=read(stopped).get('reason'),policy='按 12-04 预定处理'))
            if done.exists():
                if t.endswith('-B') and t!='J5-B' and (D/'eval/B11/complete.json').exists():
                    p=D/(t.split('-')[0]+'-screen.json')
                    if not p.exists():write(p,screen(t))
                if t in ('R1','R2') and not (D/(t+'-decision.json')).exists():
                    ok=read(dest/'reconstruction.json')['delta_rest']>=3 and sum(read(dest/(n+'.json'))['delta'][0]>=.01 for n in ('asd','adhd','ucla'))>=2
                    write(D/(t+'-decision.json'),dict(replicate=ok,seeds=[12,13] if ok else [],policy='按 12-04 预定处理'))
                continue
            if len(active)>=3 or t in active or (D/('eval-fail-'+t+'.json')).exists() or not ready(t):continue
            procs=subprocess.check_output(['ps','-eo','args'],text=True).splitlines()
            if any(x.strip().endswith('/evaluate.py '+t) for x in procs):continue
            with (D/('eval-'+t+'.log')).open('a') as log:
                active[t]=subprocess.Popen(['bash',str(D/'run.sh'),'evaluate.py',t],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT)
        time.sleep(25)
if __name__=='__main__':run()
