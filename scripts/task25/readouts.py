"""Score new endpoints on the signed design rosters, with paired differences."""
import fcntl,os,sys,time,shutil
from pathlib import Path
Q=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Q))
from task22 import readout22 as score
from task22 import reconstruction as reconstruction
from task25.arms25 import D1,Y0,Y1,RowModel,single_layer
from external16.protocol import digest,read,write
from common116 import paired_draws,task_metrics,torch,np
from v2_model import inputs
original_bind=score.bind
def bind(tag):
    if tag not in (D1,Y0,Y1):return original_bind(tag)
    path=Q/'jobs'/tag/'train/epoch_020.pt'
    ck=torch.load(path,mmap=True,map_location='cpu',weights_only=False)
    assert ck['step']==4660 and ck['config']['task11']==tag and ck['config']['seed']==11
    model=RowModel() if tag==D1 else single_layer()
    model.load_state_dict(ck['model'],strict=True);model.eval()
    return model,inputs,ck,path,None
original_predict=reconstruction.predict
def predict(model,view,pairs):
    if isinstance(model,RowModel):
        h=model.encode([view])[0]
        return model.raw_edges(h,pairs,view[0]).tanh().double()
    return original_predict(model,view,pairs)
score.CAP25 = {*score.CAP25, D1, Y0, Y1}
score.bind=bind
reconstruction.predict=predict
score.anchors=lambda tag:(Y0,) if tag==Y1 else (score.MODEL,)
def interaction():
    folders=[score.score_folder(t,False) for t in (Y1,Y0,'J5-eq-half',score.MODEL)]
    rec=[read(d/'recon.private.json') for d in folders]
    den=np.array(rec[0]['den'])
    assert all(np.array_equal(r['den'],den) for r in rec)
    e1,e0,ej,eb=[np.array(r['rest']) for r in rec]
    delta=100*(e0-e1-eb+ej)
    ix=np.random.default_rng(11).integers(0,72,(2000,72))
    out=dict(rest=float(delta.mean()/den.mean()),rest_ci=np.quantile(delta[ix].mean(1)/den[ix].mean(1),[.025,.975]).tolist(),tasks={})
    for task in score.TASKS:
        a,b,j,base=[read(d/f'{task}.private.json') for d in folders]
        assert all(all(r[k]==base[k] for k in ('keys','site','fold','y')) for r in (a,b,j))
        point=[task_metrics(r,r['p']) for r in (a,b,j,base)]
        draws=paired_draws(a,b)-paired_draws(j,base)
        out['tasks'][task]=dict(delta=(point[0]-point[1]-point[2]+point[3]).tolist(),ci=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    return out
with (Q/'task25/readout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for tag in (D1,Y0,Y1):
        while not (Q/'jobs'/tag/'train/done.json').exists():
            if (Q/'jobs'/tag/'task25-failure.json').exists():break
            time.sleep(45)
        else:
            result=score.compare(tag,publish=False)
            write(Q/'task25'/f'{tag}-result.json',result)
    if all((Q/'task25'/f'{t}-result.json').exists() for t in (Y0,Y1)):
        write(Q/'task25/interaction.json',interaction())
