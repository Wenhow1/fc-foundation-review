"""CPU-only fine-tuning draft. Unfreeze the final shared GPS block as in the F1c comparison."""
import sys,os,json,time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from fusion import Head, save, checkpoint
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable';sys.path.insert(0,str(D.parent/'task7-j'))
from native import h,f,FormalBN,inputs,legacy
assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
torch.set_num_threads(1);torch.manual_seed(11)
base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1';job=base/'development'
assert f.digest(base/'epoch_020.pt')=='51454f89dc19351180c03b540a9f6ddc531830f798aca37345db00a9560458db'
src,_=f.approved_rows(job,'asd');rs=h.roster(job,'asd',False)[1]
rows=[(r,s) for r,s in zip(rs,src) if set(('CC200','AAL116'))<=set(r['atlases'])]
assert len(rows)==718
keys=np.array([r['key'] for r,s in rows]);y=np.array([r['y'] for r,s in rows]);fold=np.array([r['fold'] for r,s in rows])
tr,va=h.inner_partition(np.flatnonzero(fold!=0),y,keys)[0]
tr,va=[np.array([next(i for i in part if y[i]==c) for c in (0,1)]) for part in (tr,va)]
assert set(tr).isdisjoint(va) and all(fold[np.r_[tr,va]]!=0)
w=torch.from_numpy(np.load(D.parent/'arch25/task5/a0/whole-AAL116-0/ABIDE-I__CC200.npy')).float()
enc=FormalBN('full','region');enc.load_state_dict(torch.load(base/'epoch_020.pt',map_location='cpu',weights_only=False,mmap=True)['model']);enc.requires_grad_(False)
for q in (enc.layers[-1],enc.norms[-1]):q.requires_grad_(True)
head=Head(w,'FB');opt=torch.optim.AdamW([{'params':[p for p in enc.parameters() if p.requires_grad],'lr':1e-5},{'params':head.parameters(),'lr':1e-4}])
graphs={};seen=set()
for i in np.r_[tr,va]:
    r,s=rows[i];assert r['key']==s['dataset']+'/'+s['id']
    views={a:inputs(s['dataset']+'/'+a,x,xyz,torch.zeros_like(x,dtype=torch.bool),None,False) for a,x,xyz in legacy.e.w.views(s,legacy.e.DATA,seen)}
    graphs[i]=[views['CC200'],views['AAL116']]
def predict(i,on):
    a,b=enc.encode(graphs[i]);return head(a[None],b[None],torch.tensor([on]))[0]
dest=Path('/dev/shm/fc-task10a-ft-smoke');dest.mkdir(exist_ok=True)
last=dest/'last.pt';hist=[]
if last.exists():
    st=torch.load(last,map_location='cpu',weights_only=False,mmap=True);head.load_state_dict(st['head']);enc.load_state_dict(st['tuned'],strict=False);opt.load_state_dict(st['optimizer']);hist=st['history']
for epoch in range(len(hist)+1,int(sys.argv[1])+1):
    start=time.monotonic();torch.manual_seed(11+epoch);enc.eval();enc.layers[-1].train();enc.norms[-1].train();head.train();opt.zero_grad()
    losses=[]
    for j,i in enumerate(tr):
        z=predict(i,j!=0);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,z.new_tensor(float(y[i])));(loss/2).backward();losses.append(float(loss))
    grad=torch.nn.utils.clip_grad_norm_(enc.parameters(),1,error_if_nonfinite=True);assert grad>0
    torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True);opt.step();head.eval();enc.eval()
    def score(ix):
        z=torch.stack([predict(i,True) for i in ix])
        return dict(n=len(ix),auc=roc_auc_score(y[ix],z.numpy()),loss=float(torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor(y[ix],dtype=z.dtype))))
    with torch.no_grad():row=dict(epoch=epoch,updates=epoch,train=score(tr),valid=score(va),gradient_last_block=float(grad),seconds=time.monotonic()-start)
    hist.append(row);tuned={n:p for n,p in enc.state_dict().items() if n.startswith(('layers.1.','norms.1.'))}
    state=dict(tuned=tuned,head=head.state_dict(),optimizer=opt.state_dict(),history=hist);checkpoint(last,state)
    checkpoint(dest/f'epoch_{epoch}.pt',state)
    if row['valid']['loss']==min(r['valid']['loss'] for r in hist):checkpoint(dest/'best.pt',state)
    save(dest/'metrics.json',hist)
if len(hist)==2:
    for name in ('last','best','epoch_1','epoch_2'):
        st=torch.load(dest/(name+'.pt'),map_location='cpu',mmap=True,weights_only=False);assert st['tuned'] and st['optimizer']['state']
    assert json.loads((dest/'metrics.json').read_bytes())==hist
    save(D/'fb-ft-smoke.json',dict(epochs=2,history=hist))
