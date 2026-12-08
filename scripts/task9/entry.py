"""Single seed weekend entry; B, C, 400-step pilots and ABCD noSim share the registered trainer."""
from pathlib import Path
import os,sys,json,math
import torch
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
name,mode=sys.argv[1:3];arm=name.split('-')[0];held={'CC200','CC200sphere'}
pilot=arm.startswith('lambda')
kind='P2' if pilot or arm=='P2d' else 'P2plain' if arm=='center' else arm
stage=name.split('-')[1]
root=Path(os.environ.get('TASK9_STORE',str(D/'jobs')))/name
root.mkdir(parents=True,exist_ok=True)
if mode!='smoke':
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/total))
import v2_train as original
from stable_guard import evaluate
source=(D/'profile_check.py').read_text().split("if arm=='inventory':")[0]
source=source[source.index('def build('):]
import v2_model as v
from torch import nn
from torch.nn import functional as F
from formal_bn import FormalBN
lam=float(arm[6:]) if pilot else float(json.loads((D/'lambda-choice.json').read_text())['lambda']) if arm=='P2d' else 0.
source=source.replace("g.address)","g.address.to(self.position[0].weight.device))").replace("return (p@cards)/g.kept.sum(1,keepdim=True)","""p=p.to(cards.device);keep=g.kept.to(cards.device)
            if centered:
                off=keep.clone();off.fill_diagonal_(False)
                avg=(p*off).sum(1,keepdim=True)/off.sum(1,keepdim=True).clamp_min(1)
                p=p-avg*off
                return (p@cards)/keep.sum(1,keepdim=True)+self.mean_projection(avg)
            return (p@cards)/keep.sum(1,keepdim=True)""").replace("if arm!='P3':p=", "if arm!='P3':\n            p=").replace("if arm=='P2':self.delta=", "if centered:self.mean_projection=nn.Linear(1,512,bias=False)\n        if arm=='P2':self.delta=").replace("total+1e-5*","total+lam*").replace("p[i,mask,None]*self.edge","p[i,mask,None].to(cards.device)*self.edge").replace("cards[mask]","cards[mask.to(cards.device)]")
ctx=dict(globals(),arm=kind,centered=arm=='center');exec(source,ctx);Candidate=ctx['Candidate'];build=ctx['build']
from v2_release import GEOMETRY
def ratios(model,data):
    cells={}
    with torch.no_grad():
        for who in data.train:
            ds=who.split('/')[0]
            for atlas in data.rows[who]['atlases']:
                key=ds+'/'+atlas
                if key in cells:continue
                a,fc,xyz=next(x for x in data.views(who) if x[0]==atlas)
                g=build(GEOMETRY.get(key,key),fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)[2]
                cells[key]=float(model.delta[a].norm()/model.phi(g.address.to(model.delta[a].device)).norm().clamp_min(1e-8))
    return cells
src=(T/'v2_train.py').read_text()
def swap(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
if stage=='C':
    swap('    def views(self,key):','    def views(self,key):\n        return [v for v in self.unfiltered(key) if v[0] not in held]\n\n    def unfiltered(self,key):')
if kind in ('P1a05','P2','P2plain','P3'):
    swap('ROOT=Path','inputs=build\nROOT=Path')
    swap('model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)','model=Candidate().to(device)')
if kind=='zero':
    swap("        g[2].atlas_dataset", "        g=(g[0],torch.zeros_like(g[1]),g[2])\n        g[2].atlas_dataset")
if arm=='J5':swap('and args.arm != "full":','and args.arm not in ("full","noSim"):')
swap('d=isolated_directory(args,original) if repairing else original',"d=root/args.mode;cfg.update(task9=root.name,source_task9=digest(D/'entry.py'),variant=kind)")
if pilot:
    swap('            opt.step()',"""            opt.step()
            if step==400 and args.mode=='train':
                result=dict(step=step,ratios=ratios(model,data),mse=evaluate(model,data,data.validation)['val_recon'],lam=lam)
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step),d/'step400.pt')
                dump(d/'pilot.json',result);return""")
sys.argv=['v2_train.py',mode,'--stable','--decoder','tanh','--arm','noSim' if arm=='J5' else 'full','--seed',name.split('-s')[-1] if '-s' in name else '11','--batch','16','--cohort','design-abcd' if arm=='J5' else 'design-clean','--through',os.environ.get('THROUGH','20')]
exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__name__='__main__',__file__=str(T/'v2_train.py')))
