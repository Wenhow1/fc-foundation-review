import json,os,sys
from pathlib import Path
Q=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Q))
from common116 import bind,torch
from v2_train import Clean
from v2_release import GEOMETRY
model,build,ck,*_=bind('C3ns-s11-half')
model.eval()
data=Clean();data.use_double_holdout('Clean',design=True)
report=[]
with torch.inference_mode():
    key=data.validation[0]
    for atlas,fc,xyz in data.views(key):
        mask=torch.from_numpy(data.masks[key,atlas])
        pairs=mask.triu(1).nonzero().T
        cell=key.split('/')[0]+'/'+atlas
        def observe(x):
            g=build(GEOMETRY.get(cell,cell),x,xyz,mask,torch.Generator().manual_seed(11),True)
            z=model.encode([g])[0]
            u,v=z[pairs[0]],z[pairs[1]]
            pred=model.decoder(torch.cat((u+v,(u-v).abs(),u*v),1))
            return (g[1],g[2].x,g[2].edge_index,g[2].edge_attr,pred)
        base=observe(fc)
        changed=fc.clone()
        vals=torch.rand(pairs.shape[1],generator=torch.Generator().manual_seed(25))*2-1
        changed[pairs[0],pairs[1]]=vals
        changed[pairs[1],pairs[0]]=vals
        assert all(torch.equal(a,b) for a,b in zip(base,observe(changed)))
        i,j=(~mask).triu(1).nonzero()[0]
        visible=fc.clone();visible[i,j]=visible[j,i]=-.75 if fc[i,j]>0 else .75
        pos=observe(visible)
        delta=float((pos[-1]-base[-1]).abs().max())
        assert delta>0 and not torch.equal(base[3],pos[3])
        report.append(dict(atlas=atlas,hidden_edges=len(vals),hidden_max_diff=0,visible_output_change=delta))
(Q/'task25/leak.json').write_text(json.dumps(report))
