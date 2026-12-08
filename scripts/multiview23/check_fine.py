"""Read actual training views on CPU, verifying both fine-scale variants and the M1 feature layout."""
import json
import os
from pathlib import Path
import torch
from runtime23 import DATA,INDEX,Model,config,arm_matrices,prepare,worker
from model23 import B_SCALE_SIZES
from check23 import same_graph

def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    models={a:Model(config('C0'),a).eval() for a in ('M5','M6')}
    original=Model(config('C0'),'M1').eval()
    ref=original.encoder.input.statistics.weight
    for arm,m in models.items():
        k=sum(B_SCALE_SIZES[arm]);w=m.encoder.input.statistics.weight
        assert torch.equal(w[:,:5],ref[:,:5]) and torch.equal(w[:,5+3*k:],ref[:,401:401+len(B_SCALE_SIZES[arm])])
        for b in range(3):assert torch.equal(w[:,5+b*k:41+b*k],ref[:,5+b*132:41+b*132])
        for name,value in original.encoder.state_dict().items():
            if name!='input.statistics.weight':assert torch.equal(m.encoder.state_dict()[name],value)
    checked={};seen=set();backward=set()
    for row in worker.read(DATA/'index.private.json'):
        if row['split']!='train':continue
        ds=row['dataset']
        if all(ds+'/'+a in checked for a in row['atlases']+(['AAL116sphere'] if 'additional' in row else [])):continue
        for atlas,fc,xyz in worker.views(row,DATA,seen):
            cell=ds+'/'+atlas
            if cell in checked:continue
            mk=worker.mask(row,atlas,fc,1);ij=mk.triu(1).nonzero().T
            altered=fc.clone();altered[mk]=-fc[mk];assert not torch.equal(altered,fc)
            baseline=arm_matrices(cell,'M1')
            for arm,model in models.items():
                mat=arm_matrices(cell,arm)
                assert [m.shape[1] for m in mat]==list(B_SCALE_SIZES[arm])
                assert all(torch.equal(a,b) for a,b in zip(mat[:3],baseline[:3]))
                g,g2=[prepare(x,mk,xyz,mat,arm) for x in (fc,altered)]
                same_graph(g.fine,g2.fine)
                k=sum(B_SCALE_SIZES[arm]);s=len(mat)
                x=g.fine.x;assert x.shape==(len(fc),5+3*k+s+3)
                assert torch.equal(x[:,5+2*k:5+3*k].bool(),x[:,5+k:5+2*k]==0)
                assert torch.equal(x[:,5+3*k:-3].bool(),torch.stack([m.sum(1)==0 for m in mat],1))
                assert torch.equal(x[:,-3:],xyz)
                with torch.no_grad():
                    y=model(g,ij);assert torch.isfinite(y).all() and torch.equal(y,model(g2,ij))
                if arm not in backward:
                    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
                    (model(g,ij)-fc[tuple(ij)]).square().mean().backward()
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                    old=model.encoder.input.statistics.weight.detach().clone()
                    opt.step()
                    assert not torch.equal(old,model.encoder.input.statistics.weight)
                    backward.add(arm)
            checked[cell]=len(fc)
    assert set(checked)==set(INDEX) and len(checked)==26 and len(backward)==2
    print(json.dumps(dict(retained_M1_initial_weights_identical=True,cells=checked,input_output_invariance_checks=2*len(checked),cpu_backward=sorted(backward),
        parameters={a:sum(p.numel() for p in m.parameters()) for a,m in models.items()})),flush=True)
if __name__=='__main__':main()
