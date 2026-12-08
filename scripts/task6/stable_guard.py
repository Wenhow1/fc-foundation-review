"""Task 7 fixed-edge validation and terminal numerical-failure receipts."""
import os
import math
import torch
import numpy as np

@torch.no_grad()
def evaluate(model, data, keys):
    model.eval()
    people=[]
    for key in keys:
        graphs=[]
        for view in data.views(key):
            g, ij, truth=data.example(key,view,0,0,model.arm,True)
            h=model.encode([g])[0]
            sums=torch.zeros(3,device=h.device,dtype=torch.float64)
            for edge, y in zip(ij.split(2048,1), truth.split(2048)):
                u,v=h[edge[0]],h[edge[1]]
                p=model.decoder(torch.cat((u+v,(u-v).abs(),u*v),1)).flatten().double()
                y=y.to(p.device)
                sums+=torch.stack(((p-y).square().sum(),(p.clamp(-1,1)-y).square().sum(),(p.abs()>1).sum()))
            graphs.append((sums/len(truth)).cpu().numpy())
        people.append(np.mean(graphs,axis=0))
    return dict(zip(('val_recon','clipped_mse','outside_fraction'),map(float,np.mean(people,axis=0))))

def halt(d,model,opt,epoch,step,reason,dump):
    dump(d/'status.json',dict(status='unstable',reason=reason,epoch=epoch,step=step))
    tmp=d/'unstable.tmp'
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,step=step),tmp)
    os.replace(tmp,d/'unstable.pt')
    raise RuntimeError(reason)
