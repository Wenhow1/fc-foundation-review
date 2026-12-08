"""Training-only fixed minibatch diagnostic for both registered SimSiam weights."""
import json
import torch
from v2_train import Clean,V2,ROOT
torch.manual_seed(11);torch.set_num_threads(2)
data=Clean()
people=[k for k in data.train if k.startswith('ABIDE-I/')][:2]
examples=[x for k in people for x in data.pair(k,1,'full')]
out=[]
for weight in (.1,1.):
    model=V2('full');opt=torch.optim.AdamW(model.parameters(),lr=1.e-5,weight_decay=.01)
    history=[]
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        loss,r,s,z=model.objective(examples,weight)
        history.append(dict(recon=r.item(),sim=s.item()))
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    out.append(dict(weight=weight,history=history))
    print(json.dumps(out[-1]),flush=True)
(ROOT/'weight_check.json').write_text(json.dumps(out,allow_nan=False))
