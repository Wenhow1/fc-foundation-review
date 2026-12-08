import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from mlp45 import evaluate
rng=np.random.default_rng(7)
x=rng.normal(size=(48,8))
y=np.tile([0,1],12)
blocks=[te for _,te in StratifiedKFold(2).split(y,y)]
torch.set_num_threads(1)
for linear in (False,True):
    res=evaluate(x@x.T,y,blocks,2,.4,linear_only=linear)
    assert res['n']==24 and all('threshold' in log and log['refit_trace'] for log in res['losses'])
print('CPU nested splits, both heads and traces OK')
