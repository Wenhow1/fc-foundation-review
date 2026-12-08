"""Check attention values, head indexing, unknown entries and trainable gradients."""
import math
import torch
from torch.nn import functional as F
from edges import EDGES, config, model, configure

torch.manual_seed(11)
torch.set_num_threads(1)
m=model(config('E19'))
configure(m.encoder,qk_norm=True)
first,second=(block.attn for block in m.encoder.layers)
assert first.unknown is not second.unknown
assert first.edge_mlp[0].weight is not second.edge_mlp[0].weight
x=torch.randn(1,4,512)
indices=torch.tensor([[0,1],[1,0]])
r=torch.tensor([[0.75],[0.75]])
token=EDGES.set((indices,r))
try:
    y,weights=first(x,x,x,average_attn_weights=False)
    fast,_=first(x,x,x,need_weights=False)
    torch.testing.assert_close(fast,y)
    q,k,_=F.linear(x,first.in_proj_weight,first.in_proj_bias).chunk(3,-1)
    q,k=[z.reshape(4,8,64).transpose(0,1) for z in (q,k)]
    q,k=[z/(z.square().mean(-1,keepdim=True)+1e-6).sqrt() for z in (q,k)]
    expected=q@k.transpose(1,2)/math.sqrt(64)
    for i in range(4):
        for j in range(4):
            bias=first.edge_mlp(r[:1])[0] if (i,j) in ((0,1),(1,0)) else first.unknown
            expected[:,i,j]+=bias
    torch.testing.assert_close(weights[0],expected.softmax(-1))
    fast.square().mean().backward()
    for parameter in (first.unknown,*first.edge_mlp.parameters()):
        assert parameter.grad is not None and parameter.grad.norm()>0
finally:
    EDGES.reset(token)
print('E19 attention formula, layer independence and gradients passed')
