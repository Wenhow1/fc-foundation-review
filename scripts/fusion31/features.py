"""Task 31 scheme b; transport and mask construction are independent of FC values."""
import numpy as np

def transport(target_fine, source_fine):
    weights = target_fine.astype(np.float64) @ source_fine.astype(np.float64).T
    total = weights.sum(1,keepdims=True)
    return np.divide(weights,total,out=np.zeros_like(weights),where=total>0)

def masks(support,q):
    """Strict historical mask: visible, scored, and boundary buffers are distinct."""
    exists=support.any(1)
    exterior=exists & ~support[:,q]
    interior=exists & (support.sum(1)==1) & support[:,q]
    pairs=exists[:,None] & exists[None,:]
    np.fill_diagonal(pairs,False)
    visible=pairs & (exterior[:,None] & exterior[None,:])
    scored=pairs & (interior[:,None] | interior[None,:])
    assert not (visible & scored).any()
    return visible,scored

def cross_statistics(target_nodes, sources, width=136,disabled=False):
    """Each source is (O_AB, raw Pearson FC, spatially visible, M_B)."""
    numerator=np.zeros((target_nodes,width),np.float64)
    denominator=np.zeros_like(numerator)
    has_other=bool(sources)
    if not disabled:
        for weights,fc,visible,m in sources:
            valid=visible & np.isfinite(fc)
            np.fill_diagonal(valid,False)
            numerator+=weights @ (np.where(valid,fc,0.) @ m)
            denominator+=weights @ (valid.astype(float) @ m)
    means=np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>0)
    # Structural availability is shared across arms. F0 replaces the whole extra input with zeros.
    extra=np.column_stack((means,denominator,denominator==0,np.full(target_nodes,not has_other)))
    if disabled:extra.fill(0)
    return extra.astype(np.float32)

def fusion_model(config):
    import torch
    from model23 import Model
    model=Model(config,"M5")
    prev=model.encoder.input.statistics
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        layer=torch.nn.Linear(prev.in_features+3*136+1,prev.out_features)
    with torch.no_grad():
        layer.weight[:,:prev.in_features].copy_(prev.weight)
        layer.bias.copy_(prev.bias)
    model.encoder.input.statistics=layer
    return model

def graph(fc,xyz,visible,members,extra):
    import torch
    from model23 import prepare
    hide=~visible & np.isfinite(fc)
    np.fill_diagonal(hide,False)
    g=prepare(torch.as_tensor(fc),torch.as_tensor(hide),torch.as_tensor(xyz),
              [torch.as_tensor(a) for a in members],"M5")
    x=g.fine.x
    g.fine.x=torch.cat((x[:,:-3],torch.as_tensor(extra).to(x),x[:,-3:]),1)
    return g
