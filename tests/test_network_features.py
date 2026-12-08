import torch
from fcfoundation.network_features import augmented_graph, NetworkGPS
from fcfoundation.model import SharedGPS


def test_visible_signed_means_exclude_self_and_masked_targets():
    a=torch.tensor([[1.,-.5,.25],[-.5,1.,.75],[.25,.75,1.]])
    m=torch.zeros_like(a,dtype=torch.bool)
    m[0,2]=m[2,0]=True
    groups=torch.zeros(3,12)
    groups[0,0]=groups[1,0]=groups[2,1]=1
    g=augmented_graph(a,m,groups)
    torch.testing.assert_close(g.x[:,5:7],torch.tensor([[-.5,0.],[-.5,.75],[.75,0.]]))
    a[m]=-.94
    torch.testing.assert_close(g.x,augmented_graph(a,m,groups).x)
    assert not augmented_graph(a,m,None).x[:,5:].any()


def test_initialization_matches_original_model():
    torch.manual_seed(11)
    original=SharedGPS()
    torch.manual_seed(11)
    enlarged=NetworkGPS()
    for name,val in original.state_dict().items():
        other=enlarged.state_dict()[name]
        if name=='input.weight':
            assert not other[:,5:].any()
            other=other[:,:5]
        torch.testing.assert_close(val,other,rtol=0,atol=0)


def test_common_permutation_preserves_network_channels():
    # A network can contain more than one target. Negative and positive FC must cancel.
    fc=torch.tensor([[1.,-.5,.25,.25],[-.5,1.,-.75,.5],[.25,-.75,1.,-.25],[.25,.5,-.25,1.]])
    mask=torch.zeros_like(fc,dtype=torch.bool)
    labels=torch.zeros(4,12)
    labels[[0,1],0]=1
    labels[[2,3],1]=1
    x=augmented_graph(fc,mask,labels).x
    torch.testing.assert_close(x[1,5:7],torch.tensor([-.5,-.125]))
    perm=torch.tensor([2,0,3,1])
    reordered=augmented_graph(fc[perm][:,perm],mask[perm][:,perm],labels[perm])
    torch.testing.assert_close(reordered.x,x[perm])
