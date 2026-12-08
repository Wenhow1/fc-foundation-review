import numpy as np
import torch
from experiment import FC,ROOT,cohort,atlases,views,HASHES,dump
from worker import mapping,encoder
from shared_space import gram,geometry,identify,pool_nodes,pool_fc,transfer,stacking,inner_splits

def main(custom=None):
    rng=np.random.default_rng(37)
    z=rng.normal(size=(18,20))
    aa,bb,ab=gram(z,z.copy())
    assert identify(ab)==[1.,1.] and geometry(aa,bb,ab)[0]["alignment"]<1e-12
    assert np.allclose(identify(np.ones((10,10))),[.1,.5])
    rows,folds=cohort("sz_cobre")
    take=lambda pool,n:[i for cls in (0,1) for i in [j for j in pool if rows[j]["y"]==cls][:n]]
    idx=take(sum(folds[1:],[]),9)+take(folds[0],3)
    sel=[rows[i] for i in idx];y=np.array([r["y"] for r in sel])
    tr=np.arange(18);te=np.arange(18,24);inner=inner_splits(sel,tr)
    zz=np.vstack([z,rng.normal(size=(6,20))])
    p=transfer(zz,zz,y,tr,te,inner)
    stack=stacking([zz,zz],sel,y,tr,np.repeat(p[:,1,None],2,axis=1),inner)
    assert np.isfinite(stack).all() and stack.shape==(6,2)
    torch.set_num_threads(1)
    cfg=dict(checkpoint=str(FC/"runs/task29/confirm/V4_11/epoch_020.pt"),sha256=HASHES[11])
    net=encoder(custom or cfg)
    g="sz_pooled";people,_=cohort(g)
    item=views(people[0],atlases(g))
    covered={}
    with torch.inference_mode():
        for a,v in item.items():
            m,mass=mapping(v[2])
            cache=np.load(ROOT/"private/features"/g/"11"/(a+".npy"),mmap_mode="r")
            nodes=net(v).detach().cpu().numpy()
            assert nodes.ndim==2 and nodes.shape[0]==len(m) and np.isfinite(nodes).all()
            if custom is None:
                np.testing.assert_allclose(nodes.flatten(),cache[0],rtol=3e-5,atol=3e-5)
            common=pool_nodes(nodes,m)
            raw=pool_fc(v[0].numpy(),m)
            assert common.shape==(116,nodes.shape[1]) and raw.shape==(116,116)
            np.testing.assert_allclose(m[:,mass>0].sum(0),1,atol=1e-6)
            covered[a]=int((mass>0).sum())
    return dict(common_shape=list(common.shape),raw_shape=[116,116],coverage=covered,identity_top1_top5=[1,1],
                ties_checked=True,stack_and_transfer_train=18,test=6,native_checkpoint_vs_cache=custom is None)
if __name__=="__main__":
    print(main())
