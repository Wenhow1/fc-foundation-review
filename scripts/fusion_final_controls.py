"""Frozen geometry, linear and original network comparators. Only after both final epoch-ten checkpoints."""
import itertools,sys
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import eigh
from torch_geometric.data import Batch

from fusion_common import NODES,read,save,sha,quadrant_assignment
from fusion_network_run import Data,DIRECTIONS,matrix
from fusion_network import FusionNet
from fusion_spatial_masks import mild_pairs
from fusion_linear_preflight import coefficients
from fcfoundation.network_features import NetworkGPS,augmented_graph,membership
from fcfoundation.model import build_graph
from fcfoundation.training import data_digest,seed_all
from cross_scan_score import probes

NAMES=('mean','geom_A','geom_B','geom_AB','pca_A','pca_B','pca_AB','single_pca_B','old_A_to_B','old_B','cross_epoch10_B')


def overlap_operator(geo,a,b):
    ra=geo.arrays[f'row_A02_{a}'];rb=geo.arrays[f'row_A02_{b}']
    shared=(ra>0)&(rb>0);weights=geo.arrays['support_measure']
    indices=np.ravel_multi_index((rb[shared].astype(np.int64)-1,ra[shared].astype(np.int64)-1),(b,a))
    mass=np.bincount(indices,weights=weights[shared],minlength=a*b).reshape(b,a)
    sums=mass.sum(1)
    return mass/np.where(sums>0,sums,1)[:,None]


def convert(vec,observed,T,src,dst):
    weight=np.zeros((T.shape[1],)*2)
    weight[src]=observed;weight[src[::-1]]=observed
    values=np.zeros_like(weight)
    values[src]=np.where(observed,vec,0);values[src[::-1]]=values[src]
    denom=(T@weight@T.T)[dst]
    x=(T@values@T.T)[dst]
    return np.divide(x,denom,out=np.zeros_like(x),where=denom>0),denom>0


def decompose(X,ix,mean,U=None):
    gram=np.zeros((len(ix),len(ix))) if U is None else np.empty((len(mean),64))
    for lo in range(0,len(mean),4096):
        sl=slice(lo,lo+4096)
        x=X[ix,sl]-mean[sl]
        if U is None:gram+=x@x.T
        else:gram[sl]=x.T@U
    return gram


def directions_PCA(data,sets,observed,truth,errors):
    cohort=np.array([r[0] for r in data.keys])
    for a,b in itertools.combinations(NODES,2):
        fit=np.flatnonzero(cohort=='A02') if 416 in (a,b) else np.arange(1593)
        centers={n:data.x[n][fit].mean(0,dtype=float) for n in (a,b)}
        gram=sum(decompose(data.x[n],fit,centers[n]) for n in (a,b))
        d,u=eigh(gram,subset_by_index=(len(fit)-64,len(fit)-1))
        basis={n:decompose(data.x[n],fit,centers[n],u/np.sqrt(d)) for n in (a,b)}
        np.testing.assert_allclose(sum(V.T@V for V in basis.values()),np.eye(64),atol=1e-8)
        for src,dst in ((a,b),(b,a)):
            direct=DIRECTIONS.index((src,dst))
            for which,(masks,z) in enumerate(zip(sets,errors)):
                for i,m in enumerate(masks):
                    vis={n:m[n][0] for n in (src,dst)}
                    for idx,allowed in enumerate(((src,),(dst,),(src,dst)),4):
                        obs=[(observed[i][n][vis[n]]-centers[n][vis[n]])[None] for n in allowed]
                        coef=coefficients(basis,obs,vis,allowed)
                        pred=(basis[dst]@coef[0])+centers[dst]
                        e=(truth[i][dst]-pred)**2
                        for l,mask in enumerate([m[dst][1]]+([vis[dst]] if which==0 else [])):
                            z[i,direct,l,idx]=e[mask].mean()
        print('joint PCA',a,b,flush=True)


class ProbeEncoder(torch.nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder

    def encode(self,graph):
        graph.x=graph.x[:,:5].contiguous()
        return self.encoder.encode(graph)


@torch.inference_mode()
def run(base,out):
    seed_all(11)
    k=read(out/'K_lock.json')['selected']
    for arm in ('main','mild'):
        assert (out/f'final_{arm}/epoch_010.pt').exists()
    data=Data(base,out); geo=data.geo;tri=geo.tri
    cache=torch.load(base/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False)
    people=cache['validation'];second=cache['second']
    assert data_digest(people)==read(base/'line_a_20261116/freeze.json')['input_sha256']['validation_rest1']
    keys=[tuple(r['subject_key']) for r in people]
    assert len(keys)==72 and not set(keys)&set(data.keys) and keys==[tuple(r['subject_key']) for r in second]
    q=quadrant_assignment(keys,range(72));sets=[[],[]]
    obs=[];truth=[]
    for i,key in enumerate(keys):
        get=lambda r:{len(v['fc']):v['fc'].numpy()[tri[len(v['fc'])]] for v in r['views']}
        obs.append(get(people[i]));truth.append(get(second[i]))
        for mi in (0,1):
            sel=mild_pairs(key,'validation','fixed') if mi else q[str(i)]
            sets[mi].append({n:data.masks(key[0],n,sel,mi) for n in NODES})
    errors=[np.full((72,20,count,len(NAMES)),np.nan) for count in (2,1)]
    fallback=[np.empty((72,20,count),float) for count in (2,1)]
    prior=base/'glasser_matched_epoch10_20261112'
    groups=membership(prior/'configs/glasser_cabnp/cortical_rows.tsv','HCP_row_1based',379)
    cfg=read(prior/'hcp/context.json')['config']
    models=[]
    for ckpt in (prior/'hcp/epoch_010.pt',base/'line_a_20261116/cross/epoch_010.pt'):
        m=NetworkGPS(**cfg['model']);m.load_state_dict(torch.load(ckpt,weights_only=False)['model']);models.append(m.eval())
    means={n:data.mu(data.all,'A02',n) for n in NODES}
    T={(a,b):overlap_operator(geo,a,b) for a,b in DIRECTIONS}
    for mi,masks in enumerate(sets):
        for i,m in enumerate(masks):
            old={}
            for n in NODES:
                v,_=m[n];ij=tri[n]
                hidden=torch.zeros(n,n,dtype=torch.bool)
                hidden[ij]=hidden[ij[::-1]]=torch.from_numpy(~v)
                fc=matrix(obs[i][n],n,ij)
                g=augmented_graph(fc.masked_fill(hidden,0),hidden,groups if n==379 else None)
                old[n]=[net([g])[0].numpy()[ij].astype(float) for net in models]
            for j,(a,b) in enumerate(DIRECTIONS):
                va,vb=m[a][0],m[b][0];source=obs[i][a]-means[a];target=truth[i][b]
                geom,has=convert(source,va,T[a,b],tri[a],tri[b])
                recon=np.where(va,obs[i][a],old[a][0])-means[a]
                mapped,_=convert(recon,np.ones_like(va),T[a,b],tri[a],tri[b])
                direct=np.where(vb,obs[i][b]-means[b],0.)
                both=(geom+direct)/np.maximum(has.astype(int)+vb,1)
                preds={0:means[b],1:means[b]+geom,2:means[b]+direct,3:means[b]+both,8:means[b]+mapped,9:old[b][0],10:old[b][1]}
                for l,subset in enumerate([m[b][1]]+([vb] if mi==0 else [])):
                    for idx,pred in preds.items():errors[mi][i,j,l,idx]=np.mean((pred[subset]-target[subset])**2)
                    fallback[mi][i,j,l]=np.mean(~has[subset])
    for n in NODES:
        fit=np.array([i for i,key in enumerate(data.keys) if n!=416 or key[0]=='A02'])
        mu=means[n];G=decompose(data.x[n],fit,mu);d,u=eigh(G,subset_by_index=(len(fit)-64,len(fit)-1))
        basis={n:decompose(data.x[n],fit,mu,u/np.sqrt(d))}
        for mi,masks in enumerate(sets):
            for i,m in enumerate(masks):
                v=m[n][0];coef=coefficients(basis,[(obs[i][n][v]-mu[v])[None]],{n:v},(n,))[0]
                e=(mu+basis[n]@coef-truth[i][n])**2
                for j,(_,b) in enumerate(DIRECTIONS):
                    if b!=n:continue
                    for l,mask in enumerate([m[n][1]]+([v] if mi==0 else [])):errors[mi][i,j,l,7]=e[mask].mean()
    directions_PCA(data,sets,obs,truth,errors)
    for i,arm in enumerate(('main','mild')):
        assert np.isfinite(errors[i]).all()
        np.savez(out/f'{arm}_controls.private.npz',errors=errors[i],geometry_fallback=fallback[i])
    final={}
    for arm in ('main','mild'):
        m=FusionNet();ck=torch.load(out/f'final_{arm}/epoch_010.pt',weights_only=False,map_location='cpu')
        assert ck['k']==k
        m.load_state_dict(ck['model'])
        final[arm]=ProbeEncoder(m.encoder.eval()).eval()
    save(out/'probes.json',probes(base,cache,final))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
