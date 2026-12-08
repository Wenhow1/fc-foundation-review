"""Spatial ROI-edge masks for the preregistered HCP fusion experiment."""
import hashlib
import itertools
from pathlib import Path

import numpy as np

from fusion_common import NODES


PAIRS=list(itertools.combinations_with_replacement(range(48),2))


def mild_pairs(key,phase,epoch):
    prefix='|'.join(('11',*key,phase,str(epoch)))+'|'
    ranks=[hashlib.sha256((prefix+f'{u}|{v}').encode()).digest() for u,v in PAIRS]
    return sorted(range(len(PAIRS)),key=ranks.__getitem__)[:24]


class SpatialMasks:
    def __init__(self,archive):
        self.arrays=dict(np.load(archive,allow_pickle=False))
        self.tri={n:np.triu_indices(n,1) for n in NODES}
        self.packed={}

    def main(self,c,n,q):
        return (self.arrays[f'visible_{c}_{n}_{q}'],self.arrays[f'score_{c}_{n}_{q}'])

    def main_gate(self):
        for c,n,q in itertools.product(('A01','A02'),NODES,range(4)):
            roi=self.arrays[f'row_{c}_{n}']
            touched=np.unique(roi[self.arrays['quadrant']==q])
            external=np.unique(roi[self.arrays['quadrant']!=q])
            i,j=self.tri[n]
            v,s=self.main(c,n,q)
            assert np.array_equal(v,~(np.isin(i+1,touched)|np.isin(j+1,touched)))
            assert np.array_equal(s,~np.isin(i+1,external)|~np.isin(j+1,external))
            assert s.any() and v.any() and not (v&s).any()

    def mild_gate(self,c,n):
        # For every one of the 1176 pairs verify the membership test against a Cartesian ROI product.
        member=self.arrays[f'overlap_{c}_{n}_48']>0
        rows=[np.flatnonzero(col) for col in member.T]
        i,j=self.tri[n]
        masks=[]
        for u,v in PAIRS:
            hits=(member[i,u]&member[j,v])|(member[i,v]&member[j,u])
            oracle=np.zeros((n,n),bool)
            a,b=rows[u],rows[v]
            oracle[np.ix_(a,b)]=True
            oracle[np.ix_(b,a)]=True
            assert np.array_equal(hits,oracle[i,j]) and np.array_equal(oracle,oracle.T)
            masks.append(np.packbits(hits))
        self.packed[c,n]=np.stack(masks)

    def mild(self,c,n,selected):
        if (c,n) not in self.packed:
            self.mild_gate(c,n)
        packed=np.bitwise_or.reduce(self.packed[c,n][selected],axis=0)
        s=np.unpackbits(packed,count=n*(n-1)//2).astype(bool)
        assert s.any() and not s.all()
        return ~s,s


if __name__=='__main__':
    import sys
    m=SpatialMasks(Path(sys.argv[1]))
    m.main_gate()
    for cohort,n in itertools.product(('A01','A02'),NODES):
        m.mild_gate(cohort,n)
    print('Passed 40 main masks and 11,760 single block-pair mask comparisons.')
