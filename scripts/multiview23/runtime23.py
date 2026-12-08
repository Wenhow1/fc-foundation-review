"""Bind scale-21 masking/ordering, visible graphs and atlas-only matrices."""
import json
import hashlib
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import os
import numpy as np
import torch
import worker
from model23 import Model,prepare
from configs import DATA,config

MATRIX=Path(os.environ['FC_MV_MATRICES'])
SCALES=('Yeo7_strict','Yeo17_strict','CAB12','Block96')
INDEX=json.loads((MATRIX/'index.json').read_text())

def load_scales(folder, cell, scales, random=False):
    """Read selected named scales in caller order from an atlas-only extension bundle."""
    folder = Path(folder)
    sizes = json.loads((folder / 'scales.json').read_text())
    entry = json.loads((folder / 'index.json').read_text())[cell]
    path = folder / entry['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError(f'{cell}: membership digest mismatch')
    names = tuple(scales)
    if not names or len(set(names)) != len(names):
        raise ValueError('Specify one or more distinct scale names')
    result = []
    with np.load(path, allow_pickle=False) as z:
        for name in names:
            m = z[name]
            if (m.ndim != 2 or m.shape[1] != sizes[name] or m.dtype != np.float32
                    or not np.isfinite(m).all() or (m < 0).any() or (m.sum(1) > 1.000001).any()
                    or (result and len(m) != len(result[0]))):
                raise ValueError(f'{cell}/{name}: invalid membership matrix')
            if random:
                perm, control = z[name + '_perm'], z[name + '_random']
                if (not np.issubdtype(perm.dtype, np.integer)
                        or not np.array_equal(np.sort(perm), np.arange(len(m)))
                        or not np.array_equal(control, m[perm])):
                    raise ValueError(f'{cell}/{name}: invalid matched control')
                m = control
            result.append(torch.from_numpy(m))
    return result

@lru_cache(maxsize=None)
def get_matrices(cell,random):
    entry=INDEX[cell]
    if 'file' not in entry:raise ValueError(f'{cell}: '+entry['status'])
    p=MATRIX/entry['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
    with np.load(p,allow_pickle=False) as z:
        result=[]
        for scale,k in zip(SCALES,[7,17,12,96]):
            m=z[scale];perm=z[scale+'_perm'];ms=z[scale+'_random']
            assert np.array_equal(np.sort(perm),np.arange(len(m))) and np.array_equal(ms,m[perm])
            assert m.shape[1]==k and np.isfinite(m).all() and (m>=0).all() and (m.sum(1)<=1.000001).all()
            result.append(torch.from_numpy((ms if random else m).copy()))
    return result

@lru_cache(maxsize=None)
def arm_matrices(cell,arm):
    common=get_matrices(cell,arm in ('M2','M4'))
    if arm=='M6':return common[:3]
    if arm!='M5':return common
    folder=Path(os.environ['FC_FINE_MATRICES'])
    entry=json.loads((folder/'index.json').read_text())[cell]
    path=folder/entry['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
    with np.load(path,allow_pickle=False) as z:matrix=z['Schaefer100']
    assert matrix.shape==(len(common[0]),100) and np.isfinite(matrix).all()
    assert (matrix>=0).all() and (matrix.sum(1)<=1.000001).all()
    return common[:3]+[torch.from_numpy(matrix)]

def predictors(model,dataset,items):
    # A person's views can have identical shapes. Bind by tensor identity and actual atlas name.
    cells={id(fc):dataset+'/'+atlas for atlas,fc,xyz in items}
    def builder(fc,mk,table,arm):
        m=[] if model.arm=='C0' else arm_matrices(cells[id(fc)],model.arm)
        return prepare(fc,mk,table['true'],m,model.arm)
    return builder

def update(model,opt,row,items,epoch,step,peak):
    with patch.object(worker,'prepare_graph',predictors(model,row['dataset'],items)),patch.object(worker,'predict',lambda m,g,ij:m(g,ij)):
        return worker.update(model,opt,row,items,epoch,step,peak)
