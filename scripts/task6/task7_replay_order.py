"""Replay the first two design-Clean batches and hash their actual augmented views."""
import hashlib,json,sys
from pathlib import Path
from dev20_features import setup_runtime,ORIGINAL

def replay(mode):
    setup_runtime()
    root=Path(__file__).resolve().parent if mode=='stable' else ORIGINAL
    sys.path.insert(0,str(root))
    import v2_train as train
    import numpy as np
    data=train.Clean();data.use_double_holdout('Clean',design=True)
    if mode=='stable':data.seed=11
    keys=[data.train[i] for i in np.random.RandomState(12).permutation(len(data.train))[:32]]
    result=[]
    for offset in (0,16):
        digest=hashlib.sha256()
        for key in keys[offset:offset+16]:
            digest.update(key.encode())
            for (atlas,profile,graph),ij,target in data.pair(key,1,'full'):
                digest.update(atlas.encode())
                for x in (profile,graph.x,graph.edge_index,graph.edge_attr,ij,target):
                    digest.update(x.contiguous().numpy().tobytes())
        result.append(digest.hexdigest())
    return result
if __name__=='__main__':
    print(json.dumps(replay(sys.argv[1])))
