"""Refit the project fine-tuned comparator on development participants only."""
import fcntl
from statistics import median
from brain_gfm import Q, root, g, np, torch, read, write, score_external
from common116 import mapping, ATLAS_ORDER
from task22.fm14.paired_fit import classifier,fit,RATES

def evaluate(task,names,dev,ext,index):
    _,build,_=classifier('pretrained')
    _,ref,lookup=g.panel(task,dev[task])
    train=[lookup[k] for k in ref['keys']]
    test=[r for name in names for r in ext[name]]
    rows=train+test
    y=np.array([r['y'] for r in rows])
    site=np.array([r['site'] for r in rows])
    all_p=np.full(len(test),np.nan)
    xyz=g.atlas_fc(dev['adhd'][0],'Power264',index,set(),None)[2]
    for atlas in ATLAS_ORDER[task]:
        def has(r):
            return atlas=='Power264' if 'series' in r else atlas in index[r['key']]['atlases']
        tr=np.array([i for i,r in enumerate(train) if has(r)],dtype=int)
        te=np.array([i for i,r in enumerate(test) if has(r) and np.isnan(all_p[i])],dtype=int)
        if not len(te):continue
        cache={}
        for i in np.r_[tr,len(train)+te]:
            cell,x,coords=g.atlas_fc(rows[i],atlas,index,set(),xyz)
            graph=build(cell,x,coords,torch.zeros_like(x,dtype=torch.bool),None,False)
            cache[i]=graph,torch.from_numpy(mapping(cell)[0])
        folder=root/'our-full-dev'/task/atlas
        # Reuse all 15 development validation losses per rate, never select on external cases.
        old=Q/'jobs'/f'FM14-{task}'/'train'/atlas
        choices=[]
        for rate in RATES:
            histories=[read(old/f'fold{f}'/'pretrained'/f'lr{rate:g}'/f'inner{j}'/'complete.private.json')
                       for f in range(5) for j in range(3)]
            choices.append((np.mean([h['loss'] for h in histories]),rate,int(median(h['epoch'] for h in histories))))
        _,rate,epochs=min(choices)
        result=fit('pretrained',cache,tr,len(train)+te,y,site,rate,epochs,folder,'cpu',refit=True)
        all_p[te]=result['p']
    assert np.isfinite(all_p).all()
    cursor=0
    for name in names:
        keys=[r['key'] for r in ext[name]]
        write(root/f'ft-ext-{name}.private.json',dict(keys=keys,p=all_p[cursor:cursor+len(keys)].tolist()))
        cursor+=len(keys)
        for method in ('frozen','prompt'):
            p=root/task/method/f'{name}.private.json'
            if p.exists():
                old=read(p)
                assert old['keys']==keys
                score_external(name,method,ext[name],np.array(old['p']))

if __name__=='__main__':
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        dev,ext,index,_=g.cohorts()
        for task,names in [('asd',['asd']),('adhd',['adhd','nyu']),('ucla',['ucla'])]:
            evaluate(task,names,dev,ext,index)
