from runner import *
counts={};viewsets=set()
for r in e.read(e.DATA/'index.private.json'):
    if r['split']!='train':continue
    cells=frozenset(r['dataset']+'/'+a for a in r['atlases']+(['AAL116sphere'] if 'additional' in r else []))
    if cells in viewsets:continue
    viewsets.add(cells);own=views(r,set())
    for q in range(4):
        for c in own:
            sources=[(O[c+'|'+b],x,spatial(b,q)[0],np.concatenate(mats(b),1)) for b,(x,_) in own.items() if b!=c]
            x=cross_statistics(len(own[c][0]),sources)
            counts['+'.join(sorted(cells))+'|'+c+'|'+str(q)]=dict(n=len(x),nonzero_means=int(np.any(x[:,:136]!=0,1).sum()),supported=int(np.any(x[:,136:272]>0,1).sum()))
e.dump(run/'coverage_real.json',counts)
