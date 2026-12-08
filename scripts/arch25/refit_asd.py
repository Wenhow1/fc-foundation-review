"""ASD internal site refit from cached features, without modifying any published result."""
from sites_full import B,c,linear,collect,save,np
import hashlib
arms=('D1024-2L','D1024-1L','D512-2L','E2','E22')
manifest=B/'private/sites.json'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='7725225fa856ca207186ec2802cbd8a618421fa94ed0b059ade670f31ddf57a4'
m=c.read(manifest)['asd']
rows=c.read(c.PRIVATE/'asd.json')
assert [(r['key'],r['y']) for r in rows]==[(x[0],x[1]) for x in m]
tr,te=[np.array([i for i,r in enumerate(m) if r[2]==v]) for v in ('train','test')]
assert len(te)==160
y=np.array([r['y'] for r in rows])
for arm in arms:
    x=np.load(B/'private'/arm/'asd/features.npy',mmap_mode='r')
    pred,_=linear(x,y,tr,te,c.exp.nested(rows,tr),False,False)
    ref=c.read(B/'reports'/('allmetrics-'+arm+'.json'))['asd-original']['AUROC']
    print(arm,save(('site',arm,'asd-original'),collect(rows,'site',te,pred[:,1]),ref),flush=True)
