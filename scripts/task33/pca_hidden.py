"""Replay the task31 PCA precheck basis for the independent 72-person panel."""
from cpu_analysis import *
from scipy.linalg import eigh
sys.path.insert(0,str(D/"data/fusion_linear_b678ce9"))
from fusion_linear_preflight import coefficients
tr,_,cache,_=e.data();permitted={r['id'] for r in tr if r['dataset']=='HCP-Aging'}
b=D/'data/fusion_linear_b678ce9';split=e.read(b/'split.private.json');fit=[i for i in split['fit'] if split['keys'][i][0]=='A02' and split['keys'][i][1] in permitted]
nodes=sorted(e.SIZES);basis={};means={};xx={};gram=np.zeros((len(fit),len(fit)))
from runner import spatial
for n in nodes:
 x=np.load(b/f'rest1_{n}.private.npy',mmap_mode='r')[fit].astype(float);means[n]=x.mean(0);xx[n]=x-means[n];gram+=xx[n]@xx[n].T
v,u=eigh(gram,subset_by_index=(len(fit)-64,len(fit)-1))
for n in nodes:basis[n]=xx.pop(n).T@(u/np.sqrt(v))
acc=defaultdict(lambda:np.zeros(3));scores=defaultdict(list)
for r,t in zip(cache['validation'],cache['second']):
 own,target=scans(r),scans(t);q=quadrant(*r['subject_key'],'fixed')
 vis={};data={};sc={}
 for n in nodes:
  c='HCP-Aging/'+e.SIZES[n];tri=np.triu_indices(n,1);x=own[c][0][tri]
  vm,sm=spatial(c,q);vis[n]=vm[tri];sc[n]=sm[tri];data[n]=(x-means[n])[None,vis[n]]
 beta=coefficients(basis,[data[n] for n in nodes],vis,nodes)
 for n in nodes:
  c='HCP-Aging/'+e.SIZES[n];tri=np.triu_indices(n,1);z=(target[c][0][tri]-means[n])[sc[n]];den=z*z
  interior=(np.array(support[c]).sum(1)==1)&np.array(support[c],bool)[:,q];ng=(interior[tri[0]].astype(int)+interior[tri[1]])[sc[n]]
  for name,coef in [('single',coefficients(basis,[data[n]],vis,[n])),('joint',beta)]:
   err=(z-(coef@basis[n][sc[n]].T)[0])**2;scores[name].append([err.mean(),den.mean()])
   for k in [1,2]:
    m=ng==k;acc[name,k]+=[m.sum(),err[m].sum(),den[m].sum()]
common=np.load(D/'runs/task31c/F0c/h10.private.npy')[:,:,1,1].mean()
save('pca_hidden',dict(fit=len(fit),common_baseline_E={k:100*(1-np.mean(a,0)[0]/common) for k,a in scores.items()},overall={k:100*(1-np.mean(a,0)[0]/np.mean(a,0)[1]) for k,a in scores.items()},groups={f'{k}_{i}':dict(edges=int(n),MSE=x/n,E=100*(1-x/y)) for (k,i),(n,x,y) in acc.items()}))
