from probes import *
for t in tasks:
 rows,folds,views,y,W,domains,labels,xyz,H,base=load(t)
 p=np.load(P/t/'true.npz')['p'].transpose(1,0,2);order=np.argsort([-auc(y,q) for q in p],kind='stable')[:10];w=weights(len(y))
 table(O/f'{t}_top10_observed.tsv',[dict(rank=i+1,concept=domains[k],**stat(draws(y,p[k],w))) for i,k in enumerate(order)])
 plot(t,'concepts',xyz,W[:,order].T,[domains[k] for k in order])
