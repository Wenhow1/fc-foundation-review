"""Render aggregate-only task 10 report after all data and checkpoints are available."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gps_stability_run import V1,T5,read,SEEDS,dev_data,atomic_json
def select(vals,pca):
    ok=[a for a,v in vals.items() if min(v)>pca and max(v)-min(v)<2]
    if len(ok)!=2:return ok[0] if ok else None
    x,y=map(np.mean,(vals['S1'],vals['S2']))
    return 'S1' if abs(x-y)<.5 or x>=y else 'S2'
def main():
    out=Path('aggregate');out.mkdir(exist_ok=True)
    bank=np.load(V1/'hcp_errors.private.npy');base=bank[:,:,0,:];pca=bank[:,:,1,:]
    def E(a):return 100*(1-a.mean((0,1))/base.mean((0,1)))
    pref=E(pca);ix=np.random.default_rng(11).integers(72,size=(10000,72))
    sizes=[len(v['fc']) for v in dev_data()['validation'][0]['views']]
    curves={};steps={};probes={};details={};traces=None
    vals={'S1':[],'S2':[]}
    f,axs=plt.subplots(1,2,figsize=(12,4.5))
    rows=['|设置|种子|第10轮 REST1 / REST2 (%)|第20轮 REST1 / REST2 (%)|','|---|---:|---:|---:|']
    for setting in vals:
        for s in SEEDS:
            key=f'{setting}_{s}';d=Path('jobs')/key
            hist=read(d/'epochs.json');assert len(hist)==20
            tr=[(h['order'],h['mask']) for h in hist]
            if traces is None:traces=tr
            assert traces==tr
            curves[key]=hist;steps[key]={};probes[key]={}
            for ep in range(1,21):
                logs=read(d/f'steps_{ep:02}.json');assert [l['step'] for l in logs]==[*range(50,1669,50),1668];steps[key][ep]=logs
            vals[setting].append(hist[9]['E'][1]);old=np.load(T5/'jobs'/f'L3_W256_H8_s{s}'/'errors.private.npy')
            e10=np.load(d/'e10.private.npy')
            fmt=lambda a:' / '.join(f'{x:.3f}' for x in a)
            rows.append(f"|{setting}|{s}|{fmt(hist[9]['E'])}|{fmt(hist[19]['E'])}|")
            for ep in (10,20):
                z=np.load(d/f'e{ep}.private.npy');np.testing.assert_allclose(E(z),hist[ep-1]['E'])
                probe=read(d/f'probe_{ep}/abide.json');assert len(probe)==4;probes[key][ep]=probe
                for cmp,t in [('PCA',pca),('task5',old)]+([('epoch10',e10)] if ep==20 else []):
                    for tag,j in [('overall',None),*zip(sizes,range(5))]:
                        b,g=(a.mean(1) if j is None else a[:,j] for a in (base,t-z))
                        dif=100*g.mean(0)/b.mean(0);boot=100*g[ix].mean(1)/b[ix].mean(1)
                        details[f'{key}/{ep}/{cmp}/{tag}']=np.column_stack([dif,*np.quantile(boot,[.025,.975],axis=0)]).tolist()
            for ax,y in zip(axs,([h['E'][1] for h in hist],[h['attention_entropy_and_p95'][1][0] for h in hist])):
                ax.plot(range(1,21),y,ls='-' if setting=='S1' else '--',color={11:'C0',12:'C1',13:'C3'}[s],label=key)
    axs[0].axhline(pref[1],color='.5',lw=1,label='PCA');axs[0].set_ylabel('REST2 E (%)');axs[1].set_ylabel('Layer 2 normalized attention entropy')
    for ax in axs:ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    axs[1].legend(ncol=2);f.tight_layout();f.savefig(out/'curves.png',dpi=170);plt.close(f)
    choice=select(vals,pref[1])
    for name,x in [('decision',dict(selected=choice,rest2_at10=vals,PCA=pref.tolist())),('curves',curves),('paired',details),('step_logs',steps),('abide',probes),
                   ('raw_FC_reference',read(Path('task5_aggregate.json'))['raw_pearson_reference'])]:atomic_json(out/f'{name}.json',x)
    (out/'README.md').write_text('\n'.join(['# 任务 10 · 稳定性结果','',f'第10轮按方案选择：{choice or "两者均不稳定，停止"}；PCA REST2={pref[1]:.3f}%。','',*rows,'','![两设置六条逐轮曲线](curves.png)','','配对差中每项依次为 REST1/2 的点估计、95% 下限及上限；单位百分点。见 paired.json。ABIDE 参考见 abide.json 和 raw_FC_reference.json。'])+'\n')
if __name__=='__main__':main()
