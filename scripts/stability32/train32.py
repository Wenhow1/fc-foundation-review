"""Seed-11 stability screen on the frozen task-29 data with task-27 opt-in switches."""
from pathlib import Path
import json,sys,time,copy
from unittest.mock import patch
import numpy as np
import torch
import engine as e
from train import seal
from updates import learning_rate
import probe
from stable_gps import configure_encoder
RUN=e.FC/'runs/task32'
def run(arm,smoke=False):
    decision=e.read(e.PUB/'screen/decision_amend1.json') if hasattr(e,'PUB') else e.read(e.RUN/'reports/multiview_c5/screen/decision_amend1.json')
    winner=decision['winner'];assert winner=='V4'
    c=e.specification('V0' if arm=='R0' else winner,11)
    c.update(stability_arm=arm,cosine=True,qk_norm=arm=='S2')
    if not smoke:e.configure()
    tr,val,cache,tables=e.data();m=e.build_model(c)
    configure_encoder(m.encoder if c['scales'] else m,qk_norm=c['qk_norm'])
    dev='cpu' if smoke else 'cuda';m=m.to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
    original=probe.graph_for
    def make(fc,mk,xyz):
        if not c['scales']:return original(fc,mk,xyz)
        ix=mk.triu(1).nonzero().T
        return e.graph(c,'HCP-Aging/'+e.SIZES[len(fc)],fc,mk,xyz),ix,fc[tuple(ix)]
    with patch.object(probe,'graph_for',make):panel=probe.fixed_panel(cache,tables,8)
    def monitor():
        mode=m.training;m.eval();loss=[];den=[]
        with torch.no_grad():
            for person in panel:
                for g,ix,y,b in person:
                    g=copy.deepcopy(g).to(dev);ix=ix.to(dev)
                    pred=m(g,ix) if c['scales'] else e.w.predict(m,g,ix)
                    loss.append((pred.cpu().double()-y.double()).square().mean().item());den.append(b)
        m.train(mode);return float(100*(1-np.mean(loss)/np.mean(den)))
    if smoke:
        score=monitor();assert np.isfinite(score)
        g,ix,y,_=panel[0][0];m.train()
        pred=m(g,ix) if c['scales'] else e.w.predict(m,g,ix)
        (pred-y).square().mean().backward();assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        e.dump(RUN/(arm+'_cpu.json'),dict(arm=arm,people=8,views=40,passed=True));return
    d=RUN/arm;d.mkdir(exist_ok=True,parents=True);last=d/'last.pt';hist=[];best=None;flags={};prev=None;seen=set()
    binding=[e.binding(),arm,e.sha(Path(__file__))]
    if last.exists():
        ck=torch.load(last,weights_only=False,map_location='cpu')
        assert ck['config']==c and ck['binding']==binding
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);hist=ck['history'];best=ck['best'];flags=ck['flags'];prev=hist[-1]['last_probe']
        torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);np.random.set_state(ck['numpy_rng'])
        seal(d,len(hist),hist[-1]['best_now'],True)
    for ep in range(len(hist)+1,21):
        order=torch.randperm(e.N,generator=torch.Generator().manual_seed(11+ep)).tolist()
        start=time.monotonic();alarms=[];curve=[];m.train()
        with (d/f'steps_{ep:02}.jsonl').open('w') as f:
            for pos,i in enumerate(order,1):
                t=(ep-1)*e.N+pos;r=tr[i];lr=learning_rate(t,c['lr'],1668,e.N*20,True)
                settings={**c,'lr':c['lr'] if t<=1668 else lr}
                rec=e.update(m,opt,r,list(e.w.views(r,e.DATA,seen)),settings,ep,t)
                assert abs(rec['lr']-lr)<1e-15
                if rec['event']:flags.setdefault(rec['event'],t)
                if t%256==0:
                    v=monitor();alert=not np.isfinite(v) or (prev is not None and prev-v>5)
                    if alert:alarms.append(t)
                    prev=v if np.isfinite(v) else None;curve.append(dict(step=t,REST2=prev,alert=bool(alert)))
                    f.write(json.dumps(curve[-1])+'\n');f.flush()
                if pos%50==0 or pos==e.N or rec['event']:f.write(json.dumps(dict(step=t,**rec))+'\n');f.flush()
                if pos%200==0:e.dump(d/'pace.json',dict(seconds=(time.monotonic()-start)*e.N/pos,step=t))
        h,v=e.evaluate(m,c,ep,d/f'e{ep:02}',cache,tables,val,seen,True)
        if hist and hist[-1]['hcp']['E'][1]-h['E'][1]>5:flags.setdefault('epoch_drop_gt5',[]).append(ep)
        better=bool(best is None or v['all']['MSE']<best)
        if better:best=v['all']['MSE']
        hist.append(dict(epoch=ep,hcp=h,v21=v,probes=curve,alerts=alarms,last_probe=prev,best_now=better,seconds=time.monotonic()-start,
            training_samples=[json.loads(s) for s in (d/f'steps_{ep:02}.jsonl').read_text().splitlines() if '"loss"' in s]))
        samples=hist[-1]['training_samples']
        for key in ('loss','grad_norm_preclip'):
            vals=[r[key] for r in samples if r[key] is not None and np.isfinite(r[key])]
            hist[-1][key+'_sample_summary']=dict(n=len(vals),mean=float(np.mean(vals)),p95=float(np.percentile(vals,95))) if vals else None
        e.w.save_state(last,m,opt,c,t,hist,flags,best,binding);seal(d,ep,better,True)
        e.dump(d/'epochs.json',dict(history=hist,flags=flags))
    e.dump(d/'done.json',dict(epoch=20))
    if all((RUN/a/'done.json').exists() for a in ('S1','S2','R0')):
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        pub=RUN/'reports/stability32';pub.mkdir(parents=True,exist_ok=True);res={}
        for a in ('S1','S2','R0'):
            h=e.read(RUN/a/'epochs.json');z=h['history'][-1]
            path=e.HIST/'aggregate/C5_11_epochs.json' if a=='R0' else e.RUN/'confirm/V4_11/epochs.json'
            base=e.read(path)['history'][-1]
            res[a]=dict(alerts=sum(len(x['alerts']) for x in h['history']),flags=h['flags'],
                REST2_delta=z['hcp']['E'][1]-base['hcp']['E'][1],internal_delta=z['v21']['all']['E']-base['v21']['all']['E'])
            e.dump(pub/(a+'.json'),h)
            pts=[p for row in h['history'] for p in row['probes']];plt.plot([p['step'] for p in pts],[p['REST2'] for p in pts],label=a,linewidth=.8)
        plt.legend();plt.xlabel('Updates');plt.ylabel('8-person REST2 (%)');plt.savefig(pub/'monitor.png');plt.close()
        lines=['# 任务 32 · 单种子稳定化初筛','','差值为第 20 轮相对同结构恒定学习率对照的百分点差。','','|组|8 人警报数|相邻轮跌逾 5 点的轮次|REST2 差|217 人总体差|','|---|---:|---|---:|---:|']
        for a,z in res.items():
            lines.append(f"|{a}|{z['alerts']}|{z['flags'].get('epoch_drop_gt5',[])}|{z['REST2_delta']:+.3f}|{z['internal_delta']:+.3f}|")
        lines+=['','见三份逐轮 JSON 和 monitor.png。只有一个种子，无警报不能证明稳定。本次不更改默认配置。']
        (pub/'README.md').write_text('\n'.join(lines)+'\n')
        e.dump(pub/'final.json',dict(arms=res,interpretation='单种子初筛，无报警不能证明稳定。保持原默认配置。'))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:]==['cpu'])
