from adhd20_row_replay import *
def main():
    ix=F/'corpus_v2_reader_20261117/cache/index.private.json'
    assert h(ix)=='e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c'
    ids={int(r['id']) for r in json.loads(ix.read_text()) if r['dataset']=='ADHD-200'}
    sample=json.loads(Path('sample.private.json').read_text());assert len(sample)==20
    rk=[];vals=[];private=[]
    for rec in sample:
        i=rec['id'];p=Path(rec['merged']);s=Path(rec['time_series']);alias=p.name.split('_session')[0]
        assert i in ids and 'NYU' not in str([p,s]).upper() and p.parent==P/'processed' and s.parent==raw/'Processed_ADHD_Power' and int(s.name.split('_session')[0].rsplit('-',1)[1])==i
        assert h(p)==rec['sha_fc']
        fc=np.load(p);site=s.name.split('-')[0]
        allts=sorted(s.parent.glob(s.name.split('_session')[0]+'_session*_power_TS.npy'))
        t=[np.load(q) for q in allts]
        runs=[np.load(P/'processed_corr_mat'/f'{alias}_{runkey(q)}_power.npy') for q in allts]
        n=len(t);synth=np.stack([calc(v) for v in t]);old=np.stack(runs)
        pair=np.triu_indices(len(fc),1);raws=old[:,pair[0],pair[1]].T;y=fc[pair]
        forms={'mean_r':old.mean(0),'mean_fisher':np.tanh(np.arctanh(np.clip(old,-.999999,.999999)).mean(0)),**{f'run{j+1}':o for j,o in enumerate(old)}}
        w=np.linalg.lstsq(raws[::2],y[::2],rcond=None)[0];linear=np.einsum('j,jkl->kl',w,old)
        wz=np.linalg.lstsq(np.arctanh(np.clip(raws[::2],-.999999,.999999)),np.arctanh(np.clip(y[::2],-.999999,.999999)),rcond=None)[0]
        forms['linear']=linear;forms['linear_z']=np.tanh(np.einsum('j,jkl->kl',wz,np.arctanh(np.clip(old,-.999999,.999999))))
        for perm in itertools.permutations(range(n)):
            avg=old[perm[0]].copy()
            for j in perm[1:]:avg=(avg+old[j])/2
            forms['recursive_'+''.join(str(j+1) for j in perm)]=avg
        # Direct checks for subsets and concatenation incl. per-run offsets.
        for k in range(1,n+1):
            for combo in itertools.combinations(range(n),k):
                tag=''.join(str(j+1) for j in combo)
                forms['subsetmean_'+tag]=old[list(combo)].mean(0)
                forms['concat_'+tag]=calc(np.concatenate([t[j] for j in combo],axis=1))
        err={k:float(np.max(np.abs(v-fc))) for k,v in forms.items()}
        strict=[k for k,v in err.items() if v<1e-7]
        vals.append(dict(site=site,n=n,max_single_replay=float(np.max(np.abs(synth-old))),direct=diff(np.tanh(np.arctanh(np.clip(synth,-1+1e-15,1-1e-15)).mean(0)),fc),w=w.tolist(),wz=wz.tolist(),error=err,strict=strict))
    Path('merge_checks.private.json').write_text(json.dumps(vals))
    for n in (1,3):
        q=[v for v in vals if v['n']==n];assert q
        # Only site-level summaries are publishable; no participant identifiers.
        report=dict(n=len(q),ts_to_final_maxima={k:max(v['direct'][k] for v in q) for k in ('max_abs','offdiag_max','row5_max','row10_max','bad')},ts_to_final_min_edge_r=min(v['direct']['edge_r'] for v in q),per_run_fc_worst=max(v['max_single_replay'] for v in q),
            linear_weights_by_rest_min=np.min([v['w'] for v in q],axis=0).tolist(),linear_weights_by_rest_max=np.max([v['w'] for v in q],axis=0).tolist(),
            worst_abs={k:max(v['error'][k] for v in q) for k in q[0]['error']},strict_rules_all=sorted(set.intersection(*(set(v['strict']) for v in q))))
        (out/f'merge_{n}run.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
