"""Frozen, one-shot external scoring. Individual features and probabilities stay on the server."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import fcntl
import functools
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from metrics import SEED, REPLICATES, boot
from protocol import (BASELINES, LEAVEOUT, METRICS, MODELS, PRIMARY, TASKS, TRAIN_COUNTS,
                      digest, identity, read, verified_manifest, write)

OUT = Path(__file__).resolve().parent
D = OUT.parent
ROOT = D.parents[1]
sys.path.insert(0, str(D))
from frozen_checkpoint import base, bind, location
from native import T, auc, f, h, legacy, torch
from v2_release import GEOMETRY, load_roster
from tg0 import loadts, tangent

ATLAS_ORDER = {'asd': ('CC200', 'AAL116'), 'adhd': ('Power264',), 'ucla': ('Power264',)}
EVALUATION_END = 1796616000


class Waiting(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def cohorts():
    split = D.parent/'task6/split-design'
    receipt = read(split/'receipt.json')
    for name, field in [('development.json', 'development_sha'), ('site-tests.json', 'site_tests_sha')]:
        assert digest(split/name) == receipt[field]
    for root in (OUT/'diseases', OUT/'hcp'):
        if not (root/'manifest.private.json').is_file():
            raise Waiting('等待学校来源清单和 SHA-256')
    source = verified_manifest(OUT/'diseases')
    for name in ('supplement','restored','cc200-ext'):
        supplement=OUT/name
        if (supplement/'manifest.private.json').is_file():
            for key,by_atlas in verified_manifest(supplement)['sources'].items():
                for atlas,files in by_atlas.items():
                    source['sources'].setdefault(key,{}).setdefault(atlas,[]).extend(str(supplement/p) for p in files)
    hcp = verified_manifest(OUT/'hcp')['people']
    official = read(split/'development.json')
    held = read(split/'site-tests.json')
    _, training = load_roster(split.parent, 'Clean+ABCD', design=True)
    _, clean = load_roster(split.parent, 'Clean', design=True)
    val_file = split.parent/'private/validation.json'
    assert digest(val_file) == receipt['validation_sha']
    validation = read(val_file)
    development = set(k for keys in official.values() for k in keys)
    index = ROOT/'data/task21_scale/v21/index.private.json'
    assert digest(index) == f.INDEX_SHA
    authorized = {r['dataset']+'/'+r['id']:r for r in read(index)}
    external, dev, counts = {}, {}, {}
    for task, key in (('asd', 'asd'), ('adhd', 'adhd'), ('ucla', 'sz_pooled')):
        labels = {r['key']:r for r in read(D.parent/'task30/private'/(key+'.json'))}
        ext = [dict(labels[r['key']], site=r['site']) for r in held[key]]
        assert all(labels[r['key']]['site'] == r['site'] for r in held[key])
        assert len(ext) == TASKS[task][1]
        external[task] = ext
        _, rows = h.roster(base/'development', task, False)
        verified, _ = f.approved_rows(base/'development', task)
        assert all(r['key'] == v['dataset']+'/'+v['id'] for r,v in zip(rows,verified,strict=True))
        saved = read(D/'eval/B11'/(task+'.private.json'))
        folds = dict(zip(saved['keys'], saved['fold'], strict=True))
        assert set(r['key'] for r in rows) == set(official[key])
        dev[task] = [dict(labels[r['key']], fold=folds[r['key']]) for r in rows
                     if task != 'adhd' or labels[r['key']]['site'] in ('PKU', 'KKI')]
        assert len(dev[task]) == TRAIN_COUNTS[task] and {r['fold'] for r in dev[task]} == set(range(5))
    external['nyu'] = [dict(key='ADHD-200/'+r['participant_id'], site='NYU',
                            y=int(int(r['dx_code']) != 0), series=r['series']) for r in source['nyu']]
    external['hcp'] = [dict(key=k, site='HCP-Aging') for k in hcp]
    external['asd-cc'] = [r for r in external['asd'] if 'CC200' in authorized[r['key']]['atlases']]
    disjoint = {'pretraining': set(map(identity, training)), 'pretraining_clean': set(map(identity, clean)),
                'development': set(map(identity, development)), 'fixed_validation': set(map(identity,validation))}
    for task, rows in external.items():
        keys = set(identity(r['key']) for r in rows)
        assert len(keys) == len(rows)
        expected = TASKS[task][1]
        assert expected is None or len(rows) == expected
        overlap = {part:len(keys & used) for part,used in disjoint.items()}
        assert not any(overlap.values()), (task, overlap)
        site_stats = {}
        for site in sorted({r['site'] for r in rows}):
            y = Counter(r.get('y') for r in rows if r['site'] == site)
            site_stats[site] = {'n':sum(y.values())}
            if task != 'hcp':
                site_stats[site].update(cases=y[1], controls=y[0])
        counts[task] = dict(n=len(rows), sites=site_stats, overlap=overlap,
                            roster_sha256=hashlib.sha256('\n'.join(sorted(r['key'] for r in rows)).encode()).hexdigest())
    assert set(r['site'] for r in external['asd']) == {'UM_1', 'YALE'}
    assert sum(r['y'] for r in external['asd']) == 80
    assert set(r['site'] for r in external['adhd']) == {'OHSU', 'NI'}
    assert set(r['site'] for r in external['ucla']) == {'COBRE'}
    assert all('Power264' in authorized[r['key']]['atlases'] and 'AAL116sphere' in authorized[r['key']]['atlases']
               for r in external['ucla'] + dev['ucla'])
    published = OUT/'cohorts.json'
    if not published.is_file() or read(published) != counts:
        write(published, counts)
    return dev, external, authorized, source


def score_grid(y, probs, site, within_site):
    return auc(y, probs, site) if within_site else roc_auc_score(y, probs)


def from_gram(train, test):
    mu = train.mean(0)
    center = train - mu - mu[:,None] + mu.mean()
    cross = test - mu - test.mean(1)[:,None] + mu.mean()
    scale = center.trace() / len(train)
    assert scale > 0 and np.isfinite(scale)
    values, vectors = np.linalg.eigh(center / scale)
    retain = values > max(1, values[-1]) * 1e-12
    root = values[retain]**.5
    names = vectors[:,retain]
    return names * root, cross / scale @ names / root


def fit_final(features, train, test, site_endpoint):
    y = np.array([r['y'] for r in train])
    site = np.array([r['site'] for r in train])
    folds = np.array([r['fold'] for r in train])
    oof = {c: np.full(len(y), np.nan) for c in h.CS}
    records = []
    all_ids = np.arange(len(train) + len(test))
    gram = features @ features.T
    for k in range(6):
        fit_ids = np.flatnonzero(folds != k)
        pred_ids = np.flatnonzero(folds == k) if k < 5 else all_ids[len(train):]
        assert len(set(y[fit_ids])) == 2 and (k == 5 or len(set(y[pred_ids])) == 2)
        K, L = gram[np.ix_(fit_ids, fit_ids)], gram[np.ix_(pred_ids, fit_ids)]
        x,z = from_gram(K,L)
        if k == 5:
            assert all(np.isfinite(a).all() for a in oof.values())
            chosen = max(h.CS,key=lambda c:np.mean([score_grid(y[folds==j],oof[c][folds==j],site[folds==j],site_endpoint)
                                                      for j in range(5)]))
        for c in h.CS if k < 5 else (chosen,):
            lr = LogisticRegression(C=c, class_weight='balanced', solver='newton-cholesky',
                                    max_iter=2000,tol=1e-8).fit(x,y[fit_ids])
            ys = y[pred_ids] if k < 5 else np.array([r['y'] for r in test])
            p = lr.predict_proba(z)[:,1]
            fit_probs = lr.predict_proba(x)[:,1]
            records.append(dict(fold=k if k < 5 else None, C=c, n_train=len(fit_ids), n_eval=len(pred_ids),
                                train_loss=log_loss(y[fit_ids],fit_probs,labels=[0,1]),
                                train_auc=roc_auc_score(y[fit_ids],fit_probs),
                                evaluation='dev-inner' if k < 5 else 'external',
                                loss=log_loss(ys,p,labels=[0,1]), auc=roc_auc_score(ys,p) if len(set(ys))==2 else None))
            if k < 5:
                oof[c][pred_ids]=p
    return p, chosen, records


def match_scan(scans, fc, allow_fisher_pool):
    if not scans:
        return [], None
    tri = np.triu_indices(len(fc),1)
    correlations=np.array([np.corrcoef(x.T)[tri] for x in scans])
    distance=np.max(abs(correlations-fc[tri]),axis=1)
    best=int(distance.argmin())
    if distance[best]<=1e-4:
        return [scans[best]],float(distance[best])
    if allow_fisher_pool and len(scans)>1:
        pooled=np.tanh(np.arctanh(np.clip(correlations,-1+1e-15,1-1e-15)).mean(0))
        error=float(np.max(abs(pooled-fc[tri])))
        if error<=1e-4:
            return scans,error
    return [],None


@functools.lru_cache(maxsize=1)
def development_ts():
    folder=D/'tg0-lw'
    primary=read(D.parent/'task10/index.private.json')
    extra=read(folder/'sources.private.json')
    other=read(folder/'extra.private.json') if (folder/'extra.private.json').is_file() else {}
    supplemental = OUT/'cc200-dev'
    if (supplemental/'manifest.private.json').is_file():
        approved = verified_manifest(supplemental)['sources']
        other = dict(other)
        for key, atlases in approved.items():
            available = other.get(key, {})
            other[key] = dict(available, CC200=[str(supplemental/p) for p in atlases['CC200']])
    return primary, extra, other


def dev_scan(row, atlas, fc):
    primary,extra,other=development_ts()
    key=row['key']
    candidates=[D.parent/'task10/series'/p for p in primary.get(key,{}).get(atlas, [])]
    candidates += [Path(p) for source in (extra,other) for p in source.get(key,{}).get(atlas, [])]
    ix=np.triu_indices(len(fc),1)
    scans=[z for p in candidates if p.is_file() and (z:=loadts(p,len(fc))) is not None]
    return min(scans, key=lambda x:np.max(abs(np.corrcoef(x.T)[ix]-fc[ix]))) if scans else None


def atlas_fc(row, atlas, index, seen, adhd_xyz):
    if 'series' in row:
        ts=loadts(OUT/'diseases'/row['series'],264)
        if ts is None:
            raise ValueError('Invalid NYU ROI time series')
        x=np.corrcoef(ts.T).astype('float32')
        np.fill_diagonal(x,1.)
        return 'ADHD-200/Power264',torch.from_numpy(x),adhd_xyz
    source=index[row['key']]
    view,x,xyz=next(iter(legacy.e.w.views(dict(source,atlases=[atlas]),legacy.e.DATA,seen)))
    assert view == atlas
    cell=source['dataset']+'/'+atlas
    return GEOMETRY.get(cell,cell),x,xyz


def classify(tag, model, build, model_dir, inputs, task):
    dev, ext, index, source=inputs
    head='adhd' if task=='nyu' else 'asd' if task=='asd-cc' else task
    train,test=dev[head],ext[task]
    test_keys=[r['key'] for r in test]
    seen=set()
    official_adhd=next(index[r['key']] for r in dev['adhd'] if 'Power264' in index[r['key']]['atlases'])
    _,_,xyz=atlas_fc({'key':official_adhd['dataset']+'/'+official_adhd['id']},'Power264',index,seen,None)
    out=np.full(len(test),np.nan)
    atlas_log={}
    chosen_by_atlas={}
    coverage={}
    trained_keys=set()
    for atlas in ('CC200',) if task=='asd-cc' else ATLAS_ORDER[head]:
        train_atlas=[r for r in train if atlas in index[r['key']]['atlases']]
        ix=np.array([i for i,r in enumerate(test) if 'series' in r or atlas in index[r['key']]['atlases']], dtype=int)
        if not len(ix):
            continue
        test_atlas=[test[i] for i in ix]
        features=[];missing=Counter();deviation=[];usable_train=[];usable_test=[];averaged=0
        for idx,row in enumerate(train_atlas+test_atlas):
            phase='development' if idx<len(train_atlas) else 'external'
            cell,fc,coords=atlas_fc(row,atlas,index,seen,xyz)
            if tag=='Pearson':
                features.append(fc.numpy()[np.triu_indices(len(fc),1)])
            elif tag=='Tangent':
                if phase=='development':
                    scan=dev_scan(row,atlas,fc.numpy())
                    scans=[scan] if scan is not None else []
                    if task=='asd-cc':
                        scans,delta=match_scan(scans,fc.numpy(),False)
                        if delta is not None:
                            deviation.append(delta)
                elif 'series' in row:
                    scan=loadts(OUT/'diseases'/row['series'],len(fc))
                    scans=[scan] if scan is not None else []
                else:
                    files=source['sources'].get(row['key'],{}).get(atlas,[])
                    candidates=[x for name in files if (x:=loadts(OUT/'diseases'/name,len(fc))) is not None]
                    scans,delta=match_scan(candidates,fc.numpy(),row['site']=='OHSU' and atlas=='Power264')
                    if delta is not None:
                        deviation.append(delta)
                if not scans:
                    missing[phase]+=1
                    continue
                averaged+=len(scans)>1
                features.append(np.mean([LedoitWolf().fit(scan).covariance_ for scan in scans],axis=0))
            else:
                graph=build(cell,fc,coords,torch.zeros_like(fc,dtype=torch.bool),None,False)
                with torch.inference_mode():
                    features.append(model.encode([graph])[0].numpy().ravel())
            if phase=='development':
                usable_train.append(row)
            else:
                usable_test.append(ix[idx-len(train_atlas)])
        coverage[atlas]=dict(development=len(train_atlas),external=len(test_atlas),missing=dict(missing),
                             averaged_runs=averaged,max_matched_pearson_error=max(deviation,default=None))
        write(model_dir/(task+'-availability.json'),coverage)
        final_ix=np.asarray(usable_test,dtype=int)
        if not len(final_ix):
            continue
        trained_keys.update(r['key'] for r in usable_train)
        matrix=np.array(features,dtype='float64')
        if tag=='Tangent':
            with np.load(D/'tg0-lw'/(atlas+'-reference.npz'),allow_pickle=False) as pretraining_reference:
                assert pretraining_reference['people'] > 0
                matrix=tangent(matrix,pretraining_reference['inv'])
        values,c,logs=fit_final(matrix,usable_train,[test[i] for i in final_ix],head=='adhd')
        chosen_by_atlas[atlas]=c
        atlas_log[atlas]=logs
        previously=~np.isfinite(out[final_ix])
        out[final_ix[previously]]=values[previously]
    required={r['key'] for r in train if task!='asd-cc' or 'CC200' in index[r['key']]['atlases']}
    if not np.isfinite(out).all() or trained_keys != required:
        raise Waiting(f'待补匹配的 ROI 时序，外部缺 {int((~np.isfinite(out)).sum())} 人，开发缺 {len(required-trained_keys)} 人')
    write(model_dir/(task+'.private.json'),dict(model=tag, cohort=task, keys=test_keys,
          y=[r['y'] for r in test],sites=[r['site'] for r in test],p=out.tolist(),threshold=.5,
          C=chosen_by_atlas, fit=atlas_log, atlas_coverage=coverage,
          tangent_reference='TG0-fixed' if tag=='Tangent' else None))
    result,_=boot(test,{tag:out})
    write(model_dir/(task+'.json'),dict(n=len(test), **result[tag], coverage=coverage,C=chosen_by_atlas,
          tangent_reference='TG0-fixed' if tag=='Tangent' else None))


def hcp_readout(tag,model,build,model_dir,external,ck):
    from hcp_coordinate_holdout import FAMILIES, coordinates
    from gps_baseline_v1 import make_mask
    from weekend11 import TG1_TASK15
    if tag in TG1_TASK15:
        from train_tg1_task15 import score_view
    root=OUT/'hcp'
    atlas_coords=coordinates(ROOT/'data/gps_stability_20261118')
    errors=[];signature=hashlib.sha256()
    with np.load(root/'train-reference.npz',allow_pickle=False) as ref:
        denominator=ref['errors'][...,0,1].mean(0)
        expected=str(ref['mask'])
    for i,row in enumerate(external['hcp']):
        with np.load(root/f'hcp-{i:03d}.npz',allow_pickle=False) as bank, torch.inference_mode():
            key=bank['ids'].tolist()
            assert row['key']=='HCP-Aging/'+key[1] and key[0]=='A02'
            loss=[]
            for n,atlas_id in zip(sorted(FAMILIES), bank['atlases'].tolist(), strict=True):
                x=torch.from_numpy(bank[f'0_{n}']);y=torch.from_numpy(bank[f'1_{n}'])
                mask=make_mask({'subject_key':key},{'atlas_id':atlas_id,'fc':x},'validation',0)
                signature.update(mask.numpy().tobytes())
                ij=mask.triu(1).nonzero().T
                atlas=FAMILIES[n]
                g=build('HCP-Aging/'+atlas,x,atlas_coords[key[0],n]['true'],mask,None,False)
                if tag in TG1_TASK15:
                    values=score_view(model,g,atlas,ij)
                else:
                    z=model.encode([g])[0];pred=[]
                    for block in ij.split(2048,1):
                        u,v=z[block[0]],z[block[1]]
                        pred.append(model.decoder(torch.cat((u+v,(u-v).abs(),u*v),1)).flatten())
                    values=torch.cat(pred)
                loss.append(float((values.double()-y[tuple(ij)]).square().mean()))
            errors.append(float(np.mean(loss)))
    assert signature.hexdigest()==expected and denominator.shape==(73,)
    losses=np.asarray(errors)
    ix=np.random.default_rng(SEED).integers(73,size=(REPLICATES,73))
    explained=100*(1-losses.mean()/denominator.mean())
    train_mse=ck['history'][-1]['val_recon']
    write(model_dir/'hcp.private.json',dict(keys=[r['key'] for r in external['hcp']],errors=errors,den=denominator.tolist()))
    write(model_dir/'hcp.json',dict(n=73,explained=explained,mse=float(losses.mean()),fixed_dev_mse=train_mse,
           fixed_dev_space='切空间' if tag in TG1_TASK15 else 'Pearson',
           ci95=np.quantile(100*(1-losses[ix].mean(1)/denominator[ix].mean(1)),[.025,.975]).tolist(),
           mask_sha256=expected))


def worker(tag):
    directory=OUT/'scores'/tag
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        score_all(tag)


def score_all(tag):
    directory=OUT/'scores'/tag
    directory.mkdir(parents=True,exist_ok=True)
    saved=directory/'state.json'
    model=build=ck=None
    is_baseline=tag in BASELINES
    try:
        private_inputs=cohorts()
        if not is_baseline:
            if not location(tag).is_file():
                if (D/'jobs'/tag/'failed.json').is_file():
                    write(saved,dict(state='protected',reason='历史训练保护停，无 E20'))
                    return
                write(saved,dict(state='waiting',reason='等正式 E20'))
                return
            model, build, ck, weights,_=bind(tag)
            sha=digest(weights)
            accepted=D/'eval'/tag/'complete.json'
            if accepted.exists():
                assert read(accepted)['sha']==sha
            binding=directory/'binding.json'
            if binding.exists():
                assert read(binding)['sha256']==sha
            else:
                write(binding,dict(sha256=sha))
        pending={}
        done=[]
        tasks=(*PRIMARY,*(('asd-cc',) if tag in (*LEAVEOUT, 'B11', 'Tangent', 'Pearson') else ()),
               *(('hcp',) if not is_baseline else ()))
        for task in tasks:
            result=directory/(task+'.json')
            if result.exists():
                done.append(task)
                continue
            write(saved,dict(state='running',task=task,done=done,updated=time.time()))
            print(tag,task,flush=True)
            try:
                if task=='hcp':
                    hcp_readout(tag,model,build,directory,private_inputs[1],ck)
                else:
                    classify(tag,model,build,directory,private_inputs,task)
                done.append(task)
            except Waiting as exc:
                pending[task]=str(exc)
            except Exception:
                pending[task]='评分失败，见服务器日志'
                traceback.print_exc()
        write(saved,dict(state='partial' if pending else 'complete',done=done,pending=pending,updated=time.time()))
    except Waiting as exc:
        write(saved,dict(state='waiting',reason=str(exc),updated=time.time()))
    except Exception:
        write(saved,dict(state='failed',reason='配置或输入验收失败，见服务器日志',updated=time.time()))
        traceback.print_exc()


def main():
    os.umask(0o077)
    if sys.argv[1:]:
        for model in sys.argv[1:]:
            assert model in MODELS
            worker(model)
        return
    cohorts()
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        primary=('Pearson','Tangent','B11',*(m for m in MODELS if m not in ('Pearson','Tangent','B11') and not m.startswith('TG1-')))
        with ProcessPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker,primary,chunksize=1))
            conditional=[m for m in MODELS if m.startswith('TG1-')]
            while conditional and time.time()<EVALUATION_END:
                pending=[m for m in conditional if not location(m).is_file() and not (D/'jobs'/m/'failed.json').exists()]
                list(pool.map(worker,[m for m in conditional if m not in pending],chunksize=1))
                conditional=pending
                if conditional:
                    time.sleep(30)


if __name__=='__main__':
    main()
