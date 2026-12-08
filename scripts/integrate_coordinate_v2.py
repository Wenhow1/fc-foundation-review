"""Build a private, split-aware Pearson-r PersonDataset and publish it atomically."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from corpus_v2_reader import PersonDataset, coordinate_path, ledger, load_view, sha, tsv

REPO = Path(__file__).resolve().parents[1]
COORD = REPO / 'configs/coordinates'
REPORTS = REPO / 'reports'
OLD = REPORTS / 'v2_row_audit/admission.tsv'


def write_rows(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def priority(key, purpose):
    return hashlib.sha256(('|'.join(('task17-v1', purpose, *key))).encode()).digest()


def admissions():
    rules = {}
    for path in sorted(REPORTS.rglob('admission.tsv')):
        for r in tsv(path):
            ds = r['dataset']
            src = r.get('source_atlas') or r['atlas']
            atlas = r.get('v2_atlas') or src
            if path == OLD:
                if r['decision'] not in ('labels_verified','fingerprint_pass'):
                    continue
                count = int(r['views'])
                prefix = {'HCP-Aging':'A02','HCP-YA':'A01','ABIDE-I':'ABIDE'}[ds]
                table = f'{prefix}_{atlas}.tsv'
            else:
                people = int(r['released_people'] if 'released_people' in r else r['eligible_people'])
                count = int(r['released_views'] if 'released_views' in r else r['eligible_person_views'])
                assert people == count
                if not count:
                    continue
                if 'rule' in r:
                    assert r['rule'] in ('A','B','C','D') and r['status'].lower() not in ('pending','hold','待核')
                table = r.get('coordinate_table') or ('A09_Shen268.tsv' if (ds,atlas)==('YaleNeuroConnect','Shen268') else atlas+'.tsv')
            table = str(coordinate_path(COORD,table).relative_to(REPO))
            assert (REPO/table).is_file(), table
            value = (atlas, table, count)
            if (ds,src) in rules and rules[ds,src] != value:
                raise ValueError(f'Conflicting releases for {ds}/{src}')
            rules[ds,src] = value
    return rules


def verified(path, digest):
    assert sha(path)==digest, f'Input changed: {path}'
    return path


def blocked_keys(base, receipt):
    checks = {}
    aliases = {'A01':'HCP-YA','A02':'HCP-Aging'}
    split = base/'stage1_scale_20261111/run/split.private.json'
    split_hash = next(v for k,v in receipt.items() if k.endswith('/stage1_scale_20261111/run/split.private.json'))
    hcp = json.loads(verified(split, split_hash).read_text())
    for k in ('test','validation'):
        checks['HCP_'+k] = {(aliases[a],s) for a,s in hcp[k]}
    for ds, filename in [('ABIDE','abide_ii_210.tsv'),('ADHD-200','adhd_200_216.tsv')]:
        f = REPO/'configs/holdouts'/filename
        checks[ds] = {(ds,str(int(r['participant_id']))) for r in tsv(verified(f,receipt['configs/holdouts/'+filename]))}
    assert {k:len(v) for k,v in checks.items()}=={'HCP_test':73,'HCP_validation':72,'ADHD-200':216,'ABIDE':210}
    return checks


def namespace(ds, person):
    if ds in ('ABIDE-I','ABIDE-II'):
        return 'ABIDE',str(int(person))
    return ds,str(int(person)) if ds=='ADHD-200' else person


def assemble(base,rules):
    receipt=json.loads((REPORTS/'corpus_v2_batch1/receipt.json').read_text())['sha256']
    denies=blocked_keys(base,receipt)
    old=base/'corpus_v2_reader_20261117/cache'
    index=json.loads(verified(old/'index.private.json',json.loads((REPORTS/'corpus_v2_reader/verification.json').read_text())['cache_index_sha256']).read_text())
    old_index={(r['dataset'],r['id']):r for r in index}
    path=base/'corpus_geometry_audit_20261117/corpus/views.private.tsv'
    candidates=[r for r in tsv(verified(path,receipt['corpus/views.private.tsv']))
                if r['atlas'] in old_index.get((r['dataset'],r['person_id']),{}).get('atlases',())]
    # Read only paths for people in the signed task-9 roster; all exclusion
    # checks finish before the reader opens any participant array.
    inventory=verified(base/'adhd_provenance_20261118/manifest.private.json',
                       '4abeb03f37097a6863104fc263c3404b70edb425444c49e1fd445c9511205571')
    for person in json.loads(inventory.read_text()):
        pid=str(person['id'])
        if ('ADHD-200',pid) not in old_index:
            continue
        assert person['site']!='NYU' and namespace('ADHD-200',pid) not in denies['ADHD-200']
        for src in ('AAL116','CC200'):
            paths=sorted(person['ts'][src])
            if not paths or ('ADHD-200',src) not in rules:
                continue
            for filename in paths:
                p=Path(filename).resolve()
                assert p.parent==Path('/data/data_repo/FC_dataset/ADHD-200/fmri/raw')/('Processed_ADHD_'+src)
                assert 'nyu' not in str(p).lower() and int(re.search(r'-(\d+)_session_',p.name)[1])==person['id']
            candidates.append(dict(dataset='ADHD-200',person_id=pid,atlas=src,path=paths[0],
                                   locator=json.dumps(paths),format='ROI timeseries',source='ADHD local sphere'))
    # Task 16 supplies one audited Pearson-r file per person and parcellation.
    audited=base/'task16_atlas_order_20261118/private'
    task16_products={('YaleNeuroConnect','Shen268'):268, ('YaleNeuroConnect','Shen368'):368,
                     ('LEMON','iPA391'):391}
    for (ds,src),n in task16_products.items():
        if (ds,src) not in rules:
            continue
        subjects=json.loads((audited/f'run_manifest_{n}.json').read_text())
        folder=audited/f'person_views_{n}'
        assert set(subjects)=={p.stem for p in folder.glob('*.npy')},folder
        for person in subjects:
            candidates.append(dict(dataset=ds,person_id=person,atlas=src,path=str(folder/(person+'.npy')),
                                   locator='',format='Pearson r',source='Task 16 person-level r'))
    # Additional sources outside the signed batch may supply a person-level source
    # table in the same schema. Counts and exclusion checks still apply.
    supplemental=base/'coordinate_v2_sources'
    for path in sorted(supplemental.glob('*.private.tsv')):
        candidates.extend(tsv(path))
    selected=defaultdict(dict)
    counts=Counter()
    for r in candidates:
        ds,person,src=r['dataset'],r['person_id'],r['atlas']
        if (ds,src) not in rules:
            continue
        atlas,table,_=rules[ds,src]
        if ds=='ADHD-200':
            assert 'nyu' not in r['path'].lower()
            if src=='Power264':
                assert Path(r['path']).parent==Path('/data/data_repo/FC_dataset/ADHD-200/fmri/processed')
        views=selected[ds,person]
        assert atlas not in views,(ds,person,atlas)
        views[atlas]=dict(r,atlas=atlas,source_atlas=src,coordinate_table=table)
        counts[ds,src]+=1
    for k,(_,_,expected) in rules.items():
        assert counts[k]==expected,(k,counts[k],expected)
    persons={namespace(*k) for k in selected}
    assert len(persons)==len(selected)
    intersections={k:len(persons & forbidden) for k,forbidden in denies.items()}
    assert not any(intersections.values()),intersections
    return selected,old,old_index,intersections


def build(base,out):
    rules=admissions()
    selected,old,old_index,intersections=assemble(base,rules)
    groups=defaultdict(list)
    for k in selected:
        groups[k[0]].append(k)
    validation=set()
    for keys in groups.values():
        ordered=sorted(keys,key=lambda k:priority(k,'validation'))
        validation.update(ordered[:int(len(keys)*.05+.5)])
    stage=Path(tempfile.mkdtemp(prefix='revision-',dir=out))
    (stage/'people').mkdir()
    index=[]; manifest=[]; counts=defaultdict(lambda:[set(),0])
    for i,(key,views) in enumerate(sorted(selected.items())):
        ds,person=key
        split='validation' if key in validation else 'train'
        payload={}
        archive=None
        if ds in ('HCP-YA','HCP-Aging','ABIDE-I'):
            previous=old_index[key]
            archive=np.load(verified(old/previous['cache'],previous['sha256']),allow_pickle=False)
        try:
            for atlas,r in sorted(views.items()):
                if archive is None:
                    fc,xyz,valid=load_view(r,COORD)
                else:
                    fc=archive['fc_'+r['source_atlas']]
                    xyz=archive['xyz_'+r['source_atlas']]
                    valid=archive['valid_'+r['source_atlas']]
                    np.testing.assert_array_equal(xyz,ledger(str(REPO/r['coordinate_table']))[0])
                assert fc.shape==(len(valid),len(valid)) and xyz.shape==(len(valid),3)
                assert np.isfinite(xyz).all() and np.isfinite(fc).all() and np.max(np.abs(fc))<=1
                assert np.allclose(fc,fc.T,rtol=0,atol=1e-5) and (fc.diagonal()==1).all()
                payload.update({'fc_'+atlas:fc,'xyz_'+atlas:xyz,'valid_'+atlas:valid})
                manifest.append(dict(dataset=ds,person_id=person,split=split,source_atlas=r['source_atlas'],atlas=atlas,
                                     coordinate_table=r['coordinate_table'],path=r['path'],locator=r['locator'],
                                     source_format=r['format'],cache_format='Pearson r'))
                for kind,name in [('dataset',ds),('atlas',atlas),('dataset_atlas',ds+'/'+atlas),('total','ALL')]:
                    for part in ('all',split):
                        c=counts[kind,name,part];c[0].add(key);c[1]+=1
        finally:
            if archive is not None:archive.close()
        file=f'people/{i:05}.npz'
        np.savez(stage/file,**payload)
        index.append(dict(dataset=ds,id=person,split=split,atlases=sorted(views),cache=file,sha256=sha(stage/file)))
    write_rows(stage/'views.private.tsv',manifest)
    (stage/'index.private.json').write_text(json.dumps(index))
    reader=PersonDataset(stage,split='all')
    indices={(r['dataset'],r['id']):i for i,r in enumerate(index)}
    smoke=[]
    for ds,keys in groups.items():
        for key in sorted(keys,key=lambda k:priority(k,'reader smoke'))[:5]:
            for atlas,fc,xyz,valid in reader[indices[key]]:
                r=selected[key][atlas]
                raw,pos,mask=load_view(r,COORD)
                np.testing.assert_allclose(fc,raw,atol=1e-6,rtol=0)
                np.testing.assert_array_equal(xyz,pos)
                np.testing.assert_array_equal(valid,mask)
                assert np.isfinite(fc).all() and np.isfinite(xyz).all()
                if ds=='ADHD-200':
                    assert valid[[4,9]].all()
                smoke.append(dict(dataset=ds,atlas=atlas,nodes=len(xyz)))
    summary=[dict(group=k,name=n,split=s,people=len(c[0]),views=c[1]) for (k,n,s),c in sorted(counts.items())]
    write_rows(stage/'counts.tsv',summary)
    partitions={}
    for part in ('train','validation'):
        actual=PersonDataset(stage,split=part)
        partitions[part]={(r['dataset'],r['id']) for r in actual.index}
        assert len(partitions[part])==len(actual)
    assert partitions['train'].isdisjoint(partitions['validation'])
    assert partitions['validation']==validation and set.union(*partitions.values())==set(selected)
    assert PersonDataset(stage).index==PersonDataset(stage,split='train').index
    proof=dict(holdout_intersections=intersections,train_validation_overlap=len(set.intersection(*partitions.values())),
               index_sha256=sha(stage/'index.private.json'),manifest_sha256=sha(stage/'views.private.tsv'),
               smoke_people={ds:min(5,len(keys)) for ds,keys in groups.items()},smoke_views=smoke,
               coordinate_sha256={t:sha(REPO/t) for _,t,_ in rules.values()},
               admission_inputs={str(p.relative_to(REPO)):sha(p) for p in sorted(REPORTS.rglob('admission.tsv'))})
    (stage/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    link=stage.with_name(stage.name+'.link')
    link.symlink_to(stage.name)
    os.replace(link,out/'current')
    return stage


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    print(build(args.base.resolve(),args.out.resolve()))
