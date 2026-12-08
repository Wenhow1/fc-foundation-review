"""Verify the attention export, resolve exact duplicates by paper ID and build v0 W."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from working_memory_column import ROOT, ale, project, read_groups, sha
from working_memory_power import run as project_power, save, table


def citations(path):
    papers = defaultdict(set)
    for record in re.split(r'^%0 ', path.read_text(), flags=re.M)[1:]:
        def field(prefix):
            return next(line[len(prefix):].strip() for line in record.splitlines() if line.startswith(prefix))
        key = field('%A ').split('|')[0] + ', ' + field('%D ')
        papers[key].add(field('%2 BrainMap ID = '))
    return papers


def run(inputs, atlas, output, concept='attention'):
    report = ROOT/'reports/sleuth_v0'/concept
    audit = json.loads((report/'export_audit.json').read_text())
    raw = inputs/f'{concept}_v0_subject_groups_MNI.txt'
    work = inputs/f'{concept}_v0.work'
    assert all(sha(f)==audit['inputs'][f.name]['sha256'] for f in (raw,work))
    ref = inputs/(f'{concept}_v0_citations.txt' if concept != 'attention' else 'attention_v0.txt')
    papers = citations(ref)
    assert set.union(*papers.values()) == {p.text for p in ET.parse(work).findall('.//simplePaper/id')}
    groups = read_groups(raw)
    exact = defaultdict(list)
    rows = []
    for block,(headers,n,coords) in enumerate(groups,1):
        author_years = {h.split(':',1)[0] for h in headers}
        ids = set.union(*(papers[key] for key in author_years))
        rows.append(dict(block=block,group=f'B{block}',header=' | '.join(headers),candidate_ids='|'.join(sorted(ids)),
                         n_export=n,n_ale=n,raw_foci=len(coords),unique_foci=len(set(coords)),decision='include',
                         reason='Exported subject group; paper ambiguous' if len(ids)!=1 else 'Exported subject group'))
        if len(ids)==1:
            exact[next(iter(ids)),frozenset(coords)].append(block)
    for (paper,_),blocks in exact.items():
        if len(blocks)==1:
            continue
        best=min(blocks,key=lambda b:(rows[b-1]['n_export'],b))
        for b in blocks:
            row=rows[b-1]
            row.update(group=f'B{best}',n_ale=rows[best-1]['n_export'],
                       decision='include' if b==best else 'exclude',
                       reason=f'Identical within paper {paper}, blocks {blocks}, retained {best} (minimum N; first on tie)')
    save(report/'group_ledger.tsv',rows)
    image=output/f'{concept}_ALE_z.nii.gz'
    ale(raw,report/'group_ledger.tsv',output,image_name=image.name,papers=audit['workspace_papers'],
        experiments=audit['workspace_selected_experiments'])
    project(image,atlas,report,'sleuth')
    project_power(image,report)
    result=json.loads((output/'ale_counts.json').read_text())
    for label,file in [('Glasser360','sleuth_W.tsv'),('Power264','power264_sleuth_W.tsv')]:
        vals=table(report/file)
        w=np.array([float(row['W']) for row in vals])
        assert np.isfinite(w).all() and (w>=0).all()
        np.testing.assert_allclose(w.sum(),1)
        result[label]={'n_effective':1/float(w@w),'top10':[(vals[i].get('ROI') or vals[i]['Power_row'],w[i]) for i in np.argsort(-w,kind='stable')[:10]]}
    result.update(citation_export_sha256=sha(ref),ale_z_sha256=sha(image))
    (report/'model_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('inputs','atlas','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--concept',choices=('attention','language','vision','inhibition','valence','social_cognition','motor_execution'),default='attention')
    args=parser.parse_args()
    run(args.inputs,args.atlas,args.output,args.concept)
