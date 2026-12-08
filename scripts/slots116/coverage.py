"""Target assignments use the registered source support, independent of FC and labels."""
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

B=Path('/root/autodl-tmp/fc/runs/arch25')
S=B/'slots116'
repo=B/'slots45/repo'
sys.path[:0]=[str(repo/'scripts'/x) for x in ('multiscale26','multiview23','')]
from build import OLD, support, fractions
from multiscale_views import Volume,sha,get_ledgers


def main():
    os.chdir(repo)
    ref=B/'slots45/d45ref'
    aal=ref/'aal.nii.gz'
    assert sha(aal)=='40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2'
    ho=S/'ref/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz'
    xml=S/'ref/HarvardOxford-Subcortical.xml'
    assert sha(ho)=='b7e0c54535885de6f3f04d17461a2959aa1df50bfbe9bd53b713925aabc6f330'
    assert sha(xml)=='576f825bcc51e2afaa5411aef85858091fcaf823e27415f9f263fbca4743ba8b'
    labels=[int(k.attrib['index'])+1 for k in ET.parse(xml).findall('.//label') if k.text.strip()=='Brain-Stem']
    assert labels==[8]
    target=Volume.load(aal);stem=Volume.load(ho)
    sums={name:digest for digest,name in (l.split(maxsplit=1) for l in Path('reports/multiscale_views/reference_sha256.txt').read_text().splitlines())}
    for name in ('geometry.npz','aal.nii.gz','CC200.nii.gz'):
        assert sha(ref/name)==sums[name]
    with np.load(ref/'geometry.npz') as f:geom={k:f[k] for k in f.files}
    tables=get_ledgers(geom);ledger=tables['ABIDE_AAL116']
    keys=ledger.label_key.to_numpy();tissue=ledger.tissue.to_numpy()
    np.testing.assert_array_equal(np.unique(target.data[target.data>0]),np.sort(keys))
    lut=np.zeros(max(keys)+1,int);lut[keys]=np.arange(1,117)
    old=B/'slots45/audit29';idx=json.loads((old/'partial-index.json').read_text())
    matrices=S/'matrices';matrices.mkdir(exist_ok=True)
    records=[]
    own=Path(os.environ.get('OWN_MASK_DIR',S/'ref/own'))
    full=S/'full45'
    all45=json.loads((full/'index.json').read_text())
    assert len(all45)==26 and all(all45[k]['sha256']==entry['sha256'] for k,entry in idx.items())
    for cell in sorted(json.loads((OLD/'matrices/index.json').read_text())):
        row={'cell':cell};records.append(row)
        samples=list(support(cell,geom,tables,ref,ref,own))
        w116=[];stem_count=0;unknown=0
        for _,pts,w,ix in samples:
            if not len(pts):
                unknown+=1;w116.append(np.zeros(116));continue
            ids=lut[target.sample(pts)]
            w116.append(fractions(ids,w,116))
            hits=stem.sample(pts)==8
            if ix is not None:
                # HCP cortical grayordinates are surface vertices. Only subcortical
                # volume grayordinates can belong to the volumetric brain stem.
                hits&=geom['vertex'][ix]<0
            stem_count+=int(w[hits].sum()/w.sum()>=.5)
        mat=np.stack(w116)
        assert np.all(mat>=0) and np.all(mat.sum(1)<=1+1e-8)
        if cell=='ABIDE-I/AAL116':np.testing.assert_array_equal(mat,np.eye(116))
        np.save(matrices/(cell.replace('/','__')+'.npy'),mat)
        entry=all45[cell];path=full/entry['file'];assert sha(path)==entry['sha256']
        m45=np.load(path);assert m45.shape==(len(mat),45)
        row.update(n_roi=len(mat),status='measured',brainstem_ge50=stem_count,undefined_support=unknown)
        for dim,m,groups in [(45,m45,np.repeat(['cortex','subcortex','cerebellum'],[17,16,12])),(116,mat,tissue)]:
            empty=m.sum(0)==0
            row[f'empty{dim}']=int(empty.sum())
            for group in ('cortex','subcortex','cerebellum'):
                row[f'{dim}_{group}']=int(np.sum(empty&(groups==group)))
            row[f'zeroROI{dim}']=int(np.sum(m.sum(1)==0))
            row[f'mean_assign{dim}']=float(m.sum(1).mean())
    assert len(records)==26
    with (S/'coverage.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)

if __name__=='__main__':main()
