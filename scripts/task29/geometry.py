import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def terms50(root):
    with (root/'terms.tsv').open() as f:
        terms={int(x['term_id']):x for x in csv.DictReader(f,delimiter='\t') if x['node_type']=='concept' and x['low_frequency']=='False' and x['constant_map']=='False'}
    corr={}
    with gzip.open(root/'edges.tsv.gz','rt') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['relation_id']=='3':
                a,b=int(r['src']),int(r['dst'])
                if a in terms and b in terms:corr[min(a,b),max(a,b)]=float(r['weight'])
    assert len(corr)==len(terms)*(len(terms)-1)//2
    pool=set(terms);selected=[];rows=[]
    while len(selected)<50:
        def key(i):
            penalty=max((corr[min(i,j),max(i,j)] for j in selected),default=-1.)
            return penalty,-int(terms[i]['document_count']),i
        i=min(pool,key=key);k=key(i)
        rows.append((len(rows)+1,i,terms[i]['title'],-k[1],k[0] if selected else 'NA'))
        selected.append(i);pool.remove(i)
    return selected,rows,len(terms)

def geometry(report,out):
    base=report/'multiview_v1/radius10';ext=report/'multiscale_views_v2';kw=report/'knowledge_w_v0'
    dirs=[base/'matrices',base/'fine_scale/matrices',ext/'matrices',kw]
    indices=[read(d/'index.json') for d in dirs]
    replay={r['cell']:r for r in csv.DictReader((ext/'geometry_replay.tsv').open(),delimiter='\t')}
    selected,rows,eligible=terms50(kw)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'concepts50.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['order','term_id','concept','documents','maximum_signed_r_when_added']);w.writerows(rows)
    catalog={};six={};done={}
    for cell in sorted(indices[0]):
        entries=[i[cell] for i in indices]
        paths=[d/e['file'] for d,e in zip(dirs,entries)]
        for path,e in zip(paths,entries):assert sha(path)==e['sha256']
        assert replay[cell]['schaefer100_float32_exact']=='True' and replay[cell]['reference_sha256']==entries[1]['sha256']
        assert len({p.stem for p in paths})==1
        stem=paths[0].stem
        if cell.split('/')[0] in ('ADNI2','COBRE','SZ_UCLA') and cell.split('/')[1] in ('Power264','AAL116sphere'):
            assert stem.endswith('-4mm') and all(indices[n][cell]['sha256']==indices[n]['ADHD-200/'+cell.split('/')[1]]['sha256'] for n in range(3))
            six[cell]=dict(reference=entries[1]['sha256'],v2=entries[2]['sha256'],radius_mm=10,control_float32_exact=True)
        if stem not in done:
            with np.load(paths[-1],allow_pickle=False) as z:
                pos={int(i):k for k,i in enumerate(z['term_id'])}
                a=np.array(z['raw'][[pos[i] for i in selected]].T,dtype=float)
                assert not np.isinf(a).any()
                a=np.maximum(np.nan_to_num(a,nan=0.),0);den=a.max(0)
                mat=np.divide(a,den,out=np.zeros_like(a),where=den>0).astype('float32')
                assert mat.shape==(entries[-1]['columns'],50)
                p=out/(stem+'.npz');np.savez_compressed(p,Knowledge50=mat)
                done[stem]=dict(file=p.name,sha256=sha(p),zero_columns=int((den==0).sum()))
        catalog[cell]=done[stem]
    assert len(catalog)==26 and len(six)==6
    (out/'index.json').write_text(json.dumps(catalog,indent=2)+'\n')
    (out/'geometry_check.json').write_text(json.dumps(dict(cells=26,eligible_concepts=eligible,six=six,concepts_sha256=sha(out/'concepts50.tsv')),indent=2)+'\n')
if __name__=='__main__':
    geometry(Path('reports'),Path('reports/multiview_c5/knowledge/matrices'))
