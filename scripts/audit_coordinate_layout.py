"""Audit static atlas labels and coordinate layouts. Inputs are templates and archived label lists."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass


def records(p, delimiter='\t'):
    with p.open() as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_table(p, rows):
    with p.open('w') as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(data, annotations, registry, coords):
    provenance = json.loads((coords/'provenance.json').read_text())
    inputs = {}

    def track(p):
        inputs['/'.join(p.parts[-3:]) if p.parent.name in ('A01','A02') or p.name.endswith('_atlas.tsv') or p.name=='atlas_label_keys.tsv' else p.name] = sha(p)
        return p

    bn = records(track(data/'brainnetome.csv'), ',')
    bn_reference = {int(r['index']):r for r in bn}
    cbig = records(track(next(data.rglob('*400Parcels*Centroid_RAS.csv'))), ',')
    tian = track(data/'Tian_names.txt').read_text().split()
    tian_xyz = np.loadtxt(track(data/'Tian_cog.txt'))
    names_and_xyz = dict(zip(tian, tian_xyz))
    bn_image=nib.load(track(next(data.rglob('BN_Atlas_246_2mm.nii.gz'))))
    segmentation=np.asarray(bn_image.dataobj)
    volume_keys=sorted(set(np.unique(segmentation))-{0})
    assert volume_keys==list(range(1,247))
    vox=center_of_mass(np.ones(segmentation.shape),segmentation,volume_keys)
    volume_centers=nib.affines.apply_affine(bn_image.affine,vox)
    bn_lut={int(line.split()[0]):line.split()[1] for line in track(next(data.rglob('BN_Atlas_246_LUT.txt'))).read_text().splitlines() if line.strip()}
    sections = []
    evidence = []
    unclear = []
    checked = []
    summary = {}
    for family,n in [('Schaefer116',116),('BN246',246),('Gordon349',349),('Glasser379',379),('Schaefer416',416)]:
        lut = {int(r['atlas_key']):r['label'] for r in records(track(registry/'derived'/family/'atlas_label_keys.tsv'))}
        dlabels = [p for p in registry.rglob('*.dlabel.nii') if len(nib.load(p).header.get_axis(0).label[0])-1==n]
        dlabel, = dlabels
        original = nib.load(track(dlabel)).header.get_axis(0).label[0]
        assert all(original[k][0]==v for k,v in lut.items())
        target = n in (246,416)
        if target:
            part = next(annotations.rglob('BNA246_region_names_positions.txt' if n==246 else '*400Parcels*positions.txt'))
            raw = np.loadtxt(track(part))
            names = track(next(part.parent.glob('*names_short.txt'))).read_text().split()
            fixed = raw.copy()
            start = 0 if n==246 else 16
            fixed[start:] = raw[start:].ravel(order='C').reshape(n-start,3,order='F')
            assert len(names)==len(set(names))==n
            author = {v:i for i,v in enumerate(names)}
        for cohort in ('A01','A02'):
            rows = records(coords/f'{cohort}_{family}.tsv')
            regrows = records(track(registry/'derived'/family/f'{cohort}_fc_row_to_atlas.tsv'))
            meta = [json.loads(track(p).read_text()) for p in (data/'dataset_metadata/CIFTI_original_labels'/cohort).glob('*.json')]
            saved, = [m for m in meta if len(m['labels'])==n]
            assert len(rows)==len(regrows)==len(lut)==n
            assert [r['label'] for r in rows]==saved['labels']
            for i,(r,m) in enumerate(zip(rows,regrows),1):
                k=int(r['label_key'])
                assert k==int(m['atlas_label_key']) and lut[k]==m['fc_label']==r['label']
                assert i==int(m['fc_row_1based'])==int(r['fc_row']) and m['geometry_matches_example']=='True'
                if r['hemisphere'] in ('L','R'):
                    assert (1 if r['hemisphere']=='R' else -1)*float(r['x_mm'])>0
                if not target:
                    continue
                label=r['label'];side=r['hemisphere']
                if n==246:
                    assert bn_lut[k]==label
                    np.testing.assert_allclose(volume_centers[k-1],[float(r[c+'_mm']) for c in 'xyz'],atol=1e-9,rtol=0)
                    ref=bn_reference[k]
                    assert label==ref['subregion']+'_'+ref['hemi'] and side==ref['hemi']
                    name=side+'_'+ref['subregion']
                    xyz=np.array([float(ref[c+'.mni']) for c in 'xyz'])
                    source='brainGraph Brainnetome'
                elif k<=16:
                    assert label==tian[k-1] and label.endswith('-'+side.lower()+'h')
                    name=side+'_'+label.split('-')[0]
                    xyz=names_and_xyz[label]
                    source='Tian S1'
                else:
                    ref=cbig[k-17]
                    assert int(ref['ROI Label'])==k-16 and label==ref['ROI Name']
                    assert label.startswith('7Networks_'+side+'H_')
                    name=label.replace('7Networks_'+side+'H_',side+'_')
                    xyz=np.array([float(ref[c]) for c in 'RAS'])
                    source='CBIG Schaefer400'
                j=author[name]
                np.testing.assert_array_equal(raw[j],[float(r['author_'+c]) for c in 'xyz'])
                np.testing.assert_array_equal(fixed[j],xyz)
                assert xyz[0]*(1 if side=='R' else -1)>0
                delta=float(np.linalg.norm(xyz-[float(r[c+'_mm']) for c in 'xyz']))
                line=dict(cohort=cohort,atlas=family,fc_row=i,label_key=k,label=label,hemisphere=side,author_row=j+1,
                          independent_source=source,restored_x=xyz[0],restored_y=xyz[1],restored_z=xyz[2],
                          exact_reference_match=1,distance_to_adopted_mm=delta)
                evidence.append(line)
                if delta>5:
                    unclear.append(line)
            checked.append(f'{cohort}_{family}')
            sections.append({'cohort':cohort,'source_atlas_id':saved['atlas'],'family':family,'rows_verified':n})
            if target:
                vals=[r['distance_to_adopted_mm'] for r in evidence if r['cohort']==cohort and r['atlas']==family]
                summary[f'{cohort}_{family}']={'max_mm':max(vals),'median_mm':float(np.median(vals)),'gt5':sum(v>5 for v in vals)}
    out=coords/'layout_review';out.mkdir(exist_ok=True)
    write_table(out/'coordinate_reference_check.tsv',evidence)
    write_table(out/'remaining_distances_over_5mm.tsv',unclear)
    write_table(out/'fc_row_metadata_check.tsv',sections)
    controls=coords/'shuffled_seed11';controls.mkdir(exist_ok=True)
    manifest={}
    for tag in checked+['ABIDE_AAL116','ABIDE_CC200','ABIDE_Glasser360']:
        source_file=coords/(tag+'.tsv')
        assert sha(source_file)==provenance['coordinate_table_sha256'][source_file.name]
        rows=records(source_file)
        assert [int(r['fc_row']) for r in rows]==list(range(1,len(rows)+1))
        assert len({r['label_key'] for r in rows})==len({r['label'] for r in rows})==len(rows)
        assert all(int(r['voxels'])+int(r['vertices'])>0 for r in rows)
        if tag=='ABIDE_Glasser360':
            crosswalk=records(coords.parent/'glasser_cabnp/cortical_rows.tsv')
            hcp=records(coords/'A01_Glasser379.tsv')
            for cr in crosswalk:
                a=rows[int(cr['ABIDE_row_1based'])-1]; b=hcp[int(cr['HCP_row_1based'])-1]
                assert a['label']==b['label']==cr['ROI'] and a['hemisphere']==b['hemisphere']
        idx=np.random.Generator(np.random.PCG64(11)).permutation(len(rows))
        assert sorted(idx.tolist())==list(range(len(rows)))
        result=[]
        for i,j in enumerate(idx):
            a,b=rows[i],rows[j]
            result.append(dict(fc_row=a['fc_row'],target_label=a['label'],source_fc_row=b['fc_row'],source_label=b['label'],
                               **{k+'_mm':b[k+'_mm'] for k in 'xyz'}))
        p=controls/(tag+'.tsv');write_table(p,result)
        manifest[tag]={'source_sha256':sha(source_file),'table_sha256':sha(p),'unchanged_rows':int((idx==np.arange(len(idx))).sum()),
                       'permutation_sha256':hashlib.sha256((''.join(f'{j+1}\n' for j in idx)).encode()).hexdigest()}
    (out/'audit.json').write_text(json.dumps({'template_and_source_sha256':inputs,'restored_vs_adopted':summary,
        'seed':11,'generator':'NumPy PCG64 reset separately per row table, source row for target row; permutation hashed as one decimal 1-based source row plus LF per line',
        'controls':manifest},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference_data','annotations','registry','coordinates'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    main(*vars(args).values())
