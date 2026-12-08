"""Cross-check the CAB-NP source tables, label images and two independently audited FC orders."""
import argparse,csv,hashlib,json
from pathlib import Path
from zipfile import ZipFile
import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass
from scipy.optimize import linear_sum_assignment


def lines(path):
    return path.read_text().splitlines()


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle,delimiter='\t'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(work, reference):
    registry=work.parent/'atlas_registry_20261110'
    atlas=registry/'official/HCP_Tijhuis2022/Glasser'
    src=reference/'labelkey.txt'
    cab=table(src)[:360]
    names=[r['GLASSERLABELNAME'] for r in cab]
    networks=[int(r['NETWORKKEY']) for r in cab]
    assert len(set(names))==len(cab)==360 and set(networks)==set(range(1,13))
    official_assign=[int(v) for v in lines(reference/'cortex_parcel_network_assignments.txt')]
    assert networks==official_assign
    short=lines(atlas/'annotation/GlasserFreesurfer_region_names_short.txt')[:360]
    assert [v.casefold() for v in names]==[(v+'_ROI').casefold() for v in short]
    volume=atlas/'info/MMP_in_MNI_corr.nii.gz'
    img=nib.load(volume)
    labels=np.asarray(img.dataobj).astype(int)
    codes=np.r_[1:181,201:381]
    assert np.array_equal(np.unique(labels),np.r_[0,codes])
    centers=nib.affines.apply_affine(img.affine,center_of_mass(labels!=0,labels,codes))
    published=np.loadtxt(atlas/'annotation/GlasserFreesurfer_positions.txt')[:360]
    # FSL's coordinate convention can differ by a fixed header-space shift. This specific source
    # declares millimetre centroids; compare the published numbers directly to the NIfTI affine.
    max_error=float(np.max(np.abs(centers-published)))
    assert max_error<.01
    hcp=table(registry/'derived/Glasser379/A01_fc_row_to_atlas.tsv')
    assert hcp==table(registry/'derived/Glasser379/A02_fc_row_to_atlas.tsv')
    hcp_idx={r['fc_label']:int(r['fc_row_1based']) for r in hcp[:360]}
    assert set(names)==set(hcp_idx)
    reference_tables=work/'correlation_evidence.npz'
    with np.load(reference_tables) as ev:
        assert np.array_equal(ev['codes'],codes)
        for group in ('group1','group2'):
            assert np.array_equal(linear_sum_assignment(-ev[group])[1],np.arange(360))
    joined=work/'configs/glasser_cabnp/cortical_rows.tsv'
    assert [(int(r['ABIDE_row_1based']),int(r['HCP_row_1based']),int(r['volume_key']),r['ROI'],
              int(r['network_1based']),r['network_name']) for r in table(joined)]==[
        (i+1,hcp_idx[n],int(codes[i]),n,networks[i],cab[i]['NETWORK']) for i,n in enumerate(names)]
    other=Path('/data/data_repo/FC_dataset/ABIDE')
    thickness=other/'meta/Glasser_standarized.csv'
    with ZipFile(other/'raw/compare-surf-tools-master.zip') as z:
        exported=next(s for s in z.namelist() if s.endswith('/FS6.0/Glasser_standarized.csv'))
        assert hashlib.sha256(z.read(exported)).hexdigest()==digest(thickness)
    result={'parcel_count':360,'network_count':12,'centroid_max_coordinate_difference_mm':max_error,
            'networks':{str(k):{'name':next(r['NETWORK'] for r in cab if int(r['NETWORKKEY'])==k),
                                  'count':networks.count(k)} for k in sorted(set(networks))},
            'source_commit':'e4ea9fd709ead8616843924b717c6abce62ea05c','label_key_hash':digest(src),
            'network_assignment_hash':digest(reference/'cortex_parcel_network_assignments.txt'),
            'reference_volume_hash':digest(volume),'reference_fsl_coordinates_hash':digest(atlas/'annotation/GlasserFreesurfer_positions.txt'),
            'joined_rows_hash':digest(joined),'hemispheres':['ABIDE left then right','HCP right then left'],
            'structural_thickness_csv_confirmed_separate':True}
    (work/'mapping_evidence.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path);parser.add_argument('reference',type=Path)
    a=parser.parse_args();prepare(a.work.resolve(),a.reference.resolve())
