"""Read acquisition metadata for training people only; no external imaging or labels."""
from pathlib import Path
import json,csv
from collections import Counter
import nibabel as nib
D=Path(__file__).resolve().parent;root=D.parents[1];shared=Path('/data/data_repo/FC_dataset')
people=set(json.loads((D.parent/'task7-stable/split-design/Clean.json').read_bytes())['people'])
out={}
meta=json.loads((root.parent/'experiments/cpac966_augmentation_20261022/timeseries_manifest.json').read_bytes())
out['ABIDE-I_archive_TR']=dict(Counter(str(r['TR']) for r in meta if 'ABIDE-I/'+str(int(r['subject_id'])) in people))
for ds,folder in [('SZ_UCLA','SZ_UCLA/bids'),('ADNI2','ADNI2/raw-bids/ADNI_all')]:
    c=Counter()
    for k in people:
        if k.startswith(ds+'/'):
            for p in (shared/folder/k.split('/')[1]).glob('**/*task-rest*_bold.json'):
                c[str(json.loads(p.read_bytes()).get('RepetitionTime'))]+=1
    out[ds+'_sidecars']=dict(c)
# The signed time series in Clean are from the PKU subset. Link only existing training subject BOLD headers.
c=Counter()
for key in people:
    if not key.startswith('ADHD-200/'):continue
    i=key.split('/')[1].zfill(7)
    sub=shared/'ADHD-200/fmri/raw/Peking_preproc_filtfix'/i
    for p in sub.glob('sfnwmrda*_session_*_rest_*.nii.gz'):
        hdr=nib.load(p).header; units=hdr.get_xyzt_units()[1];c[str(float(hdr.get_zooms()[3]))+' '+units]+=1
out['ADHD_PKU_headers']=dict(c)
(D/'tr.json').write_text(json.dumps(out,indent=2))
