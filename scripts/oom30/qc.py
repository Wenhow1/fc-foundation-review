"""Server-private preprocessing ledger. PI's denoising and FC are not yet defined."""
import csv
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
from guard import BASE,ROOT,write
import sys
sys.path.insert(0,str(BASE/'code'))
import prep_only_1127 as p

def audit(row,folder):
    frames=p.verify(row)['frames']
    svgs={}
    for pattern in ('*desc-flirt*bbr_bold.svg','*space-MNI152NLin2009cAsym_T1w.svg','*space-MNI152NLin6Asym_T1w.svg'):
        svg=p.product(folder,pattern)
        xml=ET.parse(svg).getroot()
        assert xml.tag.endswith('svg') and any(e.tag.endswith('image') for e in xml.iter())
        svgs[pattern]=dict(file=str(svg.relative_to(folder)),sha256=p.w.sha(svg))
    # Compare both normalized brain masks on the BOLD grid, without applying
    # a diagnostic cut-off or converting a numerical score into visual approval.
    from nibabel.processing import resample_from_to
    overlap={}
    for space in p.SPACES:
        derivatives=folder/'derivatives'
        anat_paths=[q for q in derivatives.rglob('*space-'+space+'_res-2_desc-brain_mask.nii.gz') if q.parent.name=='anat']
        func_paths=[q for q in derivatives.rglob('*space-'+space+'_res-2_desc-brain_mask.nii.gz') if q.parent.name=='func']
        assert len(anat_paths)==len(func_paths)==1
        target=p.w.nib.load(func_paths[0]); native=p.w.nib.load(anat_paths[0])
        fm=np.asarray(target.dataobj)>0
        am=np.asarray(resample_from_to(native,(target.shape,target.affine),order=0).dataobj)>0
        assert fm.any() and am.any()
        overlap[space]=2*int(np.count_nonzero(fm&am))/(int(fm.sum())+int(am.sum()))
    motion=p.product(folder,'*desc-confounds_timeseries.tsv')
    with motion.open() as fp:data=list(csv.DictReader(fp,delimiter='\t'))
    assert len(data)==frames
    fd=np.array([float(x['framewise_displacement']) if x['framewise_displacement']!='n/a' else np.nan for x in data])
    finite=fd[np.isfinite(fd)]
    assert len(finite) and np.all(finite>=0)
    def marked(prefix):
        keys=[k for k in data[0] if k.startswith(prefix)]
        return {i for i,r in enumerate(data) if any(r[k]=='1' or r[k]=='1.0' for k in keys)}
    ns=marked('non_steady_state_outlier');mot=marked('motion_outlier')
    return dict(preproc_frames=frames,input_frames=frames,preproc_removed=0,fd_valid=len(finite),fd_missing=frames-len(finite),
                fd_mean_mm=finite.mean(),fd_p95_mm=np.percentile(finite,95),fd_max_mm=finite.max(),
                flagged_motion=len(mot),flagged_nonsteady=len(ns),flagged_union=len(ns|mot),
                unflagged_frames=frames-len(ns|mot),censoring='no formal postprocessing/censoring applied',
                normalized_mask_dice=overlap,registration_overlays=svgs,registration_visual_rating='await human visual review',
                AAL116_FC='待核',AAL116sphere_FC='待核',downstream_eligible=False)
def main():
    rows=p.w.eligible();assert len(rows)==686
    dest=ROOT/'private/qc';dest.mkdir(parents=True,exist_ok=True)
    while True:
        done=passed=0
        for row in rows:
            folder=p.PRIVATE/row['person'];ticket=folder/p.RECEIPT
            if not ticket.is_file():continue
            done+=1
            report=dest/(row['person']+'.json')
            if report.exists() and 'normalized_mask_dice' in p.w.read(report):passed+=1;continue
            try:
                record=audit(row,folder);write(report,record);passed+=1
            except Exception as e:
                write(report.with_suffix('.review'),dict(reason=type(e).__name__,FC='待核'))
        write(ROOT/'qc_status.json',dict(preproc_complete=done,checked=passed,review=done-passed,FC='待核',time=time.strftime('%F %T %z')))
        if done==len(rows) and done==passed:return
        time.sleep(120)
if __name__=='__main__':os.umask(0o077);main()
