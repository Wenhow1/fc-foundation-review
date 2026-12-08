"""Fetch the pinned Schaefer volume and its official key-to-name table; verify Git blob identities."""
import hashlib
import json
from pathlib import Path
import urllib.request
import nibabel as nib
import numpy as np

REV='634f676630929a71297852d01dd92a287103e861'
BASE='stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/'
VOL='Schaefer2018_100Parcels_17Networks_order_FSLMNI152_1mm.nii.gz'
LUT='Schaefer2018_100Parcels_17Networks_order.txt'

def fetch(dest,out):
    dest.mkdir(parents=True,exist_ok=True)
    sources={}
    for path in (VOL,'freeview_lut/'+LUT):
        api=f'https://api.github.com/repos/ThomasYeoLab/CBIG/contents/{BASE}{path}?ref={REV}'
        item=json.load(urllib.request.urlopen(api,timeout=30))
        blob=urllib.request.urlopen(item['download_url'],timeout=30).read()
        key=hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()
        assert len(blob)==item['size'] and key==item['sha']
        name=Path(path).name
        (dest/name).write_bytes(blob)
        sources[name]=dict(url=item['html_url'],raw_url=item['download_url'],git_blob=key,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())
    image=nib.load(dest/VOL)
    assert np.array_equal(image.header.get_zooms(),[1,1,1])
    assert np.array_equal(np.unique(np.asarray(image.dataobj)),np.arange(101))
    labels=[s.split()[:2] for s in (dest/LUT).read_text().splitlines() if s.strip()]
    assert [int(k) for k,_ in labels]==list(range(1,101)) and len({label for _,label in labels})==100
    assert all(label.startswith('17Networks_') for _,label in labels)
    (out/'labels.tsv').write_text('key\tlabel\n'+''.join(k+'\t'+label+'\n' for k,label in labels))
    (out/'source.json').write_text(json.dumps(dict(repository='ThomasYeoLab/CBIG',commit=REV,files=sources,shape=image.shape,affine=image.affine.tolist()),indent=2)+'\n')
if __name__=='__main__':
    import sys
    fetch(*map(Path,sys.argv[1:]))
