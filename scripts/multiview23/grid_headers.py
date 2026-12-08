"""Atlas grid metadata only. For ADHD use only files explicitly matching the admissible roster."""
from collections import Counter
from pathlib import Path
import json
import nibabel as nib

def header(path):
    image=nib.load(path)
    return json.dumps(dict(shape=image.shape[:3],affine=image.affine.tolist()),sort_keys=True)

def main():
    rows=json.load(open("coordinate_v2_task17/current/index.private.json"))
    allowed={p["id"] for p in rows if p["dataset"]=="ADHD-200"}
    rows=json.load(open("adhd_provenance_20261118/manifest.private.json"))
    counts=Counter(); matched=0
    for p in rows:
        if int(p['id']) not in {int(i) for i in allowed}:continue
        assert p['site'].upper()!='NYU'
        for name in p['bold']:
            f=Path(name).resolve()
            assert int(f.parent.name)==p['id'] and 'nyu' not in str(f).lower()
            counts[header(f)]+=1
        matched+=bool(p['bold'])
    result={"ADHD-200":{"eligible":len(allowed),"matched_people":matched,"grids":[[json.loads(k),v] for k,v in counts.items()]}}
    import sys
    sys.path.insert(0,str(Path("task15_sampling_20261118/scripts/task15").resolve()))
    from compare_sampling import scans
    other={}
    for ds,_,path,_ in scans():other.setdefault(ds,Counter())[header(path)]+=1
    for ds,grids in other.items():result[ds]={"source":"paired re-extraction grid","grids":[[json.loads(k),v] for k,v in grids.items()]}
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
