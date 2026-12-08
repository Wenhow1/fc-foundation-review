"""Rebuild both aggregate tables from exactly 100 aligned outer folds."""
import tempfile
from pathlib import Path
import summary37
from experiment import BANK,TASKS,MODELS,OUT,ROOT,PRIVATE,PUBLIC,cohort,sources,read,digest,dump

def audit():
    target=ROOT/"supplement/reports"
    fit_dirs=[BANK/"fits"/t/m for t in TASKS for m in MODELS]
    for d in fit_dirs:
        assert {p.name for p in d.glob("fold*.npz")}=={f"fold{k}.npz" for k in range(5)}
    receipt=read(OUT/"verification.json")
    with tempfile.TemporaryDirectory(dir=ROOT/"supplement") as tmp:
        dest=Path(tmp)
        for name in ("smoke.json","design.json"):
            (dest/name).symlink_to(OUT/name)
        summary37.OUT=dest
        try:
            summary37.publish()
        finally:
            summary37.OUT=OUT
        assert read(dest/"verification.json")==receipt
        for name,sha in receipt["sha256"].items():
            assert digest(OUT/name)==digest(dest/name)==sha
    spec=read(PUBLIC/"freeze.json")["adhd"]
    scans=sources()[0]["people"]
    changed={k for k,r in scans.items() if k.startswith("ADHD-200/") and r.get("replace")}
    assert all(set(scans[k]["replace"])=={"AAL116sphere","CC200sphere"} for k in changed)
    pre=read(PRIVATE.parent/"reports/downstream_gpu_v1/preflight.json")["tasks"]["adhd"]
    assert pre["atlas"]==spec["atlas"]=="Power264" and pre["n"]==543
    counts=[]
    for k in range(5):
        f=PUBLIC/"adhd"/f"fold{k}.txt"
        assert digest(f)==spec["files"][f.name]
        counts.append(len(changed & set(f.read_text().splitlines())))
    assert sum(counts)==len(changed)==78
    dump(target/"original_audit.json",dict(**receipt,task30_adhd_atlas=pre["atlas"],task30_people=pre["n"],
         rescan_people_by_original_fold=counts,affected_by_multirun_sphere_cache=[0]*5))
if __name__=="__main__":
    audit()
