"""Register pre-ABIDE-II design cohorts and downstream roles without changing the final rosters."""
import json
import os
from collections import Counter
from pathlib import Path

from refreeze_2216 import identity, publish, read, sha


def run(root):
    os.umask(0o077)
    final = root / "split-2216"
    parent = root / "split-bni-emc"
    dest = root / "split-design"
    dest.mkdir(exist_ok=True, mode=0o700)
    final_sha = {"Clean": "2d8dc3f00aaf05657478a7e5a77fb3bc5e6ae4bfe8d145a0ceb33c42849a0ede",
                 "Clean+ABCD": "2fc6d87fbcc9335e420a15c3db348e5595824ae159f63aff3c32875a75bf1b88"}
    held = read(parent / "site-tests.json")
    roles = read(parent / "asd-development.json")
    heads = {t: [k for k in keys if not k.startswith("ABIDE-II/")] for t, keys in roles.items()}
    assert {k: len(v) for k,v in heads.items()} == {"asd":757,"adhd":416,"sz_pooled":171}
    assert all(p.startswith("SZ_UCLA/") for p in heads["sz_pooled"])
    test = {t: [r for r in rows if not r["key"].startswith("ABIDE-II/")] for t, rows in held.items()}
    assert {k:len(v) for k,v in test.items()} == {"asd":160,"adhd":127,"sz_pooled":127}
    excluded = {identity(r["key"]) for rs in held.values() for r in rs}
    assert not excluded.intersection(identity(k) for v in heads.values() for k in v)
    root_priv=root/"private"
    val=read(root_priv/"validation.json")
    stats = {}
    for group, n in (("Clean",3717),("Clean+ABCD",12809)):
        source=final/(group+".json")
        assert sha(source)==final_sha[group]
        roster=read(source)
        people=[k for k in roster["people"] if not k.startswith("ABIDE-II/")]
        assert len(people)==len(set(map(identity,people)))==n and len(roster["people"])-n==784
        assert not (set(map(identity,people)) & (excluded|set(map(identity,val))))
        if group=="Clean":
            baseline=people
        else:
            assert [k for k in people if not k.startswith("ABCD/")]==baseline
        by=dict(sorted(Counter(k.split("/")[0] for k in people).items()))
        roster.update(name="Design-"+group,people=people,n=n,by_dataset=by,version="task6-design-1201",
                      parent_sha256=final_sha[group],deferred_dataset="ABIDE-II")
        for key,f in (("validation_sha","validation.json"),("mask_sha","masks.bin"),("mask_index_sha","mask-index.json")):
            assert roster[key] == sha(root_priv/f)
        stats[group]=dict(n=n,sha256=publish(dest/(group+".json"),roster),by_dataset=by)
    receipt=dict(rosters=stats,validation_n=len(val),validation_sha=sha(root_priv/"validation.json"),
                 mask_sha=sha(root_priv/"masks.bin"),development_sha=publish(dest/"development.json",heads),
                 site_tests_sha=publish(dest/"site-tests.json",test),
                 development={t:len(v) for t,v in heads.items()},site_tests={t:len(v) for t,v in test.items()},
                 separate_external_ledgers={"ADHD_NYU":216,"HCP_Aging_reconstruction":73},
                 deferred_external={"ABIDE-II_BNI_1_EMC_1":112})
    publish(dest/"receipt.json",receipt)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    run(Path(__file__).resolve().parent)
