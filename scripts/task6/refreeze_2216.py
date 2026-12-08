"""Reissue the two site-frozen rosters with the confirmed ABCD admission policy."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    data = (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    tmp_path = Path(tmp.name)
    try:
        try:
            os.link(tmp_path, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("Existing freeze differs: " + path.name)
    finally:
        tmp_path.unlink()
    return sha(path)


def identity(key):
    ds, person = key.split("/", 1)
    if ds in ("ABIDE-I", "ABIDE-II"):
        return "ABIDE", int(person.replace("sub-", ""))
    return ds, person


def run(root, reference):
    os.umask(0o077)
    if sha(reference) != "df93238f260f4f1babc3643f780a6bc641003a50aa66404a1d1793551312bdaf":
        raise ValueError("Expected split_bni_emc.json from bbac4e9")
    parent = root / "split-bni-emc"
    dest = root / "split-2216"
    dest.mkdir(mode=0o700, exist_ok=True)
    ref = read(reference)
    for name, expected in ref["sha256"].items():
        assert sha(parent / name) == expected
    private = root / "private"
    site = read(parent / "abide2-site.json")
    holdout = {"BNI_1", "EMC_1"}
    all_tests = read(parent / "site-tests.json")
    excluded = {identity(r["key"]) for group in all_tests.values() for r in group}
    validation = read(private / "validation.json")
    assert len(validation) == len(set(validation)) == 191
    excluded.update(map(identity, validation))
    external_asd = all_tests["asd"]
    assert {r["site"] for r in external_asd if r["key"].startswith("ABIDE-I/")} == {"UM_1", "YALE"}
    assert {r["key"] for r in external_asd if r["key"].startswith("ABIDE-II/")} == {p for p, s in site.items() if s in holdout}
    clean = read(parent / "Clean.json")["people"]
    combined = read(parent / "Clean+ABCD.json")["people"]
    abcd = [p for p in combined if p.startswith("ABCD/")]
    assert [p for p in combined if not p.startswith("ABCD/")] == clean
    assert len(abcd) == len(set(abcd)) == 9092 and not set(abcd).intersection(clean)
    assert {p for p in clean if p.startswith("ABIDE-II/")} == {p for p, s in site.items() if s not in holdout}
    assert sum(p.startswith("ABIDE-II/") for p in clean) == 784
    policy = dict(source="ABCD9092.mat:fMRI", rows="1..268 in stored order",
                  included=9092, roi_exclusions=[], special_masks=[], global_fc_correction=False,
                  pearson_transform="tanh of stored Fisher z")
    out = {}
    for name, people, expected in (("Clean", clean, 4501), ("Clean+ABCD", combined, 13593)):
        identities = {identity(p) for p in people}
        assert len(identities) == len(people) == expected and not identities.intersection(excluded)
        original = read(parent / (name + ".json"))
        common = {k: original[k] for k in ("validation_sha", "mask_sha", "mask_index_sha")}
        for key, file in (("validation_sha", "validation.json"), ("mask_sha", "masks.bin"), ("mask_index_sha", "mask-index.json")):
            assert common[key] == sha(private / file)
        counts = dict(sorted(Counter(p.split("/", 1)[0] for p in people).items()))
        roster = dict(version="task6-20261201-2216", name=name, site_revision="bbac4e9",
                      parent_sha256=ref["sha256"][name + ".json"], people=people, n=expected,
                      by_dataset=counts, **common)
        if name == "Clean+ABCD":
            roster["abcd_policy"] = policy
        out[name] = dict(n=expected, by_dataset=counts, sha256=publish(dest / (name + ".json"), roster))
    receipt = dict(version="task6-20261201-2216", site_revision="bbac4e9", roster=out,
                   validation_n=len(validation), **common, abcd_policy=policy,
                   abide2_train=784, abide2_external=112, external_overlap=0)
    publish(dest / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("reference", type=Path)
    args = ap.parse_args()
    run(args.root, args.reference)
