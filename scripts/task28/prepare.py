"""School-only inventory. Resolve approved site and person before opening any scan."""
import csv
import hashlib
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path("/data/data_repo/FC_dataset")
TASK = Path("/data2/project-user/neurostorm_2d/fc_foundation/task28_expansion")
PRIVATE = TASK / "private"
SITES = {"EMC_1": 54, "ETHZ_1": 37, "GU_1": 75, "IU_1": 40, "KKI_1": 211,
         "KUL_3": 28, "NYU_1": 78, "NYU_2": 27, "OHSU_1": 93, "ONRC_2": 50}


def rows(path):
    with path.open(encoding="utf-8-sig", errors="surrogateescape") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def inside(path, root):
    if not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("source path escapes allowed root")
    return path


def scan_person(cohort, site, folder, person):
    sub = inside(folder / person, folder.resolve())
    if sub.is_symlink():
        raise ValueError("subject directory is a symlink")
    # One session and one rest run per person, fixed by sorted filename.
    for session in [sub] + sorted(sub.glob("ses-*")):
        inside(session, sub)
        func_dir, anat_dir = session / "func", session / "anat"
        if not (func_dir.is_dir() and anat_dir.is_dir()):
            continue
        for directory in (func_dir, anat_dir):
            inside(directory, sub)
        bolds = sorted(func_dir.glob(person + "_*task-rest*_bold.nii.gz"))
        t1s = sorted(anat_dir.glob(person + "_*T1w.nii.gz"))
        if not (bolds and t1s):
            continue
        bold = inside(bolds[0], sub)
        acq = re.search(r"_acq-([^_]+)", bold.name.lower())
        matched = [t for t in t1s if acq and "_acq-" + acq[1] + "_" in t.name.lower()]
        t1 = inside((matched or t1s)[0], sub)
        meta = bold.with_name(bold.name[:-7] + ".json")
        if not meta.is_file():
            expected = "task-rest" + ("_acq-" + acq[1] if acq else "") + "_bold.json"
            found = [p for p in folder.glob("task-rest*json") if p.name.lower() == expected]
            meta = found[0] if len(found) == 1 else None
        return dict(dataset=cohort, site=site, person=person, bold=str(bold),
                    t1=str(t1), json=str(inside(meta, folder)) if meta else None)


def eth_ids():
    cache = PRIVATE / "eth_official_ids.json"
    if not cache.exists():
        prefix = "data/Projects/ABIDE2/RawData/ABIDEII-ETHZ_1/"
        url = "https://s3.amazonaws.com/fcp-indi/?" + urllib.parse.urlencode(
            {"list-type": "2", "prefix": prefix, "delimiter": "/"})
        with urllib.request.urlopen(url, timeout=25) as response:
            root = ET.parse(response).getroot()
        if root.findtext("{*}IsTruncated") != "false":
            raise ValueError("incomplete ETH site directory listing")
        pattern = re.compile(re.escape(prefix) + r"sub-(\d+)/")
        ids = sorted(int(m[1]) for item in root.findall("{*}CommonPrefixes/{*}Prefix")
                     if (m := pattern.fullmatch(item.text)))
        if len(set(ids)) != 37:
            raise ValueError("ETH site count changed")
        cache.write_text(json.dumps(ids))
    ids = set(json.loads(cache.read_text()))
    if len(ids) != 37:
        raise ValueError("ETH site cache incomplete")
    return ids


def inventory():
    deny = TASK / "code/abide_ii_210.tsv"
    if hashlib.sha256(deny.read_bytes()).hexdigest() != "c03abd2492d9bf687a4c2aed33d237a91fa16a2875534b9bf97b0df4e0f5103f":
        raise ValueError("sealed roster hash mismatch")
    sealed = {int(r["participant_id"].removeprefix("sub-")) for r in rows(deny)}
    assert len(sealed) == 210
    records = []
    for site in SITES:
        raw = ROOT / "ABIDE2/RawData" / ("ABIDEII-" + site)
        phenotype = raw / "participants.tsv"
        if site == "ETHZ_1":
            # Published ETH-only BIDS subject directory manifest, no mixed-site archive.
            ids = eth_ids()
        else:
            ids = {int(r["participant_id"].removeprefix("sub-")) for r in rows(phenotype)
                   if r["site_id"].strip() in {"ABIDEII-" + site, site,
                       "ABIDEII-OILH_2" if site == "ONRC_2" else site}}
        ids -= sealed
        seen = set()
        for folder in [raw, ROOT / "ABIDE2/bides" / ("ABIDEII-" + site)]:
            if not folder.is_dir():
                continue
            inside(folder, ROOT / "ABIDE2")
            for name in sorted(folder.glob("sub-*")):
                if not re.fullmatch(r"sub-\d+", name.name):
                    continue
                ident = int(name.name[4:])
                if ident not in ids or ident in seen:
                    continue
                record = scan_person("ABIDE-II", site, folder, name.name)
                if record:
                    records.append(record)
                    seen.add(ident)
        if len(seen) > SITES[site]:
            raise ValueError(f"{site}: count exceeds historical site inventory")
    sr = ROOT / "SRPBS-SZ"
    for row in rows(sr / "participants.tsv"):
        person = row["participant_id"]
        if not re.fullmatch(r"sub-\d+", person):
            raise ValueError("invalid SRPBS ID")
        record = scan_person("SRPBS-SZ", row["site"], sr, person)
        if record:
            records.append(record)
    keys = [(r["dataset"], int(r["person"][4:])) for r in records]
    assert len(keys) == len(set(keys))
    return records


def choose(records, dataset):
    pool = [r for r in records if r["dataset"] == dataset and r["json"]]
    # Include slow/short-TR sites and both SRPBS acquisitions in the pilot.
    sites = ["EMC_1", "IU_1", "KKI_1", "NYU_1", "ONRC_2"] if dataset == "ABIDE-II" else ["KTT", "KUT", "KTT", "KUT", "KTT"]
    ranked = sorted(pool, key=lambda r: hashlib.sha256(("28/" + r["person"]).encode()).digest())
    chosen = []
    for site in sites:
        candidates = [r for r in ranked if r["site"] == site and r not in chosen]
        if candidates:
            chosen.append(candidates[0])
    return chosen


if __name__ == "__main__":
    records = inventory()
    pilot = sum((choose(records, d) for d in ("ABIDE-II", "SRPBS-SZ")), [])
    for name, value in [("inventory", records), ("pilot", pilot)]:
        (PRIVATE / (name + ".json")).write_text(json.dumps(value, indent=2))
        print(name, dict(Counter(r["dataset"] for r in value)), dict(Counter(r["site"] for r in value)))
