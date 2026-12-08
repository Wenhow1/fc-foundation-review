"""Fetch public references and metadata. No participant-level inputs."""

import csv
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

MODEL = "https://raw.githubusercontent.com/neuroquery/neuroquery_data/4580f86267fb7c14ac1f601e298cbed898d79f2d/neuroquery_model.zip"
ATLAS = "https://www.cognitiveatlas.org/api/v-alpha/concept"
MCI = "https://medlineplus.gov/mildcognitiveimpairment.html"
DISEASES = [
    ("autism", "autism", "D000067877"),
    ("ADHD", "adhd", "D001289"),
    ("schizophrenia", "schizophrenia", "D012559"),
    ("Alzheimer's disease", "alzheimer disease", "D000544"),
    ("mild cognitive impairment", "mild cognitive impairment", "M0555582"),
    ("depression", "depression", "D003866"),
    ("bipolar disorder", "bipolar disorder", "D001714"),
    ("Parkinson's disease", "parkinson disease", "D010300"),
    ("multiple sclerosis", "multiple sclerosis", "D009103"),
    ("addiction", "addiction", "D016739"),
]
REP = [
    "working memory",
    "language",
    "motor control",
    "visual perception",
    "self referential",
    "autism",
    "schizophrenia",
    "alzheimer disease",
]


def norm(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower()))


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "2",
                "--max-time",
                "120",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        part.replace(dest)
    return {
        "file": dest.name,
        "url": url,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


def main(root, voc):
    refs, diseases, controls = [], {}, []
    refs.append(fetch(ATLAS, root / "concepts.json"))
    concepts = json.loads((root / "concepts.json").read_text())
    for title, term, descriptor in DISEASES:
        url = "https://id.nlm.nih.gov/mesh/" + descriptor + ".json"
        rec = fetch(url, root / (descriptor + ".json"))
        refs.append(rec)
        entry = json.loads((root / rec["file"]).read_text())
        if descriptor == "M0555582":
            refs.append(fetch(MCI, root / "medline_mci.html"))
            definition = "Problems with memory or thinking greater than expected for age, with everyday independence largely preserved."
            definition_url = MCI
        elif term == "addiction":
            definition_url = "https://www.asam.org/quality-care/definition-of-addiction"
            refs.append(fetch(definition_url, root / "asam_addiction.html"))
            definition = (
                "A treatable chronic disease in which brain circuits, inheritance, environment, "
                "and experience interact. Substance use or other behaviors may become compulsive "
                "and continue despite harm."
            )
        else:
            concept = entry["preferredConcept"].split("/")[-1]
            definition_url = "https://id.nlm.nih.gov/mesh/" + concept + ".json"
            rec = fetch(definition_url, root / (concept + ".json"))
            refs.append(rec)
            definition = json.loads((root / rec["file"]).read_text())["scopeNote"][
                "@value"
            ]
        diseases[term] = {
            "title": title,
            "descriptor": entry["label"]["@value"],
            "definition": definition,
            "definition_url": definition_url,
            "descriptor_url": url,
        }
    with voc.open() as f:
        freqs = {s: float(p) for s, p in csv.reader(f)}
    intersection = {norm(c["name"]) for c in concepts} & freqs.keys()
    import numpy as np
    from scipy import sparse

    count_files = sorted(
        root.glob(
            "data-neuroquery_version-1_vocab-neuroquery7547_source-*_type-count_features.npz"
        )
    )
    assert len(count_files) == 4
    counts = sparse.load_npz(count_files[0]).astype(bool)
    for file in count_files[1:]:
        counts = counts.maximum(sparse.load_npz(file).astype(bool))
    words = (
        (root / "data-neuroquery_version-1_vocab-neuroquery7547_vocabulary.txt")
        .read_text()
        .splitlines()
    )
    common = {
        w for w, n in zip(words, np.asarray(counts.sum(axis=0)).ravel()) if n >= 2000
    }
    targets = sorted((intersection & common) | set(REP) | set(diseases))

    def control(term):
        url = "https://neurosynth.org/analyses/terms/" + quote(term) + "/"
        try:
            page = root / "ns" / (term + ".html")
            p = fetch(url, page)
            match = re.search(r'var analysis = "(\d+)"', page.read_text())
            if not match:
                raise ValueError("term page has no published analysis ID")
            aid = match.group(1)
            api = "https://neurosynth.org/api/analyses/" + aid + "/images"
            meta = root / "ns" / (term + ".json")
            m = fetch(api, meta)
            hits = [
                i
                for i in json.loads(meta.read_text())["data"]
                if i["name"] == term + ": association test"
            ]
            (item,) = hits
            img = fetch(
                "https://neurosynth.org" + item["download"],
                root / "ns" / (term + ".nii.gz"),
            )
            return dict(
                term=term,
                page=url,
                page_sha256=p["sha256"],
                api=api,
                api_sha256=m["sha256"],
                image_id=item["id"],
                status="ok",
                **img,
            )
        except (
            subprocess.CalledProcessError,
            ValueError,
            AttributeError,
            KeyError,
        ) as exc:
            return {"term": term, "page": url, "status": "pending", "reason": str(exc)}

    with ThreadPoolExecutor(max_workers=3) as pool:
        controls.extend(pool.map(control, targets))
    for name, data in [("refs", refs), ("diseases", diseases), ("controls", controls)]:
        (root / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )


def prepare(root):
    archive = root / "model.zip"
    record = fetch(MODEL, archive)
    if (
        record["sha256"]
        != "74c9963496ce56302e7385f4573df3ead6a5721dd3043888e0532639738b3f6f"
    ):
        raise ValueError("Model archive hash mismatch")
    with ZipFile(archive) as z:
        z.extractall(root)
    prefix = "data-neuroquery_version-1_vocab-neuroquery7547_"
    names = [
        "vocabulary.txt",
        *[
            "source-" + field + "_type-count_features.npz"
            for field in ("title", "abstract", "keywords", "body")
        ],
    ]
    for n in names:
        fetch(MODEL.rsplit("/", 1)[0] + "/data/" + prefix + n, root / (prefix + n))
    fine = json.loads(
        Path("reports/multiview_v1/radius10/fine_scale/source.json").read_text()
    )
    for n, meta in fine["files"].items():
        assert fetch(meta["raw_url"], root / n)["sha256"] == meta["sha256"]
    main(root, root / "neuroquery_model/vocabulary.csv")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
