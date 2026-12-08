"""Frozen V4/11 inference on the hash-bound v2.1 training roster only."""

import fcntl, json, os, sys, time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from multiview23.model23 import Model, prepare
from inputs import SelfPairReadout

R = Path.cwd()
F = R.parent
V = F / "task21_scale/v21"
P = F / "coordinate_v2_task17/revision-6ibr87eg"
K = F / "task25_knowledge/repo/reports"
BANKS = [
    (
        K / "multiview_v1/radius10/matrices",
        "618e417847a62dae409b03940f5129a0dd130fd288ef452cb9bed9a9381f04d0",
    ),
    (
        K / "multiview_v1/radius10/fine_scale/matrices",
        "ff534e197708f0ccd89f01a7be96de93f8837374436aa6335333d505404812ef",
    ),
    (
        R / "reports/multiscale_views_v2/matrices",
        "51bb27a9244332d6671a4a0a911586f061a577c7d50cacb10527f45292e5845a",
    ),
]


def sha(p):
    import hashlib

    with p.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def dump(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, indent=2, allow_nan=False))
    tmp.replace(p)


@torch.inference_mode()
def run(smoke):
    assert (
        not os.environ["CUDA_VISIBLE_DEVICES"]
        and os.getpriority(os.PRIO_PROCESS, 0) > 0
    )
    torch.set_num_threads(1)
    path = F / "task29_multiview_c5/checkpoints/confirm/V4_11/epoch_020.pt"
    assert (
        sha(path) == "77fe307fa7c43475ca662458e5d4bd0a6199689bc7d49b0d8390542fe09310ae"
    )
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    assert (c["seed"], c["variant"], ck["step"], c["width"]) == (11, "V4", 82260, 512)
    assert not c["shuffle_all"] and not c["shuffle_knowledge"]
    m = Model(c, "M1", c["scale_sizes"])
    if c.get("qk_norm"):
        from fcfoundation.stable_gps import configure_encoder

        configure_encoder(m.encoder, qk_norm=True)
    m.load_state_dict(ck["model"], strict=True)
    m.encoder.decoder = SelfPairReadout()
    m.eval()
    del ck
    assert (
        sha(V / "receipt.json")
        == "b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4"
    )
    receipt = read(V / "receipt.json")
    assert (
        receipt["zero_holdout_intersections"]
        and sha(V / "index.private.json") == receipt["files"]["index.private.json"]
    )
    rows = [r for r in read(V / "index.private.json") if r["split"] == "train"]
    assert len(rows) == len({(r["dataset"], r["id"]) for r in rows}) == 4113
    banks = []
    for root, h in BANKS:
        assert sha(root / "index.json") == h
        banks.append(read(root / "index.json"))
    cells = sorted(banks[0])
    assert len(cells) == 26
    dest = R / "private/means"
    dest.mkdir(exist_ok=True)
    checked = set()
    elapsed = {}
    sizes = {}
    for cell in cells:
        ds, atlas = cell.split("/")
        rr = [
            r
            for r in rows
            if r["dataset"] == ds
            and (
                atlas in r["atlases"]
                or (ds == "ADNI2" and atlas == "AAL116sphere" and "additional" in r)
            )
        ]
        matrices = []
        for sc, w in zip(c["scales"], c["scale_sizes"]):
            b = (
                0
                if sc in ["CAB12", "Yeo7_strict", "Yeo17_strict"]
                else 1
                if sc == "Schaefer100"
                else 2
            )
            rec = banks[b][cell]
            p = BANKS[b][0] / rec["file"]
            assert sha(p) == rec["sha256"]
            with np.load(p) as z:
                matrices.append(torch.from_numpy(z[sc].copy()))
            assert matrices[-1].shape[1] == w
        path = dest / (cell.replace("/", "__") + ".npz")
        start = 0
        if path.exists() and not smoke:
            with np.load(path) as z:
                start = int(z["count"])
                total = z["total"]
                coords = z["coords"]
        t = time.monotonic()
        for i in range(start, 1 if smoke else len(rr)):
            r = rr[i]
            added = atlas not in r["atlases"]
            cache = (V / r["additional"] if added else P / r["cache"]).resolve()
            assert cache.parent == (V / "add" if added else P / "people").resolve()
            if cache not in checked:
                assert sha(cache) == r["additional_sha256" if added else "sha256"]
                checked.add(cache)
            with np.load(cache) as z:
                fc = torch.from_numpy(z["fc" if added else "fc_" + atlas])
                xyz = torch.from_numpy(z["xyz" if added else "xyz_" + atlas])
                if not added:
                    assert z["valid_" + atlas].all()
            mask = torch.zeros_like(fc, dtype=torch.bool)
            graph = prepare(fc, mask, xyz, matrices, "M1")
            idx = torch.arange(len(fc)).expand(2, -1)
            y = m(graph, idx).reshape(len(fc), 512).numpy()
            assert np.isfinite(y).all() and np.isfinite(xyz.numpy()).all()
            if i == 0:
                total = np.zeros_like(y, dtype=float)
                coords = xyz.numpy().copy()
            np.testing.assert_allclose(coords, xyz.numpy(), atol=1e-6)
            total += y
            if not smoke and ((i + 1) % 25 == 0 or i + 1 == len(rr)):
                tmp = path.with_suffix(".partial.npz")
                np.savez(tmp, total=total, count=i + 1, coords=coords)
                tmp.replace(path)
                dump(
                    R / "b_extract_status.json",
                    dict(
                        current=cell,
                        cell_completed=i + 1,
                        cell_total=len(rr),
                        previous=sizes,
                        phase="running",
                    ),
                )
        elapsed[cell] = time.monotonic() - t
        sizes[cell] = len(rr)
    assert sum(sizes.values()) == 12789
    dump(
        R / ("b_smoke.json" if smoke else "b_extract_status.json"),
        dict(
            phase="complete",
            cells=sizes,
            seconds=elapsed,
            views=sum(sizes.values()),
            width=512,
        ),
    )


if __name__ == "__main__":
    run("--smoke" in sys.argv)
