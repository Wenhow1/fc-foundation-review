"""Replay only batch composition and frozen attention for seven historical deviations."""

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

D = Path(__file__).resolve().parent
T = D.parent / "task7-stable"
sys.path.insert(0, str(T))
from formal_bn import FormalBN
from repair_probe import FixedTrainingProbe
from v2_model import V2
import v2_train

ROOT = D / "task14-d"
CASES = {
    "C2-s13": (4, 13, "noSim", None),
    "C3ns-s12": (6, 12, "noSim", None),
    "K1-s12": (2, 12, "prototype", None),
    "P0-C-s12": (5, 12, "SimSiam", 1000),
    "J5-eq": (10, 11, "noSim", None),
    "C4": (4, 11, "SimSiam", 900),
    "center-B": (8, 11, "SimSiam", None),
}


def read(p):
    return json.loads(p.read_bytes())


def put(p, value):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(p)


def data_for(tag):
    data = v2_train.Clean()
    data.seed = CASES[tag][1]
    data.use_double_holdout("Clean+ABCD" if tag == "J5-eq" else "Clean", design=True)
    assert len(data.train) == (12809 if tag == "J5-eq" else 3717)
    return data


def lr_at(step):
    factor = step / 233 if step <= 233 else .5 * (1 + math.cos(math.pi * (step - 233) / (19 * 233)))
    return .0016 * factor


def compositions(tag, steps, data):
    blocks = None
    if tag == "J5-eq":
        from budget_schedule import roster_blocks
        blocks = roster_blocks(data.train, 3717, 20)
    out = []
    for step in steps:
        e, b = divmod(step - 1, 233)
        offset = b * 16
        if blocks:
            people = blocks[e][offset : offset + 16]
        else:
            order = np.random.RandomState(data.seed + e + 1).permutation(len(data.train))
            people = [data.train[i] for i in order[offset : offset + 16]]
        datasets, atlases, crosses = Counter(), Counter(), Counter()
        for person in people:
            dataset = person.split("/", 1)[0]
            datasets[dataset] += 1
            views = [v[0] for v in data.views(person)]
            if tag == "P0-C-s12":
                views = [v for v in views if v not in ("CC200", "CC200sphere")]
            rng = np.random.RandomState(v2_train.seed(data.seed, person, e + 1, "pair"))
            order = rng.permutation(len(views))
            picked = [views[order[0]], views[order[min(1, len(order) - 1)]]]
            atlases.update(picked)
            crosses.update(dataset + "/" + v for v in picked)
        out.append(dict(step=step, epoch=e + 1, people=len(people), datasets=dict(datasets),
                        atlas_views=dict(atlases), dataset_atlas_views=dict(crosses)))
    return out


def model_for(tag):
    if tag == "center-B":
        path = D / "entry.py"
        original = sys.argv
        sys.argv = [str(path), tag, "smoke"]
        try:
            settings = dict(__file__=str(path), __name__="__check__")
            exec(compile(path.read_text().split("src=(T/")[0], str(path), "exec"), settings)
        finally:
            sys.argv = original
        return settings["Candidate"](), settings["build"]
    if tag == "K1-s12":
        sys.path.insert(0, str(D.parent / "task7-k"))
        from proto import K1
        return K1(), None
    if CASES[tag][2] == "noSim":
        m = V2("noSim")
        if tag == "C3ns-s12":
            m.layers, m.norms = m.layers[:1], m.norms[:1]
        return m, None
    return FormalBN("full-4L" if tag == "C4" else "full", "region"), None


def snapshots(tag, p, data):
    epoch, _, _, stop = CASES[tag]
    paths = list(p.glob("epoch_*.pt")) + [p / n for n in ("last.pt", "best.pt", "unstable.pt")]
    choices = {}
    for path in paths:
        if path.is_file():
            ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            choices[ck["step"]] = path
    event = stop or epoch * 233
    before = [s for s in choices if s <= (epoch - 1) * 233]
    after = [s for s in choices if s >= event]
    net, builder = model_for(tag)
    saved = v2_train.inputs
    if builder:
        v2_train.inputs = builder
    try:
        probe = FixedTrainingProbe(data)
    finally:
        v2_train.inputs = saved
    result = {}
    for role, step in (("pre", max(before, default=None)), ("post", min(after, default=None))):
        if step is None:
            continue
        ck = torch.load(choices[step], map_location="cpu", mmap=True, weights_only=False)
        net.load_state_dict(ck["model"])
        net.eval()
        values, hooks = [], []

        def want(layer, args, kw):
            return args, dict(kw, need_weights=True, average_attn_weights=False)

        def entropy(layer, args, outputs):
            w = outputs[1].double()
            values.append(float((-(w * w.clamp_min(1e-300).log()).sum(dim=-1) / math.log(w.shape[-1])).mean()))

        for layer in net.modules():
            if isinstance(layer, torch.nn.MultiheadAttention):
                hooks.append(layer.register_forward_pre_hook(want, with_kwargs=True))
                hooks.append(layer.register_forward_hook(entropy))
        try:
            with torch.inference_mode():
                net.encode([probe.view])
            assert len(values) >= 1
            result[role] = dict(step=step, epoch=ck["epoch"], checkpoint=choices[step].name,
                                layer_entropy=values, mean_entropy=float(np.mean(values)))
        finally:
            for hook in hooks:
                hook.remove()
    return result


def main():
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    if "--school" in sys.argv:
        paths = {
            "K1-s12": D.parent / "task7-k/K1-s12/train",
            "C4": T / "train/design-region-v1/design-clean/stable/seed-11/tanh/full-4L-b16-w0.1",
        }
        outcome = {}
        for tag, path in paths.items():
            try:
                outcome[tag] = snapshots(tag, path, data_for(tag))
            except Exception as err:
                outcome[tag] = {"error": str(err)}
        put(ROOT / "school-entropy.json", outcome)
        return
    records = {}
    school_logs = read(ROOT / "school-receipts.json")
    for tag, (epoch, seed, contrast, stop) in CASES.items():
        directory = D / "jobs" / tag / "train"
        if tag in school_logs:
            saved = school_logs[tag]
            metrics = saved["metrics.json"]
            probes = saved["probes"]
        else:
            metrics = read(directory / "metrics.json")
            probes = [read(p) for p in sorted(directory.glob("probe-*.json"))]
        in_epoch = [p for p in probes if (epoch - 1) * 233 < p["step"] <= (stop or epoch * 233)]
        selected = (next(p for p in in_epoch if p["step"] == stop) if stop
                    else max(in_epoch, key=lambda p: p["preclip_grad_norm"] or 0))
        step = selected["step"]
        data = data_for(tag)
        configs = dict(epoch=epoch, seed=seed, contrast=contrast, stopped=bool(stop),
                       probe_step=step, selection="stop step" if stop else "largest logged gradient in onset epoch",
                       lr=lr_at(step), lr_phase="warmup" if step <= 233 else "cosine",
                       preclip_grad_norm=selected["preclip_grad_norm"], prediction_sd=selected["prediction_sd"],
                       val_mse_pre=metrics[epoch - 2]["val_recon"],
                       val_mse_event=None if stop else metrics[epoch - 1]["val_recon"],
                       logits_entropy_logged=False,
                       batches=compositions(tag, range(step-2, min(step+2, stop or step+2)+1), data))
        if tag not in school_logs:
            try:
                configs["checkpoint_entropy"] = snapshots(tag, directory, data)
            except Exception as err:
                configs["checkpoint_entropy"] = {"error": str(err)}
        records[tag] = configs
        put(ROOT / "deviations.json", records)


if __name__ == "__main__":
    main()
