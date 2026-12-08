"""Frozen Clean E20: gated attention pooling over all supported regions, R fusion only."""
import argparse
import fcntl
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

import dev20_h1 as h
import fullwidth_topk as shared

HIDDEN = 32
COHORTS = {"ucla": 171, "adhd": 416, "asd": 757}
METRICS = ("AUC", "ACC_05", "SEN_05", "SPE_05", "loss")
SOURCE = Path("/root/autodl-tmp/fc/runs/task6-dev20-full")
JOB = Path("/root/autodl-tmp/fc/runs/task6-design-gated-head-1203")


class GatedAttention(nn.Module):
    def __init__(self, aggregation, regions):
        super().__init__()
        h.check(aggregation == "gated-attention" and regions == h.NREG, "Unexpected head dimensions")
        self.scorer = nn.Sequential(nn.Linear(h.WIDTH, HIDDEN), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(h.WIDTH, HIDDEN), nn.Sigmoid())
        self.attention = nn.Linear(HIDDEN, 1, bias=False)
        self.readout = nn.Linear(h.WIDTH, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x, support):
        logits = self.attention(self.scorer(x) * self.gate(x)).squeeze(-1)
        logits = logits.masked_fill(~support, -torch.inf)
        weights = logits.softmax(dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        ids = torch.arange(h.NREG, device=x.device).expand(x.shape[0], -1)
        return self.readout(pooled).flatten(), ids, logits, weights


def inspect_partitions(task, rows, mode):
    y = np.array([r["y"] for r in rows])
    keys = np.array([r["key"] for r in rows])
    groups = np.array([r.get("group") or r["key"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    h.check(len(rows) == (20 if mode == "smoke" else COHORTS[task]), "Unexpected number of people")
    portions = []
    for fold in range(5):
        tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        parts = h.inner_partition(tr, y, groups)
        baseline_parts = h.inner_partition(tr, y, keys)
        h.check(not set(groups[tr]) & set(groups[te]), "Outer group overlap")
        for (a, b), (ref_a, ref_b) in zip(parts, baseline_parts):
            h.check(np.array_equal(a, ref_a) and np.array_equal(b, ref_b), "Different LR inner partition")
            h.check(not set(groups[te]) & set(groups[np.r_[a, b]]), "Outer test leaked into inner split")
        if mode == "train":
            ref = h.read(SOURCE / "region-width-check" / task / f"fold{fold}.private.json")
            h.check(ref["fusion"] == "R" and ref["bank"] == shared.BANKS[task] and
                    ref["ids"] == keys[te].tolist() and ref["y"] == y[te].tolist(), "Nonmatching full-width LR")
        portions.append((tr, te, parts))
    return y, keys, portions


def check_preprocessing(bank, a, b):
    arr = bank.prepare(a, b)
    j = b[0]
    before = bank.values[j].copy()
    try:
        bank.values[j, bank.mask[j]] += np.float32(9.0)
        altered = bank.prepare(a, b)
    finally:
        bank.values[j] = before
    fit_rows = np.isin(arr[2], a)
    h.check(arr[-1] == altered[-1] and torch.equal(arr[0][fit_rows], altered[0][fit_rows]),
            "Validation values affected the train-side transform")
    # Directly test exclusion, normalization, permutation equivariance, and the gate's gradient.
    x = arr[0][:2].clone()
    mask = arr[1][:2].clone()
    mask[:, 0] = False
    torch.manual_seed(shared.SEED)
    m = GatedAttention("gated-attention", h.NREG)
    logits, _, _, w = m(x, mask)
    h.check((w[~mask] == 0).all() and (w[mask] > 0).all(), "Unsupported region received attention")
    torch.testing.assert_close(w.sum(1), torch.ones(len(x)))
    changed = x.clone()
    changed[~mask] = 42
    torch.testing.assert_close(m(changed, mask)[0], logits)
    reverse = torch.arange(h.NREG-1, -1, -1)
    swapped = m(x[:, reverse], mask[:, reverse])
    torch.testing.assert_close(swapped[0], logits)
    torch.testing.assert_close(swapped[3], w[:, reverse])
    logits.sum().backward()
    for layer in (m.scorer[0], m.gate[0], m.attention, m.readout):
        h.check(torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0, "Disconnected parameter")
    return arr


def fit(args, folder, fold, inner_fold, arr, y, keys, a, b, epochs, stop=None):
    tag = dict(task=args.task, aggregation=args.aggregation, fusion="R", fold=fold, inner_fold=inner_fold)
    return shared.fit(args, folder, tag, arr, y, keys, a, b, h.NREG, epochs, inner_fold >= 0,
                      stop=stop, head_factory=GatedAttention)


def comparison(task, folds):
    aggregate = {"task": task, "n": COHORTS[task], "folds": 5, "fusion": "R"}
    for metric in METRICS:
        vals = np.array([[r["gated"][metric], r["fullwidth_lr"][metric]] for r in folds])
        for name, v in (("gated", vals[:,0]), ("fullwidth_lr", vals[:,1]), ("paired_difference", vals[:,0]-vals[:,1])):
            aggregate.setdefault(name, {})[metric] = dict(mean=float(v.mean()), fold_sd=float(v.std(ddof=1)))
    return aggregate


def run(args):
    binding = h.read(SOURCE / "feature-status" / (args.task + "-binding.json"))
    h.check(binding["checkpoint_sha256"] == shared.ENCODER, "Wrong upstream E20")
    reference = h.read(SOURCE / "region-width-check" / args.task / "done.json")
    h.check(reference["bank_sha256"] == shared.BANKS[args.task] and reference["dim"] == h.WIDTH
            and reference["n"] == COHORTS[args.task] and reference["manifest"] == shared.DEVELOPMENT,
            "Missing full-width linear reference")
    rows, banks = shared.load_bank(args)
    bank = banks.pop("R")
    del banks
    y, keys, portions = inspect_partitions(args.task, rows, args.mode)
    if args.mode == "smoke":
        a, b = portions[0][2][0]
        arr = check_preprocessing(bank, a, b)
        root = args.output / "fold0/inner0"
        stage = args.smoke_stage
        result = fit(args, root, 0, 0, arr, y, keys, a, b, 2, stop=1 if stage == 1 else None)
        ck = shared.load_tensor(root / f"epoch-{stage:03}.pt")
        last = shared.load_tensor(root / "last.pt")
        best = shared.load_tensor(root / "best.pt")
        h.check(ck["history"] == last["history"] == h.read(root/"history.json") and
                best["epoch"] == last["best_epoch"] and ck["steps"] == ck["history"][-1]["step"] > 0 and
                ck["optimizer"]["state"] and len(ck["history"]) == stage and
                all(np.isfinite(r["validation"]["loss"]) for r in ck["history"]), "Incomplete smoke checkpoint")
        if stage == 2:
            h.check(result["resumed_epoch"] == 1 and ck["steps"] > ck["history"][0]["step"], "Resume failed")
        return dict(stage=stage, mode="smoke", seed=shared.SEED, n_people=len(rows), outer_splits_checked=len(portions),
                    best_epoch=best["epoch"], step=ck["steps"], fingerprint=args.fingerprint,
                    cache_sha256=shared.BANKS[args.task], norm_test=True, mask_test=True, gate_gradient_test=True)
    smoke = h.read(JOB/"smoke"/args.task/"stage2.json")
    h.check(smoke["fingerprint"] == args.fingerprint and smoke["stage"] == 2, "No matching CPU smoke")
    h.write(args.output/"aal116_labels.json", dict(roi_id_base=1, labels=shared.LABELS))
    comparisons = []
    for fold,(tr, te, parts) in enumerate(portions):
        root = args.output / f"fold{fold}"
        oof = np.full(len(rows), np.nan)
        best_epochs = []
        for i,(a,b) in enumerate(parts):
            arr = bank.prepare(a, b)
            result = fit(args, root/f"inner{i}", fold, i, arr, y, keys, a, b, shared.MAX_EPOCHS)
            del arr
            pred = result["evaluated"]
            h.check(pred["person"] == keys[b].tolist() and np.isnan(oof[b]).all(), "Nonmatching inner predictions")
            oof[b] = pred["probability"]
            best_epochs.append(result["best_epoch"])
        h.check(np.isfinite(oof[tr]).all() and np.isnan(oof[te]).all(), "Wrong OOF coverage")
        epoch = int(np.median(best_epochs))
        cut = h.threshold(y[tr], oof[tr])
        h.write(root/"selection.private.json", dict(best_inner_epochs=best_epochs, refit_epochs=epoch,
                youden=cut, person=keys[tr].tolist(), y=y[tr].tolist(), probability=oof[tr].tolist()))
        arr = bank.prepare(tr, te)
        result = fit(args, root/"refit", fold, -1, arr, y, keys, tr, te, epoch)
        del arr
        new = result["evaluated"]
        base = h.read(SOURCE/"region-width-check"/args.task/f"fold{fold}.private.json")
        h.check(new["person"] == base["ids"] == keys[te].tolist() and new["y"] == base["y"] == y[te].tolist(),
                "Mismatched outer predictions")
        explanations = result["selected_roi_by_view"]
        h.check([r["person"] for r in explanations] == keys[te].tolist(), "Missing per-person attention")
        for j, r in enumerate(explanations):
            support = bank.mask[te[j]] & bank.mask[tr].any(axis=0)
            h.check(r["roi_id_1based"] == (np.flatnonzero(support)+1).tolist() and
                    np.allclose(sum(r["weight"]), 1, atol=1e-6), "Invalid outer attention weights")
        pred_lr = h.metrics(y[te], np.asarray(base["prob"]), base["cut"])
        for metric in METRICS:
            h.check(abs(pred_lr[metric]-base["summary"][metric])<1e-12, "Historical fold metric mismatch")
        comparisons.append(dict(fold=fold, n=len(te), gated=h.metrics(y[te], np.asarray(new["probability"]), cut),
                                fullwidth_lr=pred_lr))
        h.write(root/"verified-comparison.json", comparisons[-1])
    out = comparison(args.task, comparisons)
    h.write(args.output/"aggregate.json",out)
    return dict(n=len(rows), folds=len(comparisons), fingerprint=args.fingerprint,
                aggregate_sha256=h.digest((args.output/"aggregate.json").read_bytes()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=COHORTS)
    ap.add_argument("phase", choices=("smoke1", "smoke2", "train"))
    args = ap.parse_args()
    os.umask(0o077)
    args.mode = "train" if args.phase == "train" else "smoke"
    args.smoke_stage = int(args.phase[-1]) if args.mode == "smoke" else None
    args.device, args.aggregation, args.source = "cpu", "gated-attention", SOURCE
    args.output = JOB / args.mode / args.task
    args.output.mkdir(parents=True, exist_ok=True)
    args.yield_file = JOB / "hold-after-epoch.flag"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "Expected CPU-only lane")
    protocol = JOB / "code/protocol.md"
    signature = dict(task=args.task, model="original-full-E20/R/gated-attention", hidden=HIDDEN, seed=shared.SEED,
                     encoder=shared.ENCODER, bank=shared.BANKS[args.task], manifest=shared.MANIFEST,
                     development=shared.DEVELOPMENT, batch=shared.BATCH, max_epochs=shared.MAX_EPOCHS,
                     patience=shared.PATIENCE, inner_seed=h.INNER_SEED, torch=str(torch.__version__),
                     numpy=np.__version__, sklearn=h.sklearn.__version__, source={
                         Path(p).name:h.digest(Path(p).read_bytes()) for p in (__file__, shared.__file__, h.__file__, protocol)})
    args.fingerprint = h.digest(h.serialize(signature))
    with (args.output/"worker.lock").open("a") as lock, threadpool_limits(limits=2):
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        bound = args.output/"protocol.json"
        if bound.exists():
            h.check(h.read(bound) == signature, "Task binding changed")
        else:
            h.write(bound, signature)
        done = args.output/("done.json" if args.mode == "train" else f"stage{args.smoke_stage}.json")
        if done.exists():
            receipt = h.read(done)
            h.check(receipt["fingerprint"] == args.fingerprint, "Unexpected saved result")
            if args.mode == "train":
                h.check(receipt["aggregate_sha256"] == h.digest((args.output/"aggregate.json").read_bytes()),
                        "Changed aggregate")
            return
        h.write(done, run(args))


if __name__ == "__main__":
    main()
