"""Original Clean/full E20: full-width AAL116 Top-K heads on fixed development folds."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn

import dev20_h1 as h


MANIFEST = "39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66"
DEVELOPMENT = "4e7d293b74ef560607495973e5e2416a5368bd0621de6ece17936b6f41558e21"
ENCODER = "2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981"
BANKS = {
    "asd": "dd1d903ca01ea2a4856d2a3101c73d237c750ec6778f877dda0a208f52e16179",
    "adhd": "464258d1f9ed4021ccf7ce07e10b15dab074baf571e2c55942181507657e13cf",
    "ucla": "329100611d8d7c576c46f871f1c25f11e9933a62f56666809de7bb2cf690ad36",
}
BATCH, SEED, MAX_EPOCHS, PATIENCE = 32, 11, 200, 20
KS = (16, 32)
# AAL116 row labels in configs/coordinates/ABIDE_AAL116.tsv (fc_row order).
BILATERAL = """Precentral Frontal_Sup Frontal_Sup_Orb Frontal_Mid Frontal_Mid_Orb
Frontal_Inf_Oper Frontal_Inf_Tri Frontal_Inf_Orb Rolandic_Oper Supp_Motor_Area Olfactory
Frontal_Sup_Medial Frontal_Med_Orb Rectus Insula Cingulum_Ant Cingulum_Mid Cingulum_Post
Hippocampus ParaHippocampal Amygdala Calcarine Cuneus Lingual Occipital_Sup Occipital_Mid
Occipital_Inf Fusiform Postcentral Parietal_Sup Parietal_Inf SupraMarginal Angular Precuneus
Paracentral_Lobule Caudate Putamen Pallidum Thalamus Heschl Temporal_Sup Temporal_Pole_Sup
Temporal_Mid Temporal_Pole_Mid Temporal_Inf Cerebelum_Crus1 Cerebelum_Crus2 Cerebelum_3
Cerebelum_4_5 Cerebelum_6 Cerebelum_7b Cerebelum_8 Cerebelum_9 Cerebelum_10""".split()
LABELS = [name + side for name in BILATERAL for side in ("_L", "_R")] + [
    "Vermis_" + pair for pair in ("1_2", "3", "4_5", "6", "7", "8", "9", "10")
]


class Head(nn.Module):
    def __init__(self, aggregation, k):
        super().__init__()
        self.aggregation, self.k = aggregation, k
        self.scorer = nn.Sequential(nn.Linear(h.WIDTH, 32), nn.ReLU(), nn.Dropout(0.2),
                                    nn.Linear(32, 1))
        self.readout = nn.Linear(h.WIDTH * (k if aggregation == "flatten" else 1), 1)

    def forward(self, x, support):
        scores = self.scorer(x).squeeze(-1).masked_fill(~support, -torch.inf)
        # Stable ordering also fixes ties by AAL row. Missing slots are zero-padded.
        ids = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :self.k]
        valid = support.gather(1, ids)
        if self.aggregation == "flatten":
            ids = ids.masked_fill(~valid, h.NREG).sort(dim=1).values
            valid = ids < h.NREG
            ids = ids.clamp(max=h.NREG - 1)
        selected = scores.gather(1, ids).masked_fill(~valid, -torch.inf)
        weights = selected.softmax(1)
        values = x.gather(1, ids.unsqueeze(-1).expand(-1, -1, h.WIDTH))
        weighted = values * weights.unsqueeze(-1)
        readout = weighted.flatten(1) if self.aggregation == "flatten" else weighted.sum(1)
        return self.readout(readout).flatten(), ids, selected, weights


class Representation:
    def __init__(self, values, mask, owners, weights, atlas):
        self.values, self.mask, self.owners = values, mask, owners
        self.weights, self.atlas = weights, np.asarray(atlas)

    def prepare(self, train, evaluate):
        """Use only supported training coordinates to fit a regional mean and one scalar RMS."""
        fit = np.flatnonzero(np.isin(self.owners, train))
        idx = np.flatnonzero(np.isin(self.owners, np.r_[train, evaluate]))
        numerator = np.zeros((h.NREG, h.WIDTH), dtype=np.float64)
        count = np.zeros(h.NREG, dtype=np.float64)
        for j in range(0, len(fit), BATCH):
            batch = fit[j:j + BATCH]
            w = self.weights[batch]
            numerator += np.einsum("i,ijk->jk", w, self.values[batch], dtype=np.float64)
            count += w @ self.mask[batch]
        mean = (numerator / np.maximum(count, 1e-20)[:, None]).astype(np.float32)
        mask = self.mask[idx] & (count > 0)
        h.check(mask.any(axis=1).all(), "A person/view has no train-supported region")
        values = np.empty((len(idx), h.NREG, h.WIDTH), dtype=np.float32)
        total = 0.0
        in_fit = np.isin(self.owners[idx], train)
        for j in range(0, len(idx), BATCH):
            end = min(len(idx), j + BATCH)
            sel = idx[j:end]
            block = values[j:end]
            np.subtract(self.values[sel], mean, out=block)
            block *= mask[j:end, :, None]
            # Fit variance using training rows only, with equal total person weight.
            rows = in_fit[j:end]
            a = block[rows]
            total += self.weights[sel][rows] @ np.einsum("ijk,ijk->i", a, a, dtype=np.float64)
        rms = max(float(np.sqrt(total / (count.sum() * h.WIDTH))), 1e-6)
        values /= np.float32(rms)
        return (torch.from_numpy(values), torch.from_numpy(mask), self.owners[idx],
                torch.tensor(self.weights[idx], dtype=torch.float32), self.atlas[idx],
                dict(rms=rms, supported_regions=int((count > 0).sum()),
                     mean_sha256=h.digest(mean.tobytes())))


def load_bank(args):
    job = args.source
    h.check(h.digest((job / "manifest.json").read_bytes()) == MANIFEST, "Unexpected development manifest")
    manifest, rows = h.roster(job, args.task, False)
    h.check(manifest["development_sha256"] == DEVELOPMENT, "Unexpected development partition")
    receipt = h.read(job / "results" / args.task / "done.json")
    h.check(receipt["model"] == "V2-full-2L-E20/AAL116-filled/H1" and
            receipt["bank_sha256"] == BANKS[args.task], "Wrong frozen H1 source receipt")
    raw, owner, mask, bank_sha = h.source_bank(job, rows)
    h.check(bank_sha == BANKS[args.task], "Actual feature/coverage bank differs from original Clean E20")
    if args.mode == "smoke":
        _, small = h.roster(job, args.task, True)
        wanted = {row["key"] for row in small}
        keep = np.array([r["key"] in wanted for r in rows])
        view = keep[owner]
        raw, mask = raw[:, view, :], mask[view]
        owner = np.cumsum(keep)[owner[view]] - 1
        rows = small
    full = np.ascontiguousarray(raw.transpose(1, 0, 2))
    del raw
    ids, start, counts = np.unique(owner, return_index=True, return_counts=True)
    h.check(np.array_equal(ids, np.arange(len(rows))) and np.all(owner[1:] >= owner[:-1]), "Unsorted owners")
    weights = np.repeat(1.0 / counts, counts)
    views = [atlas for r in rows for atlas in r["atlases"]]
    coverage = np.add.reduceat(mask.astype(np.int32), start, axis=0)
    person = np.add.reduceat(full, start, axis=0)
    person /= np.maximum(coverage, 1)[:, :, None]
    banks = {"P": Representation(full, mask, owner, weights, views),
             "R": Representation(person, coverage > 0, ids, np.ones(len(ids)), ["R"] * len(ids))}
    return rows, banks


def save_tensor(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def link_last(folder, epoch):
    link = folder / "snapshot.tmp"
    link.unlink(missing_ok=True)
    os.link(folder / "last.pt", link)
    os.replace(link, folder / f"epoch-{epoch:03}.pt")
    link.unlink(missing_ok=True)


def publish_epoch(folder, state, final, smoke):
    epoch = len(state["history"])
    h.write(folder / "history.json", state["history"])
    if epoch == state["best_epoch"] or not (folder / "best.pt").exists():
        save_tensor(folder / "best.pt", dict(epoch=state["best_epoch"], model=state["best_model"],
                                           fingerprint=state["fingerprint"]))
    if epoch % 5 == 0 or final or smoke:
        link_last(folder, epoch)


def evaluate(model, arr, y, keys, people, device, explain=False):
    x, mask, owner, _, atlas, _ = arr
    idx = np.flatnonzero(np.isin(owner, people))
    prob, top = [], []
    model.eval()
    with torch.no_grad():
        for j in range(0, len(idx), BATCH):
            sl = idx[j:j + BATCH]
            logits, ids, selected, weights = model(x[sl].to(device), mask[sl].to(device))
            prob.extend(logits.sigmoid().cpu().tolist())
            if explain:
                ids, selected, weights = [v.cpu().numpy() for v in (ids, selected, weights)]
                for pos, regions, scores, ws in zip(sl, ids, selected, weights):
                    valid = np.isfinite(scores)
                    indices = regions[valid].tolist()
                    h.check(mask[pos, indices].all().item() and len(indices) == len(set(indices)),
                            "Invalid selected ROI")
                    top.append(dict(person=keys[owner[pos]], atlas=atlas[pos],
                                    roi_id_1based=[r + 1 for r in indices],
                                    score=scores[valid].tolist(), weight=ws[valid].tolist()))
    p = h.average_person(np.asarray(prob), owner[idx], people)
    return dict(metrics=h.metrics(y[people], p, 0.5), person=keys[people].tolist(),
                y=y[people].tolist(), probability=p.tolist()), top


def fit(args, folder, tag, arr, y, keys, train, evaluate_ids, k, epochs, inner, stop=None, head_factory=Head):
    result_file = folder / "result.private.json"
    binding = h.digest(h.serialize([args.fingerprint, tag, train.tolist(), evaluate_ids.tolist(), k, epochs]))
    if result_file.exists():
        result = h.read(result_file)
        h.check(result["fingerprint"] == binding, "Cached fit binding mismatch")
        return result
    folder.mkdir(parents=True, exist_ok=True)
    x, mask, owner, weights, _, norm = arr
    tr = np.flatnonzero(np.isin(owner, train))
    targets = torch.tensor(y[owner], dtype=torch.float32)
    torch.manual_seed(SEED)
    model = head_factory(args.aggregation, k).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    history, best_epoch, best_model, steps, resumed = [], 0, None, 0, 0
    last = folder / "last.pt"
    if last.exists():
        state = load_tensor(last)
        h.check(state["fingerprint"] == binding, "Checkpoint binding mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        history, best_epoch, best_model = state["history"], state["best_epoch"], state["best_model"]
        steps, resumed = state["steps"], len(history)
        publish_epoch(folder, state, False, args.mode == "smoke")
    grad_norm = None
    for epoch in range(len(history) + 1, epochs + 1):
        if inner and best_epoch and len(history) - best_epoch >= PATIENCE:
            break
        model.train()
        order = np.random.default_rng(SEED + epoch).permutation(tr)
        for j in range(0, len(order), BATCH):
            b = order[j:j + BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(x[b].to(args.device), mask[b].to(args.device))[0]
            losses = nn.functional.binary_cross_entropy_with_logits(logits, targets[b].to(args.device),
                                                                     reduction="none")
            loss = (losses * weights[b].to(args.device)).mean()
            h.check(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            if j == 0 and (args.mode != "train" or steps == 0):
                grad_norm = float(model.scorer[0].weight.grad.norm().item())
                h.check(np.isfinite(grad_norm) and grad_norm > 0, "Scoring path has no gradient")
            opt.step()
            steps += 1
            if args.mode == "measure":
                h.check(len(b) == BATCH and k == max(KS), "Measurement must use maximum batch and K")
                torch.cuda.synchronize()
                peak = dict(mode="measure", task=args.task, aggregation=args.aggregation, k=k,
                            batch_size=len(b), steps=steps, loss=loss.item(), scorer_grad_norm=grad_norm,
                            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                            allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                            allocator_cap_mib=args.cap_mib, device_name=torch.cuda.get_device_name(),
                            fingerprint=args.fingerprint)
                h.write(args.output / "peak.json", peak)
                return peak
        train_pred, _ = evaluate(model, arr, y, keys, train, args.device)
        row = dict(**tag, seed=SEED, k=k, epoch=epoch, step=steps, train=train_pred["metrics"])
        if grad_norm is not None:
            row["scorer_gradient_norm_first_batch"] = grad_norm
        if inner:
            val_pred, _ = evaluate(model, arr, y, keys, evaluate_ids, args.device)
            row["validation"] = val_pred["metrics"]
        improved = not inner or not best_epoch or row["validation"]["loss"] < history[best_epoch-1]["validation"]["loss"]
        history.append(row)
        if improved:
            best_epoch = epoch
            best_model = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        final = epoch == epochs or (inner and epoch - best_epoch >= PATIENCE)
        state = dict(fingerprint=binding, model=model.state_dict(), optimizer=opt.state_dict(), steps=steps,
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None,
                     history=history, best_epoch=best_epoch, best_model=best_model)
        save_tensor(last, state)
        publish_epoch(folder, state, final, args.mode == "smoke")
        h.write(args.output / "progress.json", dict(**tag, k=k, epoch=epoch, step=steps,
                                                    best_epoch=best_epoch, time=time.time()))
        if args.yield_file.exists():
            raise SystemExit(75)
        if stop == epoch:
            return None
        if final:
            break
    state = load_tensor(last)
    publish_epoch(folder, state, True, args.mode == "smoke")
    model.load_state_dict(state["best_model"])
    train_end, _ = evaluate(model, arr, y, keys, train, args.device)
    eval_end, top = evaluate(model, arr, y, keys, evaluate_ids, args.device, explain=not inner)
    result = dict(**tag, fingerprint=binding, norm=norm, k=k, seed=SEED, best_epoch=best_epoch,
                  last_epoch=len(history), resumed_epoch=resumed, steps=steps, train=train_end,
                  evaluated=eval_end, source="inner_validation" if inner else "outer_test",
                  criterion="minimum_inner_person_logloss" if inner else "fixed_training_side_median_epoch")
    if top:
        result["selected_roi_by_view"] = top
    h.write(result_file, result)
    return result


def summarize(args, fold_rows, keys, folds):
    for fusion in h.MODES:
        expected = set(keys)
        seen = set()
        for fold in range(5):
            record = h.read(args.output / f"fold{fold}" / fusion / "refit" / "result.private.json")
            p = record["evaluated"]["person"]
            h.check(p == keys[folds == fold].tolist() and not seen.intersection(p),
                    "Repeated or missing held-out prediction")
            seen.update(p)
        h.check(seen == expected, "Held-out predictions do not exactly cover roster")
    h.table(args.output / "fold_metrics.csv", fold_rows)
    aggregate = []
    for fusion in h.MODES:
        group = [row for row in fold_rows if row["fusion"] == fusion]
        row = dict(task=args.task, aggregation=args.aggregation, fusion=fusion, n=len(keys), folds=5, seed=SEED)
        for metric in ("AUC", "ACC_05", "BA_05", "SEN_05", "SPE_05", "loss",
                       "ACC_youden", "BA_youden", "SEN_youden", "SPE_youden"):
            values = [r[metric] for r in group]
            row[metric + "_mean"] = float(np.mean(values))
            row[metric + "_sd"] = float(np.std(values, ddof=1))
        aggregate.append(row)
    h.table(args.output / "aggregate.csv", aggregate)
    return dict(n=len(keys), folds=5, inner_folds=3, outer_fold_rows=len(fold_rows),
                aggregate_sha256=h.digest((args.output / "aggregate.csv").read_bytes()))


def run(args):
    rows, banks = load_bank(args)
    keys = np.array([r["key"] for r in rows])
    groups = np.array([r.get("group") or r["key"] for r in rows])
    y = np.array([r["y"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    h.write(args.output / "aal116_labels.json", dict(roi_id_base=1, labels=LABELS))
    metrics = []
    for fold in (range(5) if args.mode == "train" else (0,)):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        parts = h.inner_partition(train, y, groups)
        for fusion in h.MODES:
            tag = dict(task=args.task, aggregation=args.aggregation, fusion=fusion, fold=fold)
            root = args.output / f"fold{fold}" / fusion
            per_k = {k: [] for k in KS}
            for i, (a, b) in enumerate(parts if args.mode == "train" else parts[:1]):
                arr = banks[fusion].prepare(a, b)
                for k in (KS if args.mode == "train" else [max(KS)]):
                    inner_tag = dict(**tag, inner_fold=i)
                    folder = root / f"inner{i}-K{k}"
                    result = fit(args, folder, inner_tag, arr, y, keys, a, b, k,
                                 2 if args.mode == "smoke" else MAX_EPOCHS, True,
                                 stop=1 if args.smoke_stage == 1 else None)
                    if args.mode == "measure":
                        return dict(peak_sha256=h.digest((args.output / "peak.json").read_bytes()))
                    if args.mode == "smoke":
                        stage = args.smoke_stage
                        ck = load_tensor(folder / f"epoch-{stage:03}.pt")
                        last = load_tensor(folder / "last.pt")
                        best = load_tensor(folder / "best.pt")
                        hist = h.read(folder / "history.json")
                        h.check(ck["history"] == hist[:stage] and last["history"] == hist and
                                best["epoch"] == last["best_epoch"] and len(hist) >= stage and
                                ck["steps"] == hist[stage - 1]["step"] > 0 and
                                np.isfinite(hist[stage - 1]["validation"]["loss"]) and
                                hist[stage - 1]["scorer_gradient_norm_first_batch"] > 0,
                                "Failed readback of smoke epoch, best, optimizer, or validation")
                        h.check(set(ck["model"]) == set(best["model"]) and ck["optimizer"]["state"],
                                "Incomplete smoke checkpoint")
                        if stage == 2:
                            h.check(result["resumed_epoch"] >= 1 and hist[1]["step"] > hist[0]["step"],
                                    "Smoke failed to resume from first epoch")
                        continue
                    per_k[k].append(result)
                del arr
            if args.mode == "smoke":
                continue
            mean_loss = {k: np.mean([v["evaluated"]["metrics"]["loss"] for v in per_k[k]]) for k in KS}
            k = min(KS, key=mean_loss.get)
            epoch = int(np.median([v["best_epoch"] for v in per_k[k]]))
            oof = np.full(len(y), np.nan)
            for (_, b), result in zip(parts, per_k[k]):
                pred = result["evaluated"]
                h.check(pred["person"] == keys[b].tolist() and np.isnan(oof[b]).all(), "Invalid inner OOF order")
                oof[b] = pred["probability"]
            h.check(np.isfinite(oof[train]).all() and np.isnan(oof[test]).all(), "Invalid OOF coverage")
            cut = h.threshold(y[train], oof[train])
            h.write(root / "selection.private.json", dict(**tag, k=k, epoch=epoch, train_youden=cut,
                    mean_inner_validation_logloss={str(key): value for key, value in mean_loss.items()},
                    inner_best_epochs={str(key): [r["best_epoch"] for r in per_k[key]] for key in KS},
                    oof=dict(person=keys[train].tolist(), y=y[train].tolist(), probability=oof[train].tolist(),
                             metrics=h.metrics(y[train], oof[train], cut))))
            arr = banks[fusion].prepare(train, test)
            result = fit(args, root / "refit", dict(**tag, inner_fold=-1), arr, y, keys,
                         train, test, k, epoch, False)
            del arr
            pred = result["evaluated"]
            h.check(pred["person"] == keys[test].tolist() and pred["y"] == y[test].tolist(),
                    "Held-out roster mismatch")
            metrics.append(dict(**tag, seed=SEED, k=k, epochs=epoch, train_youden=cut,
                                **h.metrics(y[test], pred["probability"], cut)))
            h.write(root / "metrics.json", metrics[-1])
    if args.mode == "smoke":
        return dict(stage=args.smoke_stage, epochs=args.smoke_stage, fusions=list(h.MODES))
    return summarize(args, metrics, keys, folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=BANKS)
    parser.add_argument("--aggregation", required=True, choices=("pool", "flatten"))
    parser.add_argument("--mode", required=True, choices=("smoke", "measure", "train"))
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--cap-mib", type=int, help="CUDA allocator limit excluding driver context")
    parser.add_argument("--yield-file", type=Path, help="Exit 75 at a completed epoch while this file exists")
    parser.add_argument("--_smoke-stage", dest="smoke_stage", type=int, choices=(1, 2),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    h.check(len(LABELS) == h.NREG and len(set(LABELS)) == h.NREG, "Invalid AAL116 label order")
    h.check(args.smoke_stage is None or args.mode == "smoke", "Unexpected smoke stage")
    h.check(args.mode != "measure" or args.device == "cuda", "Peak measurement requires CUDA")
    h.check(args.mode != "smoke" or args.device == "cpu", "Epoch smoke check requires CPU")
    h.check(args.cap_mib is None or args.cap_mib > 0, "Invalid GPU allocator cap")
    args.output.mkdir(parents=True, exist_ok=True)
    args.yield_file = args.yield_file or args.output / "yield.flag"
    signature = dict(mode=args.mode, task=args.task, aggregation=args.aggregation, device=args.device,
                     model="V2-full-2L-E20/AAL116-filled/fullwidth-TopK", checkpoint_sha256=ENCODER,
                     manifest_sha256=MANIFEST, development_sha256=DEVELOPMENT, bank_sha256=BANKS[args.task],
                     entry_sha256=h.digest(Path(__file__).read_bytes()),
                     helper_sha256=h.digest(Path(h.__file__).read_bytes()), seed=SEED, inner_seed=h.INNER_SEED,
                     batch=BATCH, k_grid=list(KS), max_epochs=MAX_EPOCHS, patience=PATIENCE, fusion=list(h.MODES),
                     n_regions=h.NREG, region_width=h.WIDTH, score_width=32, dropout=.2, readout="linear",
                     normalization="training-supported person-weighted regional center then scalar per-coordinate RMS",
                     sklearn=h.sklearn.__version__, torch=str(torch.__version__), numpy=np.__version__)
    args.fingerprint = h.digest(h.serialize(signature))
    lockpath = args.output / ("smoke-driver.lock" if args.mode == "smoke" and not args.smoke_stage else "worker.lock")
    with ExitStack() as stack:
        lock = stack.enter_context(lockpath.open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "train":
            unit = f"fc-topk-{os.getuid()}-{MANIFEST[:12]}-{args.task}-{args.aggregation}.lock"
            unit_lock = stack.enter_context((Path(tempfile.gettempdir()) / unit).open("a"))
            fcntl.flock(unit_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = args.output / "protocol.json"
        if receipt.exists():
            h.check(h.read(receipt)["fingerprint"] == args.fingerprint, "Output bound to different unit or code")
        else:
            h.write(receipt, dict(**signature, fingerprint=args.fingerprint))
        done = args.output / "done.json"
        if done.exists():
            record = h.read(done)
            h.check(record["fingerprint"] == args.fingerprint, "Stale completion marker")
            if args.mode == "train":
                h.check(h.digest((args.output / "aggregate.csv").read_bytes()) == record["aggregate_sha256"],
                        "Aggregate digest mismatch")
            if args.mode == "measure":
                h.check(h.digest((args.output / "peak.json").read_bytes()) == record["peak_sha256"],
                        "Peak receipt digest mismatch")
            print(f"{args.task} {args.aggregation} {args.mode} already complete", flush=True)
            return
        if args.yield_file.exists():
            raise SystemExit(75)
        if args.mode == "smoke" and args.smoke_stage is None:
            for stage in (1, 2):
                child = subprocess.run([sys.executable, *sys.argv, "--_smoke-stage", str(stage)])
                if child.returncode:
                    raise SystemExit(child.returncode)
            first = h.read(args.output / "stage1.json")
            second = h.read(args.output / "stage2.json")
            h.check(first["stage"] == 1 and second["stage"] == 2 and first["pid"] != second["pid"],
                    "Smoke did not cross process boundary")
            result = dict(epochs=2, resumed=True, fusions=list(h.MODES), verified_checkpoints=True)
        else:
            torch.set_num_threads(1)
            if args.device == "cuda":
                h.check(torch.cuda.is_available(), "CUDA requested but unavailable")
                if args.cap_mib:
                    total = torch.cuda.get_device_properties(0).total_memory
                    torch.cuda.set_per_process_memory_fraction(min(1.0, args.cap_mib * 2**20 / total))
                torch.cuda.reset_peak_memory_stats()
            result = run(args)
            if args.smoke_stage:
                h.write(args.output / f"stage{args.smoke_stage}.json", dict(**result, pid=os.getpid()))
                return
        h.write(done, dict(mode=args.mode, task=args.task, aggregation=args.aggregation,
                           fingerprint=args.fingerprint, **result))
        print(f"{args.task} {args.aggregation} {args.mode} complete", flush=True)


if __name__ == "__main__":
    main()
