"""New-run infrastructure for signed v2.1 A2 models. Historical workers stay frozen."""

import argparse
import fcntl
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import worker
from probe import fixed_panel, score_panel
from updates import learning_rate, update

from configs import config
from fcfoundation.stable_gps import configure_encoder

RECEIPT = "b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4"


def signed_rows():
    directory = worker.DATA
    receipt = worker.read(directory / "receipt.json")
    files = {directory / name: digest for name, digest in receipt["files"].items()}
    for name, key in [
        ("validation_masks.bin", "parent_mask_file"),
        ("validation_masks_index.json", "parent_mask_index"),
        ("v2_baselines.private.json", "parent_validation_denominators"),
    ]:
        files[Path("private") / name] = receipt[key]
    if worker.sha(directory / "receipt.json") != RECEIPT or any(
        worker.sha(p) != h for p, h in files.items()
    ):
        raise ValueError("v2.1 release signature mismatch")
    parent = worker.ensure()
    rows = worker.read(directory / "index.private.json")
    if len(rows) != len(parent) or any(
        any(r[k] != v for k, v in old.items()) for old, r in zip(parent, rows)
    ):
        raise ValueError("parent split mismatch")
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "validation"]


def dev_inputs():
    cache = worker.dev_data()
    for key, tag in [("validation", "validation_data_sha256"), ("second", "validation_rest2_sha256")]:
        if worker.data_digest(cache[key]) != worker.CONTEXT[tag]:
            raise ValueError("development data binding mismatch")
    return cache, worker.coordinates(worker.T10)


def batches(rows, epoch, batch_size, seen, *, limit=None):
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(11 + epoch)).tolist()[:limit]
    for i in range(0, len(order), batch_size):
        group = [rows[j] for j in order[i : i + batch_size]]
        yield [(r, list(worker.views(r, worker.DATA, seen))) for r in group]


def make(args, device):
    cfg = config(args.arm)
    cfg["seed"] = args.seed
    model = configure_encoder(worker.make_model(cfg, "A2"), qk_norm=args.qk_norm, pre_ln=args.pre_ln).to(
        device
    )
    return model, torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01), cfg["lr"]


def train_step(model, opt, group, epoch, step, peak, total, args):
    if args.batch_people == 1 and not args.cosine:
        person, items = group[0]
        return worker.update(model, opt, person, items, epoch, step, peak)
    warmup = max(2, math.ceil(1668 / args.batch_people))
    lr = learning_rate(step, peak, warmup, total, args.cosine)
    return update(model, opt, group, epoch, lr, args.pack_nodes, single_person_path=args.batch_people == 1)


def log(stream, **fields):
    stream.write(json.dumps(fields, allow_nan=False) + "\n")
    stream.flush()


def train(args, dest):
    tr, val = signed_rows()
    cache, tables = dev_inputs()
    panel = fixed_panel(cache, tables, args.probe_people) if args.probe_every else None
    worker.configure_gpu()
    torch.cuda.set_per_process_memory_fraction(0.98)  # Same allocator limit as the scale worker.
    model, opt, peak = make(args, "cuda")
    per_epoch = math.ceil(len(tr) / args.batch_people)
    total = per_epoch * args.epochs
    warmup = max(2, math.ceil(1668 / args.batch_people))
    learning_rate(1, peak, warmup, total, args.cosine)
    settings = {k: v for k, v in vars(args).items() if k != "output"}
    last = dest / "last.pt"
    history, best, previous_e = [], None, None
    if last.exists():
        ck = torch.load(last, weights_only=False, map_location="cpu")
        if ck["config"] != settings or ck["receipt"] != RECEIPT:
            raise ValueError("checkpoint settings or signed data differ")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        history, best, previous_e = ck["history"], ck["best"], ck["previous_e"]
        del ck
    seen = set()
    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        start = time.monotonic()
        with (dest / f"steps_{epoch:03}.jsonl").open("w") as stream:
            for i, group in enumerate(batches(tr, epoch, args.batch_people, seen), 1):
                t = (epoch - 1) * per_epoch + i
                record = train_step(model, opt, group, epoch, t, peak, total, args)
                if i % 50 == 0 or i == per_epoch or record["event"]:
                    log(stream, kind="train", epoch=epoch, step=t, batch_people=len(group), **record)
                if panel and t % args.probe_every == 0:
                    result = score_panel(model, panel)
                    e = result["REST2_E"]
                    drop = previous_e - e if previous_e is not None and e is not None else None
                    log(
                        stream,
                        kind="dev_probe",
                        epoch=epoch,
                        step=t,
                        people_seen=(epoch - 1) * len(tr) + min(i * args.batch_people, len(tr)),
                        drop_pp=drop,
                        alert=e is None or (drop is not None and drop > 5),
                        **result,
                    )
                    previous_e = e
        train_seconds = time.monotonic() - start
        dev = worker.evaluate(model, cache, tables, epoch, dest)
        permanent = epoch % 5 == 0 or epoch == args.epochs
        validation = worker.internal(model, val, seen) if permanent else None
        improved = permanent and (best is None or validation["all"]["MSE"] < best)
        if improved:
            best = validation["all"]["MSE"]
        history.append(
            {
                "epoch": epoch,
                "updates": t,
                "hcp": dev,
                "v21": validation,
                "train_and_probe_seconds": train_seconds,
                "epoch_seconds": time.monotonic() - start,
            }
        )
        state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": settings,
            "receipt": RECEIPT,
            "history": history,
            "step": t,
            "best": best,
            "previous_e": previous_e,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
        }
        if permanent:
            worker.atomic_checkpoint(dest / f"epoch_{epoch:03}.pt", state)
        if improved:
            worker.atomic_checkpoint(dest / "best.pt", state)
        worker.atomic_checkpoint(last, state)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def options(parser):
    parser.add_argument("--arm", choices=worker.GRID, default="C0")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--batch-people", type=positive, default=1)
    parser.add_argument("--pack-nodes", type=positive, default=600)
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--pre-ln", action="store_true")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--epochs", type=positive, default=10)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--probe-every", type=int, default=0)
    parser.add_argument("--probe-people", type=positive, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.probe_every < 0 or args.probe_people > 72:
        parser.error("invalid development probe interval or panel size")
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "infra27.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, args.output)
