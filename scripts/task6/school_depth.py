"""Primary-atlas supervised GraphGPS, comparing registered depths on development folds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch_geometric.data import Batch
from gps_capacity_run import make_model, prepare_graph

BASE = Path(os.environ["FC_DATA_ROOT"])
ROOT = BASE / "task6/supervised-depth"
MANIFEST = "39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66"
INDEX = "eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6"
TASKS = ("ucla", "adhd", "asd")
SEED = 11


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value, binary=False):
    temp = path.with_suffix(".new")
    if binary:
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, allow_nan=False) + "\n")
    temp.replace(path)


def data(task, small=False):
    source = ROOT / "manifest.json"
    index = BASE / "task21_scale/v21/index.private.json"
    assert digest(source) == MANIFEST and digest(index) == INDEX
    rows = json.loads(source.read_text())["tasks"][task]
    if small:
        rows = [next(r for r in rows if r["fold"] == f and r["y"] == y)
                for f in range(5) for y in (0, 1)]
    selected = {r["key"] for r in rows}
    lookup = {r["dataset"] + "/" + r["id"]: r for r in json.loads(index.read_text())
              if r["dataset"] + "/" + r["id"] in selected}
    atlas = "AAL116" if task == "asd" else "Power264"
    graphs = []
    for row in rows:
        item = lookup[row["key"]]
        path = BASE / "coordinate_v2_task17/revision-6ibr87eg" / item["cache"]
        assert digest(path) == item["sha256"] and atlas in row["atlases"]
        with np.load(path, allow_pickle=False) as z:
            assert z["valid_" + atlas].all()
            fc, xyz = (torch.from_numpy(z[p + atlas]).float() for p in ("fc_", "xyz_"))
            assert torch.isfinite(fc).all() and torch.isfinite(xyz).all()
            graph = prepare_graph(fc, torch.zeros_like(fc, dtype=torch.bool), {"true": xyz}, "A2")
            graphs.append(Batch.from_data_list([graph]))
    return rows, graphs


class Classifier(nn.Module):
    def __init__(self, depth, n):
        super().__init__()
        self.enc = make_model(dict(width=512, layers=depth, heads=8, seed=SEED), "A2")
        self.enc.decoder = nn.Identity()
        self.head = nn.Linear(n * 512, 2)

    def forward(self, graph):
        return self.head(self.enc.encode(graph).reshape(1, -1))


def link(src, dest):
    temp = dest.with_suffix(".link")
    temp.unlink(missing_ok=True)
    os.link(src, temp)
    temp.replace(dest)


def run(args):
    smoke = args.mode == "smoke"
    device = "cpu" if smoke else "cuda"
    if not smoke:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., (args.cap - 1024) * 2**20 / total))
    torch.set_num_threads(1)
    root = ROOT / f"{args.depth}L" / args.mode
    if args.task:
        root = root / ("only-" + args.task)
    root.mkdir(exist_ok=True, parents=True)
    for task in ((args.task,) if args.task else (("ucla",) if args.mode != "train" else TASKS)):
        rows, graphs = data(task, args.mode != "train")
        y = np.array([r["y"] for r in rows])
        folds = np.array([r["fold"] for r in rows])
        for fold in (range(5) if args.mode == "train" else (0,)):
            outer = np.flatnonzero(folds != fold)
            test = np.flatnonzero(folds == fold)
            parts = list(StratifiedKFold(3, shuffle=True, random_state=25).split(outer, y[outer]))
            bests = []
            for k in range(4 if args.mode == "train" else 1):
                refit = k == 3
                train, valid = (outer, test) if refit else tuple(outer[p] for p in parts[k])
                end = int(np.median(bests)) if refit else (args.through if smoke else 6)
                folder = root / task / f"fold{fold}" / ("refit" if refit else f"inner{k}")
                folder.mkdir(parents=True, exist_ok=True)
                model = Classifier(args.depth, graphs[0].num_nodes).to(device)
                opt = torch.optim.AdamW([dict(params=model.enc.parameters(), lr=.00003),
                                         dict(params=model.head.parameters(), lr=.0003)], weight_decay=.01)
                last = folder / "last.pt"
                history = []
                if last.exists():
                    ck = torch.load(last, map_location="cpu", weights_only=False)
                    assert ck["manifest"] == MANIFEST and ck["depth"] == args.depth
                    model.load_state_dict(ck["model"])
                    opt.load_state_dict(ck["opt"])
                    history = ck["history"]
                    torch.set_rng_state(ck["rng"])
                    if device == "cuda":
                        torch.cuda.set_rng_state(ck["cuda_rng"])
                    del ck

                @torch.no_grad()
                def evaluate(indices):
                    model.eval()
                    logits = torch.cat([model(graphs[i].clone().to(device)) for i in indices])
                    target = torch.as_tensor(y[indices], device=device)
                    prob = logits.softmax(1)[:, 1].cpu().numpy()
                    return dict(n=len(indices), loss=nn.functional.cross_entropy(logits, target).item(),
                                auc=float(roc_auc_score(y[indices], prob))), prob

                for epoch in range(len(history) + 1, end + 1):
                    started = time.monotonic()
                    save(root / "progress.json", dict(task=task, fold=fold, inner=k, epoch=epoch, start=time.time()))
                    model.train()
                    order = np.random.default_rng(SEED + fold * 100 + epoch).permutation(train)
                    for offset in range(0, len(order), 4):
                        group = order[offset:offset+4]
                        opt.zero_grad(set_to_none=True)
                        for i in group:
                            logits = model(graphs[i].clone().to(device))
                            loss = nn.functional.cross_entropy(logits, torch.tensor([y[i]], device=device))
                            (loss / len(group)).backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        opt.step()
                        if args.mode == "measure":
                            torch.cuda.synchronize()
                            save(root / "peak.json", {"reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                                                      "nodes": graphs[0].num_nodes})
                            return
                    train_metrics, _ = evaluate(train)
                    scored = evaluate(valid)[0] if not refit else None
                    history.append(dict(epoch=epoch, train=train_metrics, validation=scored,
                                        seconds=time.monotonic()-started, updates=(len(order)+3)//4))
                    save(last, dict(depth=args.depth, manifest=MANIFEST, model=model.state_dict(),
                                    opt=opt.state_dict(), history=history, rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None), True)
                    if refit or scored["loss"] == min(h["validation"]["loss"] for h in history):
                        link(last, folder / "best.pt")
                    if epoch%5 == 0 or epoch == end:
                        link(last, folder / f"epoch_{epoch:03d}.pt")
                    save(folder / "history.json", history)
                    if (ROOT / f"{args.depth}L" / "yield.flag").exists():
                        return 75
                if not refit:
                    bests.append(min(history, key=lambda h: h["validation"]["loss"])["epoch"])
                else:
                    scores, probabilities = evaluate(test)
                    save(folder / "outer.private.json", dict(fold=fold, epochs=end, metrics=scores,
                         people=[rows[i]["key"] for i in test], y=y[test].tolist(), probability=probabilities.tolist()))
    save(root / "done.json", dict(depth=args.depth, mode=args.mode, through=args.through, manifest=MANIFEST))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke","measure","train"])
    parser.add_argument("depth", type=int, choices=[1,2])
    parser.add_argument("--through", type=int, default=2)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--cap", type=int, default=0)
    sys.exit(run(parser.parse_args()))
