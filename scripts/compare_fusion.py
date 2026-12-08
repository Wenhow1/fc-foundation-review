"""Train atlas weights and compare frozen REST1/REST2 embeddings with exact subset ablations."""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import torch
from fcfoundation.fusion import AtlasFusion, all_embeddings, bidirectional_scores, losses, metrics, subsets
from fcfoundation.training import atomic_checkpoint, atomic_json, digest, seed_all


def summarize(scores, masks, nodes, temperature):
    measures = metrics(scores, temperature)
    per_subset = [{"nodes": [nodes[i] for i in subset], **{k: v[j].item() for k,v in measures.items()}}
                  for j,subset in enumerate(masks)]
    by_size = {}
    for size in range(1, len(nodes)+1):
        which = [j for j, subset in enumerate(masks) if len(subset) == size]
        by_size[str(size)] = {k: v[which].mean().item() for k,v in measures.items()}
    return {"by_size": by_size, "subsets": per_subset}


def mixed_missing(embeddings, masks, temperature):
    people = embeddings.shape[2]
    generator = torch.Generator().manual_seed(20261111)
    by_size = [[i for i,m in enumerate(masks) if len(m) == k] for k in range(1,5)]
    trials = []
    for _ in range(20):
        chosen = []
        for scan in range(2):
            indices = []
            for size in torch.randint(4, (people,), generator=generator).tolist():
                group = by_size[size]
                indices.append(group[torch.randint(len(group), (), generator=generator).item()])
            chosen.append(embeddings[scan, indices, torch.arange(people)])
        views = torch.stack(chosen).unsqueeze(1)
        result = metrics(bidirectional_scores(views, views), temperature)
        trials.append({k:v.item() for k,v in result.items()})
    return {k: sum(t[k] for t in trials)/len(trials) for k in trials[0]}


@torch.no_grad()
def evaluate(model, validation, cfg, masks):
    outputs = all_embeddings(model, validation, masks)
    paired = bidirectional_scores(outputs, outputs)
    complete_gallery = bidirectional_scores(outputs, outputs[:, -1:])
    return {
        "matched_availability": summarize(paired, masks, cfg["nodes"], cfg["temperature"]),
        "complete_gallery": summarize(complete_gallery, masks, cfg["nodes"], cfg["temperature"]),
        "independent_missing": mixed_missing(outputs, masks, cfg["temperature"]),
    }


def fit(seed, training, validation, cfg, masks, path):
    seed_all(seed)
    model = AtlasFusion(len(cfg["nodes"]), learned=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    factors = torch.tensor([1/(len(cfg["nodes"])*comb(len(cfg["nodes"]), len(m))) for m in masks])
    best = float("inf")
    history = []
    steps = 0
    for epoch in range(1, cfg["epochs"]+1):
        generator = torch.Generator().manual_seed(seed*1000+epoch)
        for ids in torch.randperm(training.shape[1], generator=generator).split(cfg["batch_size"]):
            views = all_embeddings(model, training[:, ids], masks)
            loss = losses(bidirectional_scores(views, views), cfg["temperature"]) @ factors
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        with torch.no_grad():
            views = all_embeddings(model, validation, masks)
            value = (losses(bidirectional_scores(views, views), cfg["temperature"]) @ factors).item()
        history.append(value)
        state = {"epoch": epoch, "model":model.state_dict(), "optimizer":optimizer.state_dict(),
                 "config_hash":digest(cfg), "validation_loss":history, "seed":seed}
        atomic_checkpoint(path/"last.pt", state)
        if value < best:
            atomic_checkpoint(path/"best.pt", state)
            best = value
        if epoch % 5 == 0 or epoch == cfg["epochs"]:
            atomic_checkpoint(path/f"epoch_{epoch:03}.pt", state)
    expected = evaluate(model, validation, cfg, masks)
    model.load_state_dict(torch.load(path/"last.pt", weights_only=False, map_location="cpu")["model"])
    final = evaluate(model, validation, cfg, masks)
    assert final == expected
    return {"final":final, "optimizer_steps":steps, "loss_history":history,
            "weights":model.logits.softmax(0).detach().tolist(),
            "last_sha256":hashlib.sha256((path/"last.pt").read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "cache", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    cache = torch.load(args.cache, weights_only=False, map_location="cpu")
    assert cache["config_hash"] == digest(cfg)
    masks = subsets(len(cfg["nodes"]))
    args.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in cfg["seeds"]:
        seed_all(seed)
        training, validation = cache["train"][seed], cache["validation"][seed]
        path = args.out/f"weights_{seed}"
        path.mkdir()
        uniform = AtlasFusion(5, learned=False)
        reference = evaluate(uniform, validation, cfg, masks)
        learned = fit(seed, training, validation, cfg, masks, path)
        assert reference["matched_availability"]["by_size"]["1"] == learned["final"]["matched_availability"]["by_size"]["1"]
        runs.append({"seed":seed,"mean":reference,"learned":learned})
        print(seed, reference["matched_availability"]["by_size"]["5"],
              learned["final"]["matched_availability"]["by_size"]["5"], flush=True)
        atomic_json(args.out/"comparison.json", {"config":cfg,"cohorts":cache["cohorts"],
                    "test_evaluations":0,"runs":runs})


if __name__ == "__main__":
    main()
