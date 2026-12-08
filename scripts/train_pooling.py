"""Matched frozen-backbone pooling experiment. Only aggregate scores leave the server."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from fcfoundation.pooling import AtlasReadout, contrastive_loss, pair_scores, retrieval
from fcfoundation.training import atomic_checkpoint, atomic_json, digest, seed_all


@torch.no_grad()
def evaluate(model, views, temperature, detailed=False, raw=False):
    model.eval()
    return retrieval(pair_scores(model(views, raw=raw)), temperature, detailed)


def projection_hash(model):
    h = hashlib.sha256()
    for value in model.project.state_dict().values():
        h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def fit(mode, seed, cache, cfg, center, scale, root):
    seed_all(seed)
    path = root / f"{mode}_{seed}"
    path.mkdir()
    model = AtlasReadout(cfg["width"], mode == "attention", center, scale, cfg.get("output_width"))
    init_hash = projection_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    training = cache["train"]
    validation = cache["validation"]
    temperature = cfg["temperature"]
    initial = evaluate(model, validation, temperature)
    history = []
    best = float("inf")
    total = len(training[0])
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = torch.randperm(total, generator=generator)
        for indices in order.split(cfg["batch_size"]):
            embeddings = model([view[indices] for view in training])
            loss = contrastive_loss(pair_scores(embeddings), temperature)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        metrics = evaluate(model, validation, temperature)
        history.append(metrics)
        state = {"epoch": epoch, "mode": mode, "seed": seed, "history": history,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "config_hash": digest(cfg), "initial_projection_sha256": init_hash}
        atomic_checkpoint(path / "last.pt", state)
        if epoch % 5 == 0 or epoch == cfg["epochs"]:
            atomic_checkpoint(path / f"epoch_{epoch:03d}.pt", state)
        if metrics["loss"] < best:
            best = metrics["loss"]
            atomic_checkpoint(path / "best.pt", state)
        if epoch % 5 == 0:
            print(mode, seed, epoch, metrics, flush=True)
    saved = torch.load(path / "last.pt", weights_only=False, map_location="cpu")
    restored = AtlasReadout(cfg["width"], mode == "attention", center, scale, cfg.get("output_width"))
    restored.load_state_dict(saved["model"])
    final = evaluate(restored, validation, temperature, detailed=True)
    assert all(final[k] == v for k, v in history[-1].items())
    if mode == "attention":
        assert restored.score[-1].weight.norm().item() > 0
    return {"method": mode, "seed": seed, "initial_projection_sha256": init_hash,
            "initial": initial, "final": final, "raw_pool": evaluate(restored, validation, temperature, raw=True),
            "history": history, "last_sha256": hashlib.sha256((path / "last.pt").read_bytes()).hexdigest(),
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "optimizer_steps": epoch * len(order.split(cfg["batch_size"]))}


def main():
    p = argparse.ArgumentParser()
    for name in ("cache", "config", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    assert cache["config_hash"] == digest(cfg)
    seed_all(11)
    pooled = torch.cat([view.mean(dim=1) for view in cache["train"]])
    center = pooled.mean(0)
    scale = pooled.std(0, unbiased=False).clamp_min(1e-5)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in cfg["seeds"]:
        arms = [fit(mode, seed, cache, cfg, center, scale, args.out) for mode in ("mean", "attention")]
        assert arms[0]["initial_projection_sha256"] == arms[1]["initial_projection_sha256"]
        assert abs(arms[0]["initial"]["loss"] - arms[1]["initial"]["loss"]) < 1e-4
        results.extend(arms)
        atomic_json(args.out / "comparison.json", {"config": cfg, "runs": results,
                    "directions": [[i,j] for i in cfg["nodes"] for j in cfg["nodes"] if i != j],
                    "train_people": len(cache["train"][0]), "validation_people":len(cache["validation"][0]),
                    "test_evaluations":0})


if __name__ == "__main__":
    main()
