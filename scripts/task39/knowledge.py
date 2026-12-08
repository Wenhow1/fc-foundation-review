"""Task 39. The prediction API only accepts visible node states and public knowledge."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Bank(nn.Module):
    def __init__(self, folder, arm):
        super().__init__()
        folder = Path(folder)
        index = json.loads((folder / "index.json").read_text())
        with (folder / "domains.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        names = [row["domain"] for row in rows]
        assert len(set(names)) == len(names) == 59 and len(index) == 26
        self.cells = {}
        # One fixed derangement, identical across cells and repetitions.
        order = np.arange(len(names))
        if arm == "K1P":
            cycle = np.random.default_rng(39).permutation(len(names))
            order[cycle] = np.roll(cycle, 1)
        self.register_buffer("column_order", torch.from_numpy(order))
        with np.load(folder / "text.npz") as text:
            np.testing.assert_array_equal(text["domains"], names)
            self.register_buffer("C", torch.from_numpy(text["C"].copy()))
            self.register_buffer("groups", torch.from_numpy(text["groups"].copy()))
        r = torch.tensor([float(x["r"]) for x in rows])
        self.register_buffer("r", torch.ones_like(r) if arm == "K1r" else r)
        for i,(cell, meta) in enumerate(index.items()):
            path = folder / meta["file"]
            assert sha(path) == meta["sha256"]
            with np.load(path) as z:
                np.testing.assert_array_equal(z["domains"], names)
                key = "cell_" + str(i)
                self.register_buffer(key, torch.from_numpy(z["W"][:,order].astype("f4")))
                self.cells[cell] = key
                if cell == "HCP-YA/Glasser379":
                    raw = torch.from_numpy(z["raw"][order].copy())
                    keep = raw.std(1) > 0
                    maps = F.normalize(raw[keep] - raw[keep].mean(1, keepdim=True))
                    self.register_buffer("map_valid", keep)
                    self.register_buffer("maps", (maps-maps.mean(0))/maps.std(0).clamp_min(.01))

    def weights(self, cell):
        return getattr(self, self.cells[cell])


def head(dim):
    return nn.Sequential(nn.Linear(dim,128), nn.GELU(), nn.Linear(128,64))


class Knowledge(nn.Module):
    def __init__(self, width, bank, arm):
        super().__init__()
        assert arm in {"K1","K1P","K1r","K1-f","K1-a"}
        self.bank = bank
        self.arm = arm
        self.text = head(768)
        self.brain = head(379)
        self.query = nn.Linear(width,width,bias=False)
        self.key = nn.Linear(64,width,bias=False)
        self.value = nn.Linear(64,width,bias=False)
        self.output = nn.Linear(width,width,bias=False)
        nn.init.zeros_(self.output.weight)
        self.pair = nn.Sequential(nn.Linear(3*width,64),nn.GELU(),nn.Linear(64,1))

    def nodes(self, h, cell):
        if self.arm == "K1-a":
            return h
        w = self.bank.weights(cell)
        text = F.normalize(self.text(self.bank.C))
        logits = self.query(h) @ self.key(text).T / h.shape[1]**.5
        # A row without any spatial support bypasses the residual exactly.
        logits = logits + w.clamp_min(1e-30).log()
        attention = logits.masked_fill(w == 0,torch.finfo(logits.dtype).min).softmax(1)
        attention = attention * (w > 0) * self.bank.r
        return h + self.output(attention @ self.value(text))

    def functional_prediction(self, h, cell):
        z = self.bank.weights(cell).T @ h
        left, right = z[:,None,:], z[None,:,:]
        return self.pair(torch.cat((left+right,(left-right).abs(),left*right),-1)).squeeze(-1)

    def contrast(self):
        keep = self.bank.map_valid
        a = F.normalize(self.text(self.bank.C[keep]))
        b = F.normalize(self.brain(self.bank.maps))
        scores = a @ b.T / .07
        groups = self.bank.groups[keep]
        others = groups[:,None] == groups[None,:]
        others.fill_diagonal_(False)
        scores = scores.masked_fill(others,-1e4)
        labels = torch.arange(len(scores),device=scores.device)
        return (F.cross_entropy(scores,labels)+F.cross_entropy(scores.T,labels))/2


@torch.no_grad()
def target(weights, edges, truth):
    """Only symmetric hidden off-diagonal pairs contribute. Missing mass is unscored."""
    n = len(weights)
    i,j = edges
    if not torch.all(i < j):
        raise ValueError("Expected upper-triangular masked edge list")
    hidden = weights.new_zeros(n,n)
    values = torch.zeros_like(hidden)
    hidden[i,j] = hidden[j,i] = 1
    values[i,j] = values[j,i] = truth
    mass = weights.T @ hidden @ weights
    numerator = weights.T @ values @ weights
    valid = mass > 0
    return numerator / torch.where(valid,mass,1.), valid.triu()
