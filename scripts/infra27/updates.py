"""One AdamW update for several equally weighted people, bounded-size graph packs."""

import math

import numpy as np
import torch
from torch_geometric.data import Batch
from v2_pretrain_preflight import mask, predict, prepare_graph


def learning_rate(step, peak, warmup, total, cosine=False):
    if not 1 <= step <= total or warmup < 2 or (cosine and total <= warmup):
        raise ValueError("invalid step, schedule length or warmup")
    if step <= warmup:
        return peak * ((step - 1) / (warmup - 1))
    if not cosine:
        return peak
    progress = (step - warmup) / (total - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def graph_for(fc, hidden, xyz):
    pairs = hidden.triu(1).nonzero().T
    graph = prepare_graph(fc, hidden, {"true": xyz}, "A2")
    return graph, pairs, fc[tuple(pairs)]


def packs(people, epoch, node_limit):
    pack = []
    nodes = 0
    for person, items in people:
        for atlas, fc, xyz in items:
            if pack and nodes + len(fc) > node_limit:
                yield pack
                pack, nodes = [], 0
            graph, pairs, target = graph_for(fc, mask(person, atlas, fc, epoch), xyz)
            pack.append((graph, pairs, target, len(items)))
            nodes += len(fc)
    if pack:
        yield pack


def pack_losses(model, pack, device):
    graphs, pairs, targets, _ = zip(*pack)
    batch = Batch.from_data_list(graphs).to(device)
    h = model.encode(batch)
    edges = torch.cat([ij.to(device) + offset for ij, offset in zip(pairs, batch.ptr[:-1])], dim=1)
    u, v = h[edges[0]], h[edges[1]]
    out = model.decoder(torch.cat([u + v, (u - v).abs(), u * v], dim=1)).flatten()
    squared = (out - torch.cat(targets).to(device)).square()
    return [part.mean() for part in squared.split([len(target) for target in targets])]


def update(model, opt, people, epoch, lr, node_limit, *, single_person_path):
    device = next(model.parameters()).device
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    count = len(people)
    if not count or any(not items for _, items in people):
        raise ValueError("empty batch or participant without views")
    if single_person_path and count != 1:
        raise ValueError("single-person path requires exactly one participant")

    if single_person_path:
        row, items = people[0]
        values = []
        for atlas, fc, xyz in items:
            g, ij, target = graph_for(fc, mask(row, atlas, fc, epoch), xyz)
            loss = (predict(model, g.to(device), ij.to(device)) - target.to(device)).square().mean()
            values.append(loss.item())
            if not math.isfinite(values[-1]):
                break
            (loss / len(items)).backward()
        value = float(np.mean(values))
    else:
        value = 0.0
        for pack in packs(people, epoch, node_limit):
            losses = pack_losses(model, pack, device)
            contribution = torch.stack(
                [loss / (count * view_count) for loss, (_, _, _, view_count) in zip(losses, pack)]
            ).sum()
            value += contribution.item()
            if not math.isfinite(value):
                break
            contribution.backward()
    event, norm = None, None
    if not math.isfinite(value):
        value, event = None, "nonfinite_loss"
    else:
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(norm):
            norm, event = None, "nonfinite_gradient"
    if event:
        opt.zero_grad(set_to_none=True)
    else:
        opt.step()
    return {"loss": value, "grad_norm_preclip": norm, "lr": lr, "event": event}
