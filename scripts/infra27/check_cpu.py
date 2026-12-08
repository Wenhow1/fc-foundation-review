"""Run on the school CPU from the signed v2.1 preflight directory; emit aggregates only."""

import argparse
import copy
import json
import tempfile
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run
import torch
import worker
from probe import fixed_panel, score_panel
from run import batches, dev_inputs, signed_rows
from torch_geometric.data import Data
from updates import graph_for, learning_rate, pack_losses, packs, update

from configs import config
from fcfoundation.stable_gps import configure_encoder


def optimizer(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)


def same_bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.detach().contiguous().reshape(-1).view(torch.uint8),
            b.detach().contiguous().reshape(-1).view(torch.uint8),
        )
    )


def parity():
    rows, _ = signed_rows()
    c = config("C0")
    ref, candidate = (worker.make_model(c, "A2") for _ in range(2))
    configure_encoder(candidate)
    opts = [optimizer(m, c["lr"]) for m in (ref, candidate)]
    with (
        patch.object(torch.Tensor, "cuda", lambda tensor: tensor),
        patch.object(Data, "cuda", lambda graph: graph),
    ):
        for i, group in enumerate(batches(rows, 1, 1, set(), limit=50), 1):
            row, items = group[0]
            a = worker.update(ref, opts[0], row, items, 1, i, c["lr"])
            b = update(
                candidate,
                opts[1],
                group,
                1,
                learning_rate(i, c["lr"], 1668, 41130),
                600,
                single_person_path=True,
            )
            assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) and not a["event"]
            for p, q in zip(ref.parameters(), candidate.parameters()):
                assert same_bits(p, q) and same_bits(p.grad, q.grad)
                for k, v in opts[0].state[p].items():
                    assert same_bits(v, opts[1].state[q][k])
    return {"real_steps": i, "model_gradients_adamw_and_logs_bitwise": True}


def real_packs():
    rows, _ = signed_rows()
    c = config("C0")
    results = {}
    for n in (2, 4):
        people = next(batches(rows, 1, n, set()))
        model = worker.make_model(c, "A2")
        opt = optimizer(model, c["lr"])
        result = update(model, opt, people, 1, c["lr"], 600, single_person_path=False)
        assert result["event"] is None and all(s["step"].item() == 1 for s in opt.state.values())
        results[n] = dict(people=len(people), views=sum(len(v) for _, v in people), **result)
    return results


def panel_check(earlier=False):
    cache, tables = dev_inputs()
    panel = fixed_panel(cache, tables, 8)
    results = {}
    receipts = worker.read(worker.DATA.parent / "backup_receipt.json")
    for arm in ("C1", "C2") if earlier else ("C0", "C1", "C2"):
        model = worker.make_model(config(arm), "A2")
        name = "best.pt" if earlier else "epoch_010.pt"
        path = worker.DATA.parent / "checkpoints" / arm / name
        assert worker.sha(path) == receipts[arm]["files"][name]["sha256"]
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["history"][-1]["epoch"] == (5 if earlier else 10)
        model.load_state_dict(ck["model"])
        rng = torch.get_rng_state()
        result = score_panel(model, panel)
        assert model.training and torch.equal(torch.get_rng_state(), rng)
        if not earlier:
            assert result == score_panel(model, panel)
        results[arm] = dict(**result, full72_REST2_E=ck["history"][-1]["hcp"]["E"][1])
    return results


def pack_check():
    generator = torch.Generator().manual_seed(37)
    people = []
    for i, sizes in enumerate(((10, 13), (8,), (12, 9, 11))):
        row = {"dataset": "synthetic", "id": str(i)}
        items = []
        for n in sizes:
            fc = torch.corrcoef(torch.randn(n, 20, generator=generator))
            items.append((str(n), (fc + fc.T) / 2, torch.randn(n, 3, generator=generator)))
        people.append((row, items))
    c = {"width": 16, "layers": 2, "heads": 4, "seed": 11, "lr": 0.0005}
    max_error = 0.0
    for qk in (False, True):
        for pre in (False, True):
            model = configure_encoder(worker.make_model(c, "A2"), qk_norm=qk, pre_ln=pre)
            ref = copy.deepcopy(model)
            opt = optimizer(model, c["lr"])
            values = []
            for r, items in people:
                per_person = []
                for a, fc, xyz in items:
                    hidden = worker.mask(r, a, fc, 1)
                    g, ij, target = graph_for(fc, hidden, xyz)
                    y = worker.predict(ref, g, ij)
                    loss = (y - target).square().mean()
                    per_person.append(loss.item())
                    (loss / (len(people) * len(items))).backward()
                values.append(np.mean(per_person))
            norm = float(torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0))
            result = update(model, opt, people, 1, c["lr"], 29, single_person_path=False)
            assert not result["event"]
            np.testing.assert_allclose(
                [result["loss"], result["grad_norm_preclip"]], [np.mean(values), norm], atol=1e-6, rtol=1e-5
            )
            for p, q in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)
                max_error = max(max_error, float((p.grad - q.grad).abs().max()))
            # A padded companion graph cannot change the first graph's loss.
            pack = next(packs(people, 1, 29))
            with torch.no_grad():
                alone = pack_losses(model, pack[:1], "cpu")[0]
                joined = pack_losses(model, pack, "cpu")[0]
                torch.testing.assert_close(alone, joined, atol=1e-7, rtol=1e-6)
    # A failing late pack must discard already accumulated gradients and AdamW state must not advance.
    last = people[-1][1][-1]
    last[2][0, 0] = torch.nan
    before = copy.deepcopy(model.state_dict())
    adam_steps = [s["step"].item() for s in opt.state.values()]
    failure = update(model, opt, people, 1, c["lr"], 12, single_person_path=False)
    assert failure["event"] == "nonfinite_loss" and all(p.grad is None for p in model.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert adam_steps == [s["step"].item() for s in opt.state.values()]
    schedule = [learning_rate(i, 0.0005, 417, 10290, True) for i in range(1, 10291)]
    assert schedule[0] == 0 and schedule[416] == 0.0005 and schedule[-1] == 0.00005
    assert all(x > y for x, y in pairwise(schedule[416:]))
    rows = [{}] * 5
    with patch("run.worker.views", return_value=[last]):
        assert [len(g) for g in batches(rows, 1, 2, set())] == [2, 2, 1]
    return {
        "stability_combinations": 4,
        "mixed_view_gradient_max_abs": max_error,
        "padding_isolation": True,
        "partial_batch": True,
        "nonfinite_update_skipped": True,
        "cosine_endpoints": True,
    }


def loop_check():
    # Tiny epoch fixture drives the production loop and disk checkpoint code without GPU/data dependencies.
    rng = torch.Generator().manual_seed(81)
    rows = [{"dataset": "synthetic", "id": str(i)} for i in range(5)]
    items = {
        r["id"]: [
            ("tiny", torch.corrcoef(torch.randn(9, 24, generator=rng)), torch.randn(9, 3, generator=rng))
        ]
        for r in rows
    }
    row = rows[0]
    atlas, fc, xyz = items[row["id"]][0]
    g, ij, target = graph_for(fc, worker.mask(row, atlas, fc, 0, True), xyz)
    panel = [[(g, ij, target, 0.15)]]

    def fresh(args, device):
        model = configure_encoder(
            worker.make_model({"width": 8, "layers": 1, "heads": 2, "seed": 11}, "A2"),
            qk_norm=True,
            pre_ln=True,
        )
        return model, optimizer(model, 0.0005), 0.0005

    args = argparse.Namespace(
        arm="C0",
        seed=11,
        batch_people=2,
        pack_nodes=20,
        qk_norm=True,
        pre_ln=True,
        epochs=2,
        cosine=False,
        probe_every=2,
        probe_people=1,
    )
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        stack.enter_context(patch.object(run, "signed_rows", return_value=(rows, [])))
        stack.enter_context(patch.object(run, "dev_inputs", return_value=({}, {})))
        stack.enter_context(patch.object(run, "fixed_panel", return_value=panel))
        stack.enter_context(patch.object(run, "make", side_effect=fresh))
        stack.enter_context(patch.object(worker, "configure_gpu"))
        stack.enter_context(patch.object(torch.cuda, "set_per_process_memory_fraction"))
        stack.enter_context(
            patch.object(torch.cuda, "get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8))
        )
        stack.enter_context(patch.object(torch.cuda, "set_rng_state"))
        stack.enter_context(patch.object(worker, "views", side_effect=lambda r, *_: items[r["id"]]))
        stack.enter_context(patch.object(worker, "evaluate", return_value={}))
        stack.enter_context(patch.object(worker, "internal", return_value={"all": {"MSE": 0.1}}))
        dest = Path(tmp)
        save = worker.atomic_checkpoint

        def interrupt_after_epoch(path, state):
            save(path, state)
            if path.name == "last.pt" and len(state["history"]) == 1:
                raise InterruptedError("synthetic epoch boundary")

        with patch.object(worker, "atomic_checkpoint", side_effect=interrupt_after_epoch):
            try:
                run.train(args, dest)
            except InterruptedError:
                pass
        run.train(args, dest)
        resumed = torch.load(dest / "last.pt", weights_only=False)
        logs = [
            json.loads(line)
            for p in sorted(dest.glob("steps*.jsonl"))
            for line in p.read_text().splitlines()
        ]
        checks = [r for r in logs if r["kind"] == "dev_probe"]
        assert [r["step"] for r in checks] == [2, 4, 6]
        assert [r["people_seen"] for r in checks] == [4, 7, 10]
        assert abs(checks[1]["drop_pp"] - (checks[0]["REST2_E"] - checks[1]["REST2_E"])) < 1e-12
        assert resumed["step"] == 6 and (dest / "best.pt").exists() and (dest / "epoch_002.pt").exists()
        control = dest / "uninterrupted"
        control.mkdir()
        args.probe_every = 0
        run.train(args, control)
        ck = torch.load(control / "last.pt", weights_only=False)
        assert all(torch.equal(ck["model"][k], v) for k, v in resumed["model"].items())
        for i, state in ck["optimizer"]["state"].items():
            assert all(torch.equal(v, resumed["optimizer"]["state"][i][k]) for k, v in state.items())
    return {"optimizer_steps": 6, "probe_steps": [2, 4, 6], "resumed_vs_unmonitored_bitwise": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "check", choices=("parity", "panel", "earlier_panel", "packs", "loop", "real_packs")
    )
    check = parser.parse_args().check
    assert not torch.cuda.is_available()
    print(
        json.dumps(
            {
                "parity": parity,
                "panel": panel_check,
                "earlier_panel": lambda: panel_check(earlier=True),
                "packs": pack_check,
                "loop": loop_check,
                "real_packs": real_packs,
            }[check](),
            indent=2,
            allow_nan=False,
        )
    )
