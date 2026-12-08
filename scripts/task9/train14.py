"""Run one preregistered Task 14 arm through the ordinary Task 7 trainer."""

import os
import sys
from pathlib import Path

import torch

from stability14 import JOBS

D = Path(__file__).resolve().parent
T = D.parent / "task7-stable"
sys.path.insert(0, str(T))
from v2_model import V2


def single_layer():
    model = V2("noSim")
    model.layers = model.layers[:1]
    model.norms = model.norms[:1]
    return model


def run(tag, mode, *, rate=None, all_views=False):
    if mode != "smoke":
        budget = (int(os.environ["V2_GPU_BUDGET_MIB"]) - 1024) * 2**20
        torch.cuda.set_per_process_memory_fraction(min(1, budget / torch.cuda.get_device_properties(0).total_memory))
    trainer = T / "v2_train.py"
    source = trainer.read_text()

    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    arm = "pretrain-1L" if tag == "C3-s14" else "noSim"
    if tag.startswith("C3ns-") or all_views:
        replace("model = V2(args.arm).to(device)", "model = single_layer().to(device)")
    if rate is None and tag.endswith("-half"):
        rate = 5e-5
    if rate is not None:
        replace("rate=.00025 if args.stress else .0001", f"rate=.00025 if args.stress else {rate!r}")
    if os.environ.get("TASK22_SCHOOL_GUARD") == "1":
        replace("        print(json.dumps(record),flush=True)",
                "        print(json.dumps(record),flush=True)\n"
                "        if args.mode == 'train' and epoch < epochs and torch.cuda.mem_get_info()[0] < 2*2**30:"
                " raise SystemExit(75)")
    replace("d=isolated_directory(args,original) if repairing else original",
            "d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,entry_sha=digest(entry_path))")
    context=dict(globals(), __name__="__main__", __file__=str(trainer),
                 entry_path=Path(__file__), tag=tag)
    if all_views:
        from task22 import allviews
        allviews.transform(replace)
        if mode=="measure":
            replace("d.mkdir(parents=True,exist_ok=True)",
                    "d=d/os.environ['ALLV_MEASURE_CASE'];d.mkdir(parents=True,exist_ok=True)")
        context.update(allv_examples=allviews.examples,allv_person_mean=allviews.person_mean,
                       allv_smoke_keys=allviews.smoke_keys,allv_measured_keys=allviews.measured_keys)
    seed = "11" if all_views else tag.split("-s", 1)[1].split("-")[0]
    sys.argv = ["v2_train.py", mode, "--stable", "--decoder", "tanh", "--arm", arm, "--seed", seed,
                "--batch", "16", "--cohort", "design-clean", "--through", os.environ.get("THROUGH", "20")]
    exec(compile(source, str(trainer), "exec"),context)


if __name__ == "__main__":
    tag, mode = sys.argv[1:3]
    assert tag in JOBS
    run(tag, mode)
