"""Run half-rate replications of the archived K1, P0-C and C3 recipes."""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch

from stability14 import UNCONDITIONAL

D = Path(__file__).resolve().parent
T = D.parent / "task7-stable"
K1_SOURCE = D.parent / "power1205-k1/proto.py"
K1_SHA = "f18447ae4e9c8d089dce92d4274091c2b0a6198f8ab633f6fa1a28bd3349cc61"
HELD_OUT = {"CC200", "CC200sphere"}


def prototype12():
    assert hashlib.sha256(K1_SOURCE.read_bytes()).hexdigest() == K1_SHA
    spec = importlib.util.spec_from_file_location("original_school_k1", K1_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.K1()


def main():
    tag, mode = sys.argv[1:3]
    assert tag in UNCONDITIONAL
    sys.path.insert(0, str(T))
    if mode != "smoke":
        cap = (int(os.environ["V2_GPU_BUDGET_MIB"]) - 1024) * 2**20
        torch.cuda.set_per_process_memory_fraction(min(1, cap / torch.cuda.get_device_properties(0).total_memory))
    trainer = T / "v2_train.py"
    source = trainer.read_text()

    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    if tag == "K1-s12-half":
        replace('model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)',
                "model = prototype12().to(device)")
    if tag == "P0-C-s12-half":
        replace("    def views(self,key):",
                "    def views(self,key):\n"
                "        return [v for v in self.unfiltered_views(key) if v[0] not in HELD_OUT]\n\n"
                "    def unfiltered_views(self,key):")
    replace("rate=.00025 if args.stress else .0001", "rate=.00025 if args.stress else .00005")
    replace("d=isolated_directory(args,original) if repairing else original",
            "d=D/'jobs'/tag/args.mode\n"
            "    cfg.update(task11=tag,entry_sha=digest(entry_path))\n"
            "    if tag=='K1-s12-half':cfg.update(variant='K1',original_k1_sha=K1_SHA)\n"
            "    if tag=='P0-C-s12-half':cfg.update(variant='P0',held_out=sorted(HELD_OUT))")
    arm, seed = ("pretrain-1L", "11") if tag.startswith("C3-") else ("full", "12")
    sys.argv = ["v2_train.py", mode, "--stable", "--decoder", "tanh", "--arm", arm, "--seed", seed,
                "--batch", "16", "--cohort", "design-clean", "--through", os.environ.get("THROUGH", "20")]
    exec(compile(source, str(trainer), "exec"),
         dict(globals(), __file__=str(trainer), entry_path=Path(__file__), tag=tag))


if __name__ == "__main__":
    main()
