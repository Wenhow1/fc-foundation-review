"""School C2 seed 12, with the registered noSim trainer and its own output directory."""
import os
import sys
from pathlib import Path

import torch

folder = Path(__file__).resolve().parent
trainer = folder.parent / "task7-stable" / "v2_train.py"
job, mode = sys.argv[1:3]
assert job == "C2-s12"
sys.path.insert(0, str(trainer.parent))
if mode != "smoke":
    total = torch.cuda.get_device_properties(0).total_memory
    limit = (int(os.environ["V2_GPU_BUDGET_MIB"]) - 1024) * 2**20
    torch.cuda.set_per_process_memory_fraction(min(1, limit / total))
sys.argv = [str(trainer), mode, "--stable", "--cohort", "design-clean", "--arm", "noSim",
            "--seed", "12", "--decoder", "tanh", "--batch", "16", "--through", os.environ.get("THROUGH", "20")]
source = trainer.read_text()
target = "d=isolated_directory(args,original) if repairing else original"
assert source.count(target) == 1
source = source.replace(target, "d=output_root/args.mode")
exec(compile(source, str(trainer), "exec"),
     {"__name__": "__main__", "__file__": str(trainer), "output_root": folder / "jobs" / job})
