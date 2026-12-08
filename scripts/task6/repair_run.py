"""Isolated epoch-1 continuations of the two registered design-clean arms."""
import math
import re
from pathlib import Path

import torch

from v2_release import DESIGN_ROSTERS, file_sha

# SHA-256 of immutable AutoDL epoch_001.pt files and the code in their config.
# Verified by CPU replay of both checkpoints on 2026-12-02.
PARENT_SHA = {
    "noSim": "239491e0456758918077d08177e7907f556f7350e89a20cdb2b7a4c6f3d81e27",
    "full": "e48ca4a93457793d784c5e7668b0a28dff9aedf1bfb648e884089710df67b8c8",
}
PARENT_SOURCE = {
    "v2_train.py": "0d20849b3f3bc7efd0a7082cb76bbd4f9716caf797fdac030dc5f92228d234a5",
    "v2_model.py": "b9cb18ca2a0709d3ec7262f63e1befc1553d81540e167ec28927d7fe9d56a8ae",
    "v2_release.py": "694519c7532ca3a9ab809f8d58a3bdf4332954eddae839116e9d6881c8d9b692",
    "formal_bn.py": "042788a4f9712ff2823d4dc33e232a71fd2381499baf388995f7f4b480ee895f",
    "anticollapse.py": "1a2d4b0af01967bd7012a3e81f3594d9132f2d7802881fd958cef2e07c550072",
}

def add_arguments(parser):
    parser.add_argument("--repair-from", type=Path)
    parser.add_argument("--repair-parent-sha256")
    parser.add_argument("--repair-root", type=Path)
    parser.add_argument("--repair-name")
    parser.add_argument("--repair-decoder", choices=("tanh", "linear"), default="tanh")
    parser.add_argument("--with-repair-probe", action="store_true",
                        help="include the fixed training-side probe in one-batch admission measurement")

def validate_arguments(parser, args):
    if args.with_repair_probe and args.mode != "measure":
        parser.error("--with-repair-probe is for the one-batch admission measurement")
    if not args.repair_from:
        if any((args.repair_parent_sha256, args.repair_root, args.repair_name, args.repair_decoder != "tanh")):
            parser.error("repair options require --repair-from")
        if args.mode != "diagnostic" and (args.lr_factor != 1 or args.warm_epochs != 1):
            parser.error("changed LR/warmup requires an isolated repair or diagnostic")
        return
    if args.mode not in ("train", "smoke") or args.cohort != "design-clean" or args.arm not in PARENT_SHA:
        parser.error("epoch-1 repair requires design-clean noSim or full in train or smoke mode")
    if not args.repair_root or not args.repair_name or not re.fullmatch(r"[A-Za-z0-9][\w.-]*", args.repair_name):
        parser.error("supply --repair-root and a single safe --repair-name")
    if args.warm_epochs != 1 or args.through < 2:
        parser.error("retain the parent's one-epoch warmup and continue through at least epoch 2")
    if args.mode == "train" and (args.batch != 16 or args.weight != .1):
        parser.error("formal repair must retain batch 16 and the registered arm weight")
    if args.mode == "smoke" and (not args.repair_parent_sha256 or not args.available_smoke):
        parser.error("CPU repair requires the original available-smoke epoch-1 SHA and --available-smoke")

def isolated_directory(args, original):
    dest = (args.repair_root / args.repair_name).resolve()
    for protected in (original.resolve(), args.repair_from.resolve().parent):
        if dest == protected or protected in dest.parents or dest in protected.parents:
            raise ValueError("repair output and original run directories must be separate")
    return dest

def load_parent(args, cfg, nsteps):
    smoke = args.mode == "smoke"
    expected_sha = args.repair_parent_sha256 if smoke else PARENT_SHA[args.arm]
    if args.repair_parent_sha256 and args.repair_parent_sha256 != expected_sha:
        raise ValueError("requested SHA differs from pinned formal parent")
    if args.repair_from.name != "epoch_001.pt" or file_sha(args.repair_from) != expected_sha:
        raise ValueError("epoch-1 parent failed filename/SHA-256 verification")
    ck = torch.load(args.repair_from, map_location="cpu", weights_only=False)
    parent_cfg = {k:v for k,v in cfg.items() if k != "repair"}
    if not smoke:
        if nsteps != 233 or cfg["split"] != DESIGN_ROSTERS["Clean"][1]:
            raise ValueError("unexpected formal roster or updates per epoch")
        if any(cfg["source"].get(p) != h for p,h in PARENT_SOURCE.items() if p != "v2_train.py"):
            raise ValueError("shared model/data code differs from the signed parent run")
    parent_cfg["source"] = {p:cfg["source"][p] for p in PARENT_SOURCE} if smoke else PARENT_SOURCE
    if ck["config"] != parent_cfg or ck["epoch"] != 1 or ck["step"] != nsteps:
        raise ValueError("parent configuration, epoch or step mismatch")
    history=ck["history"]
    if (len(history)!=1 or history[0]["epoch"]!=1 or history[0]["updates"]!=nsteps or
            not math.isfinite(ck["best"]) or ck["best"]!=history[0]["val_recon"] or
            (not smoke and ck["gpu_rng"] is None)):
        raise ValueError("parent history, best validation or CUDA RNG mismatch")
    return ck, expected_sha

def old_unmodified_continuation(saved, expected):
    """Allow one known legacy trainer revision only; preserve all other checks."""
    if saved == expected:
        return True
    # This exact revision changes single-person CPU gates only. Preserve running formal jobs.
    old = "8a075e34220520afe57d42c0c324aa982f4b745fff15e54b2512cd64bdf4a4ac"
    new = "36ce85d5ad33cb4d7b7f7108152b2058d9f58011d1ce467878ee584dd6e985e9"
    if (saved.get("epochs") == 20 and saved.get("source", {}).get("v2_train.py") == old
            and expected.get("source", {}).get("v2_train.py") == new):
        return {**saved, "source": {**saved["source"], "v2_train.py": new}} == expected
    if "repair" in expected or saved.get("source",{}).get("v2_train.py") != PARENT_SOURCE["v2_train.py"]:
        return False
    return {**saved,"source":{**saved["source"],"v2_train.py":expected["source"]["v2_train.py"]}} == expected
