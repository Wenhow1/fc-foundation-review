"""Wait for the exact 4,660-update model verified by the three canonical H1 readouts."""
import json
from pathlib import Path
import time

from design_rest2_72 import digest, require

ROOT = Path("/root/autodl-tmp/fc/runs")


def phase(job):
    if not job.is_file():
        return {}
    return json.loads(job.read_text())


def wait(root):
    train = root / "task6-abcd-budget1203"
    readout = root / "task6-dev20-abcd-budget4660/ops"
    while True:
        training = phase(train / "ops/state.json")
        result = phase(readout / "status.json")
        if training.get("phase") == "failed" or result.get("state") == "failed":
            raise RuntimeError(f"Upstream ABCD run failed; inspect {train} and {readout}")
        if result.get("state") == "complete":
            break
        time.sleep(60)
    require(set(result["tasks"]) == {"asd", "adhd", "ucla"}, "Incomplete development assays")
    for task in result["tasks"]:
        require((readout / (task + "-verified.json")).is_file(), "Missing verified H1 readout")
    folder = train / "train/design-region-v1/design-abcd/full-b16-w0.1"
    done = phase(folder / "done.json")
    require(done.get("updates") == 4660 and done["config"]["budget"]["people_presentations"] == 74340,
            "Unexpected optimizer or participant budget")
    require(digest(folder / "epoch_020.pt") == result["checkpoint_sha256"], "H1 used a different checkpoint")


if __name__ == "__main__":
    wait(ROOT)
