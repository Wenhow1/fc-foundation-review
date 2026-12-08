"""Run one signed C-PAC image as the school user, with only one scan pair mounted."""
import hashlib
import json
import subprocess
from pathlib import Path

from prepare import PRIVATE, ROOT, SITES, TASK, inside, rows

IMAGE_MANIFEST = "sha256:59aa99c995a528bde206abf812b086a1604daa6007e0f0530bc2460c67933aca"


def cpu_environment():
    return dict(OMP_NUM_THREADS="2", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2", CUDA_VISIBLE_DEVICES="",
                NUMEXPR_NUM_THREADS="1")


def arguments(record, work, mode):
    dataset, site, person = (record[k] for k in ("dataset", "site", "person"))
    if dataset == "ABIDE-II":
        if site not in SITES:
            raise ValueError("site is outside the allowed set")
        sealed = {int(r["participant_id"].removeprefix("sub-")) for r in rows(TASK / "code/abide_ii_210.tsv")}
        if int(person[4:]) in sealed:
            raise ValueError("sealed participant")
        dirs = [ROOT / "ABIDE2" / tree / ("ABIDEII-" + site) for tree in ("RawData", "bides")]
    elif dataset == "SRPBS-SZ":
        dirs = [ROOT / "SRPBS-SZ"]
    else:
        raise ValueError("dataset is outside the allowed set")
    bold = Path(record["bold"])
    root, = [p for p in dirs if bold.is_relative_to(p / person)]
    inside(bold, root / person)
    t1 = inside(Path(record["t1"]), root / person)
    sidecar = inside(Path(record["json"]), root)
    if sidecar.parent != root:
        inside(sidecar, root / person)
    tr = json.loads(sidecar.read_bytes())["RepetitionTime"]
    if not 0.3 < float(tr) < 5:
        raise ValueError("unexpected repetition time")
    # Keep scanner metadata and individual identifiers in the school job only.
    (work / "scan.json").write_text(json.dumps({"RepetitionTime": tr}))
    entry = [{"site": site, "subject_id": person[4:], "unique_id": "1",
              "anat": "/inputs/t1.nii.gz", "func": {"rest": {
                  "scan": "/inputs/rest.nii.gz", "scan_parameters": "/inputs/scan.json"}}}]
    (work / "data.yml").write_text(json.dumps(entry))
    tools = TASK / "tools"
    if not (tools / "oci.ready").is_file():
        raise RuntimeError("image has not finished exporting")
    image = tools / "cpac-bundle/rootfs"
    cfg = (tools / "config2.json").read_bytes()
    if hashlib.sha256(cfg).hexdigest() != "891b99ca7772a233d34c6924936d96c7b7367d738a31cbc3ce90bd3110856ffd":
        raise ValueError("C-PAC image configuration hash mismatch")
    config = json.loads(cfg)["config"]
    env = dict(item.split("=", 1) for item in config["Env"])
    env.update(cpu_environment(), HOME="/tmp", USER="wenhao", LOGNAME="wenhao", MPLCONFIGDIR="/tmp/mpl")
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", str(image), "/",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/inputs",
            "--ro-bind", "/sys/devices/system/cpu", "/sys/devices/system/cpu",
            "--bind", str(work / "out"), "/outputs", "--chdir", "/outputs", "--clearenv"]
    for k, v in env.items():
        args.extend(["--setenv", k, v])
    for src, name in [(t1, "t1.nii.gz"), (bold, "rest.nii.gz"), (work / "scan.json", "scan.json"),
                      (work / "data.yml", "data.yml"), (TASK / "code/pipeline.yml", "pipeline.yml")]:
        args.extend(["--ro-bind", str(src), "/inputs/" + name])
    return args + ["/bin/bash", "/code/run-with-freesurfer.sh", "/inputs", "/outputs", mode,
                   "--data_config_file", "/inputs/data.yml", "--pipeline_file", "/inputs/pipeline.yml",
                   "--n_cpus", "4", "--num_ants_threads", "2", "--mem_gb", "9", "--tracking-opt-out"]


def preprocess(record, mode="participant"):
    if record["dataset"] == "ABIDE-II" and (TASK / "abide2_fmriprep_only.json").is_file():
        raise RuntimeError("ABIDE-II preprocessing has switched to fMRIPrep")
    work = PRIVATE / record["dataset"] / record["person"]
    (work / "out").mkdir(exist_ok=True, parents=True)
    args = arguments(record, work, mode)
    with (work / (mode + ".log")).open("a") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    return work
