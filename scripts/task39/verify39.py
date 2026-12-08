"""Verify deployed trainer, frozen materials, measurements and training-side calibration."""
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_cpu(root, ops):
    from materials import verify_bank
    verify_bank(root/"bank")
    def read(path):
        return json.loads(path.read_text())
    calibration=read(root/"calibration.json")
    assert calibration["steps"]==len(calibration["records"])==200
    files=calibration["binding"]["files"]
    for name,digest in files.items():
        if name=="train38.py":
            path=ops/"reference38"/name
        elif name.endswith(".py"):
            path=ops/name
        else:
            path=root/"bank"/name
        assert sha(path) == digest, name
    import statistics
    for name in ("fc","func","cont"):
        assert calibration["medians"][name]==statistics.median(row[name] for row in calibration["records"])
    for name in ("func","cont"):
        assert math.isclose(calibration["lambda_"+name]*calibration["medians"][name]/calibration["medians"]["fc"],.15)
    assert calibration["records"][0]["parity"]==8
    for arm in ("K1","K1P"):
        passed=read(root/"epoch_smoke"/arm/"passed.json")
        assert passed["arm"]==arm and passed["binding"]["files"]==files
        assert passed["binding"]["weights"]==[calibration["lambda_func"],calibration["lambda_cont"]]
        assert passed["steps_per_epoch"]==24 and passed["completed_epochs"]==2
        assert passed["resumed_for_second_epoch"] and passed["checks"][-1]["step"]==48
        assert passed["checks"][-1]["validation_people"]==[72,217]
        assert passed["checks"][-1]["checkpoint_roundtrip"] and passed["checks"][-1]["json_roundtrip"]
    check=read(root/"K1P/check.json")
    assert check["binding"]["files"]==files and check["records"][0]["parity"]==8
    return True


def verify(root,ops):
    verify_cpu(root,ops)
    files=json.loads((root/"calibration.json").read_text())["binding"]["files"]
    def read(path):
        return json.loads(path.read_text())
    for arm in ("K1","K1P"):
        measurement=read(root/arm/"measure.json")
        assert measurement["binding"]["files"]==files and measurement["arm"]==arm
        assert measurement["steps"]==32 and measurement["views_per_step"]==8
        assert measurement["allocated_MiB"]<=measurement["reserved_MiB"]<=measurement["reserve_mib"]
        assert 0<measurement["process_MiB"]<=measurement["reserve_mib"]
    return True
