"""Resolve the FC experiment root without changing school defaults."""
import hashlib
import json
import os
from pathlib import Path


def data_root(default=Path("..")):
    value = os.environ.get("FC_DATA_ROOT")
    if not value:
        return Path(default)
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("FC_DATA_ROOT must be absolute")
    return path


def source_file(value):
    path = Path(value)
    if path.is_absolute() or not os.environ.get("FC_DATA_ROOT"):
        return path
    root = data_root().resolve()
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError("FC source escapes the data root")
    return result


def verify_probe_index(path, prior, key, original_digest):
    """Accept the original bytes, or the explicitly exported 436-person subset."""
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual == original_digest:
        return
    receipt_path = prior / "subset_receipt.json"
    if not os.environ.get("FC_DATA_ROOT") or not receipt_path.is_file():
        raise ValueError(f"Unexpected {key} fingerprint")
    if prior.resolve() != (data_root() / "abide_fusion_people5_20261111").resolve():
        raise ValueError("Subset receipt outside configured probe directory")
    receipt = json.loads(receipt_path.read_text())
    if receipt[key] != [original_digest, actual]:
        raise ValueError(f"Subset {key} fingerprint mismatch")
