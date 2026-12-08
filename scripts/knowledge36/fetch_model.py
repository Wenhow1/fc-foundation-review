"""Fetch only pinned public weights and tokenizer files. Verify the upstream blob IDs."""

import hashlib
import json
import subprocess
from pathlib import Path

NAME = "NeuML/pubmedbert-base-embeddings"
REV = "b79526d6ef3645e0df4530322e266f24c829f5ef"
registry = json.loads(Path("model_registry.json").read_text())
assert registry["sha"] == REV
files = {e["rfilename"]: e for e in registry["siblings"]}
manifest = {}
for name in (
    "config.json",
    "tokenizer.json",
    "vocab.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "model.safetensors",
):
    f = Path("model") / name
    f.parent.mkdir(parents=True, exist_ok=True)
    for base in ("https://hf-mirror.com", "https://huggingface.co"):
        url = f"{base}/{NAME}/resolve/{REV}/{name}"
        tmp = f.with_suffix(".partial")
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "8",
                "--max-time",
                "330",
                url,
                "-o",
                str(tmp),
            ]
        )
        if r.returncode or tmp.stat().st_size != files[name]["size"]:
            continue
        raw = tmp.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if "lfs" in files[name]:
            assert digest == files[name]["lfs"]["sha256"]
        else:
            assert (
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                == files[name]["blobId"]
            )
        tmp.replace(f)
        manifest[name] = {"url": url, "sha256": digest}
        print(name, len(raw), flush=True)
        break
    else:
        raise RuntimeError(f"Download failed: {name}")
Path("model_verified.json").write_text(
    json.dumps(dict(model=NAME, revision=REV, files=manifest), indent=2)
)
