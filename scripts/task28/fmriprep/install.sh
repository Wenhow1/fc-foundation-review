#!/usr/bin/env bash
set -euo pipefail
umask 077
fc=/data2/project-user/neurostorm_2d/fc_foundation
tools="$fc/task28_expansion/tools"
cd "$fc/abide2_fmriprep_admission/runtime"
exec 9>install.lock
flock -n 9 || exit 0
export PATH="$tools:$tools/umoci-pkg/usr/bin:$PATH" GOMAXPROCS=2
manifest=4b75561beffb56b72505d548b8c4959d0670812530fdac21a73b883f1dfefd23
# Mirrors may supply bytes only for the immutable digest checked against Docker Hub.
if [[ ! -e oci.fetched ]]; then
    success=0
    for delay in 0 20 90; do
        sleep "$delay"
        for repo in docker.1ms.run/nipreps/fmriprep registry-1.docker.io/nipreps/fmriprep; do
            if timeout 30 crane digest "$repo:21.0.1" | grep -qx "sha256:$manifest" &&
               timeout 3h crane pull "$repo@sha256:$manifest" oci --format oci; then
                success=1; break 2
            fi
        done
    done
    [[ $success == 1 ]]
    touch oci.fetched
fi
python3 - "$manifest" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
blob = Path("oci/blobs/sha256")
index = Path("oci/index.json")
data = json.loads(index.read_text())
expected = "sha256:" + sys.argv[1]
descriptor, = [d for d in data["manifests"] if d["digest"] == expected]
def verified(desc):
    p = blob / desc["digest"].split(":")[1]
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    if p.stat().st_size != desc["size"] or "sha256:"+h.hexdigest() != desc["digest"]:
        raise ValueError("invalid OCI content")
    return p
manifest = json.loads(verified(descriptor).read_text())
config = verified(manifest["config"])
for layer in manifest["layers"]:
    verified(layer)
shutil.copyfile(config,"config2.json")
# umoci 0.4 reads OCI media types. Keep the pinned source descriptor,
# change media-type metadata only; all original layer and config bytes remain.
manifest["mediaType"] = "application/vnd.oci.image.manifest.v1+json"
manifest["config"]["mediaType"] = "application/vnd.oci.image.config.v1+json"
for layer in manifest["layers"]:
    if layer["mediaType"] in ("application/vnd.docker.image.rootfs.diff.tar.gzip",
                              "application/vnd.oci.image.layer.v1.tar+gzip"):
        layer["mediaType"] = "application/vnd.oci.image.layer.v1.tar+gzip"
    else:
        raise ValueError("unexpected layer compression")
raw = json.dumps(manifest, separators=(",", ":")).encode()
digest = hashlib.sha256(raw).hexdigest()
(blob / digest).write_bytes(raw)
ref = "org.opencontainers.image.ref.name"
descriptor.setdefault("annotations", {})[ref] = "source"
unpack = {"digest": "sha256:"+digest, "mediaType": manifest["mediaType"], "size": len(raw),
          "annotations": {ref: "task28"}}
data["manifests"] = [descriptor, unpack]
tmp = index.with_suffix(".tmp")
tmp.write_text(json.dumps(data))
os.replace(tmp,index)
PY
if [[ ! -e oci.ready ]]; then
    # Reuse previously verified installations, refuse to overlay partial ones.
    umoci unpack --rootless --image oci:task28 fmriprep-bundle
    mkdir -p fmriprep-bundle/rootfs/{inputs,outputs,work,license,dev,proc,tmp,tf-cache}
    touch oci.ready
fi
