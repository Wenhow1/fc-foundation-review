"""Install the pinned BNT authors' implementations in a private dependency folder."""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

REF="8a588aadad0166209269fa114e5df4e42209e207"
URL="https://github.com/Wayfear/BrainNetworkTransformer.git"


def replace(path, old, new, count):
    s=path.read_text()
    if s.count(old)!=count:
        raise ValueError(f"Upstream source mismatch: {path.name}")
    path.write_text(s.replace(old,new))


def prepare(dest, checkout=None):
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/"bnt24"
    if target.exists():
        if (target/"revision").read_text().strip()!=REF:
            raise ValueError("Unexpected baseline revision")
        return
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp=Path(tmp)
        if checkout is None:
            checkout=tmp/"upstream"
            subprocess.run(["git","clone","--filter=blob:none","--no-checkout",URL,str(checkout)],check=True)
        # Extract committed blobs, even if the checkout has local changes.
        import io, zipfile
        arc=subprocess.check_output(["git","-C",str(checkout),"archive","--format=zip",REF,"source/models","LICENSE"])
        with zipfile.ZipFile(io.BytesIO(arc)) as archive:
            archive.extractall(tmp)
        model=tmp/"source/models"
        (model/"__init__.py").write_text("")
        for path in [model/"brainnetcnn.py",model/"BNT/bnt.py"]:
            replace(path,"from omegaconf import DictConfig","from types import SimpleNamespace as DictConfig",1)
        replace(model/"brainnetcnn.py","p=0.5)","p=0.5, training=self.training)",3)
        replace(model/"BNT/components/transformer_encoder.py","key_padding_mask: Optional[Tensor])",
                "key_padding_mask: Optional[Tensor], is_causal=False)",1)
        shutil.copyfile(tmp/"LICENSE",model/"LICENSE")
        (model/"revision").write_text(REF+"\n")
        shutil.move(model,target)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--checkout",type=Path)
    args=p.parse_args()
    prepare(args.dest,args.checkout)
