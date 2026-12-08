"""Execute factor groups in protocol order, with two independent CPU workers per group."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from fcfoundation.training import atomic_json


def main():
    p=argparse.ArgumentParser()
    for name in ("cache","config","root","stage1"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    args.root.mkdir(parents=True,exist_ok=True)
    def execute(factor,value):
        label=f"{factor}_{value}"
        if (args.root/label/"complete.json").exists():
            return label
        with (args.root/(label+".log")).open("a") as output:
            command=[sys.executable,"-u",str(Path(__file__).with_name("run_sweep_arm.py")),
                     "--factor",factor,"--value",str(value)]
            for name in ("cache","config","root","stage1"):
                command.extend(["--"+name,str(getattr(args,name))])
            subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,check=True)
        return label
    done=[]
    for factor, levels in cfg["levels"].items():
        values=[v for v in levels if v!=cfg["base"][factor]]
        atomic_json(args.root/"queue.json",{"current":factor,"completed":done})
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(execute,factor,v) for v in values]
            done.extend(j.result() for j in jobs)
    atomic_json(args.root/"queue.json",{"current":"complete","completed":done})


if __name__=="__main__":
    main()
