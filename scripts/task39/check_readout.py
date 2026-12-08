"""CPU parity between the task-37 checkpoint adapter and the training node path."""
import json
from pathlib import Path
import torch
import train39 as run
from factory39 import Frozen39


def check():
    torch.set_num_threads(1)
    tr = run.train_rows()
    result = {}
    for arm in ("K1","K1P","K1r","K1-f","K1-a"):
        net = run.Model(arm).eval()
        # Exercise the trained residual and the no-attention control without fitting a probe.
        with torch.no_grad():
            torch.nn.init.eye_(net.module.output.weight)
        config = dict(run.x0.config("C0"),knowledge_arm=arm)
        model = Frozen39(dict(config=config,model=net.state_dict()),run.BANK).eval()
        count = 0
        chosen = set(net.module.bank.cells)
        with torch.inference_mode():
            for person in tr:
                if not any(cell.startswith(person["dataset"]+"/") for cell in chosen):
                    continue
                for atlas,fc,xyz in run.e.w.views(person,run.e.DATA,set()):
                    cell = person["dataset"]+"/"+atlas
                    if cell not in chosen:
                        continue
                    fine = run.x0.prepare(fc,torch.zeros_like(fc,dtype=torch.bool),xyz,
                            [run.e.membership(cell,s,False) for s in run.e.B],"M5").fine
                    m=net.module.bank.weights(cell)
                    _,expected=net.states(fine,cell,m)
                    assert torch.equal(expected, model((fc,xyz,cell)))
                    chosen.remove(cell)
                    count+=1
                if not chosen:
                    break
        assert count==26
        result[arm]=count
    print(json.dumps({"all_elements_equal":True,"cells_per_arm":result}))


if __name__=="__main__":
    check()
