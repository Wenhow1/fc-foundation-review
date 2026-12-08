"""Compare first-epoch input tensors to the live X0 loader before any optimizer update."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import train39 as task


class Compared(Exception):
    pass


def check():
    torch.set_num_threads(1)
    x0=task.x0
    rows=task.train_rows()
    folder,manifest=task.scan_bank()
    groups=x0.groups(rows,manifest)
    ordered=x0.batches(groups,1)
    # Prefer a real batch with a same-scan replacement when its dataset has one.
    selected={}
    for batch in ordered:
        ds=batch[0][0]["dataset"]
        overrides=sum(len(set(views)&set(manifest.get(ds+"/"+r["id"],{}).get("replace",[]))) for r,views in batch)
        if ds not in selected or overrides>selected[ds][0]:
            selected[ds]=(overrides,batch)
    result={}
    for ds,(overrides,batch) in selected.items():
        def compare(net,actual,wrong):
            assert not wrong and len(actual)==8
            expected=task.items(batch,1,folder,manifest,set(),"cpu")
            for (graph,m,ij,y),(_,g2,m2,ij2,y2) in zip(actual,expected,strict=True):
                for left,right in ((graph.x,g2.x),(graph.edge_attr,g2.edge_attr),
                                   (graph.edge_index,g2.edge_index),(m,m2),(ij,ij2),(y,y2)):
                    assert torch.equal(left,right)
            raise Compared()
        with tempfile.TemporaryDirectory() as dest,patch.object(x0,"ROOT",Path(dest)),\
             patch.object(x0.e,"data",return_value=(rows,[],None,None)),\
             patch.object(x0,"batches",side_effect=[ordered,[batch]]),patch.object(x0.Net,"loss",compare):
            try:
                x0.run("X0","cpu")
            except Compared:
                result[ds]=dict(views=8,matched_scan_replacements=overrides)
            else:
                raise AssertionError("X0 comparison did not run")
    print(json.dumps(dict(steps_per_epoch=len(ordered),equal_inputs=result,baseline_updates=0)))


if __name__=="__main__":
    check()
